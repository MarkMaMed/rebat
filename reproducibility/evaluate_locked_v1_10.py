#!/usr/bin/env python3
"""Strictly Isolated Two-Phase Locked Evaluator (`trusted_runner/evaluate_locked.py`, v1.10).

Closes ALL Astra 6.3 Max DC-3 through DC-3R9 P0, P1, and hardening items:
  - P0-09B-R9a: Explicit fail-closed `os.listdir` + `os.lstat` stack traversal in
    `_collect_locked_dir_file_inodes` (no `os.walk` / `DirEntry.is_dir` exception swallowing;
    fails immediately on ANY directory enumeration error, `lstat` error, symlink, cycle, or
    non-regular/non-directory entry).
  - R9b: Exact ABI-matched Landlock `handled_fs == req_mask` enforcement in Phase 2 Pass 1C
    (`0x7fff` for ABI 3-4, `0xffff` for ABI >= 5, rejecting BOTH missing AND extra bits).
  - Retains ALL DC-3 through DC-3R8 closures (canonical perturbation ordering, staged worker
    source snapshots, linecache-backed single-open train.py + registry.py, pinned protected root,
    persistent dir + truth identities across all phases, pre-commit truth revalidation, complete
    `_write_all_fd` canonical lock, incremental `truth_bytes_read`, strict RFC-8259 JSON).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.stats import rankdata, wilcoxon

PAIRED_SEED = 20261224
PRODUCTION_N_BOOT = 10000
MIN_PRODUCTION_LANDLOCK_ABI = 3
PRODUCTION_UNLOCK_TOKEN = "DC3R10_ASTRA_GO_UNLOCK_V1_10"
FROZEN_REBAT_SHA256 = "028707b88abf23722f4993de16865c164f686918a71b124e2b42eb3088484dfb"
FROZEN_PRODUCTION_MANIFEST_SHA256 = "cbf2d8eaa61b1ad65c023a9faf1e2ae9e87ba5c0df785e15754cf78943b04794"
FROZEN_PRODUCTION_LOCKED_DIR = "/data1/maziang/bioinfo_autoresearch/locked"

SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BOOLEAN_META_KEYS = {"is_positive_control"}

DEPLETED_STRATUM_KEY = "target_depleted ((bt+0.02)/(bs+0.02) < 0.5)"

FORBIDDEN_REHEARSAL_ROOTS = (
    "/data1/maziang/bioinfo_autoresearch/locked",
    "/data1/maziang/bioinfo_autoresearch/raw_data",
    "/data1/maziang/bioinfo_autoresearch/locked_results",
    "/data1/maziang/bioinfo_autoresearch/trusted_runner",
    "/data1/maziang/bioinfo_autoresearch/autoresearch_repo",
)

REQUIRED_INPUT_KEYS = {
    "source_basal",
    "source_basal_detect",
    "source_basal_se",
    "source_Y",
    "source_V_block",
    "source_V_cell",
    "source_n_cells",
    "source_n_blocks",
    "source_n_eff_blocks",
    "source_valid_mask",
    "source_v_block_valid",
    "target_basal",
    "target_basal_detect",
    "target_basal_se",
    "source_names",
    "target_name",
    "pert_names",
    "gene_symbols",
}

REQUIRED_TRUTH_KEYS = {
    "source_names",
    "target_name",
    "pert_names",
    "gene_symbols",
    "source_Y",
    "source_valid_mask",
    "target_Y",
    "target_V_block",
    "target_V_cell",
    "target_n_cells",
}

REQUIRED_EXTRA_TRUTH_KEYS_BY_COHORT: Dict[str, Set[str]] = {
    "sciplex3_primary": {"drug_pathway", "drug_pathway_l1", "drug_target"},
    "sciplex3_k562_separate": {"drug_pathway", "drug_pathway_l1", "drug_target"},
    "op3_primary": {"SMILES", "is_positive_control"},
    "op3_noposctrl_133": {"SMILES", "is_positive_control"},
    "op3_plate_matched": {"SMILES", "is_positive_control"},
    "op3_donor_disjoint": {"is_positive_control"},
}

PRIMARY_METHODS = [
    "ReBaT",
    "B0_zero",
    "B1_source_wide_mean",
    "B2_source_pert_mean",
    "B3_nearest_basal",
    "B4_precision_weighted_vcell",
    "B5_source_ridge",
    "B6_bipert_inspired_lowrank",
    "B7_basal_gated_linear",
    "B8_matched_mlp",
    "B9_reduced_rank_regression",
    "B10_cpa_style_ae",
    "B11_linear_basal_shift",
    "B12_zo1_basal_ratio",
    "B13_calibrated_lowrank",
]

BASAL_SUB_BASELINES = [
    "B3_nearest_basal__basal_sub",
    "B7_basal_gated_linear__basal_sub",
    "B8_matched_mlp__basal_sub",
    "B10_cpa_style_ae__basal_sub",
    "B11_linear_basal_shift__basal_sub",
    "B12_zo1_basal_ratio__basal_sub",
]

FACTORIAL_G4_ARMS = [
    "G4_2_Substitution",
    "G4_3_FloorControlledSub",
    "G4_4_CompatOnly",
    "G4_5_TransportOnly",
    "G4_6_FloorOnly",
]

ABLATION_ARMS = [
    "Abl_FirstOrderTransport",
    "Abl_NoVarReliability_EqualV",
    "Abl_CellVarOnly_NoBlock",
    "Abl_NoTwoBlockInflation",
    "Abl_AdaptiveRank_NoOverlap",
    "Abl_FixedRank64",
    "Abl_NoProgramSpace_GeneEB",
    "Abl_NoFinalFloor",
]

ALL_ARMS_PRIMARY = PRIMARY_METHODS + BASAL_SUB_BASELINES + FACTORIAL_G4_ARMS + ABLATION_ARMS
SENSITIVITY_ARMS = [
    "ReBaT",
    "B0_zero",
    "B2_source_pert_mean",
    "B6_bipert_inspired_lowrank",
    "B12_zo1_basal_ratio",
    "B13_calibrated_lowrank",
    "G4_2_Substitution",
    "G4_3_FloorControlledSub",
]

REGISTERED_HYPOTHESIS_IDS: Dict[str, List[str]] = {
    "F1_primary_jurkat_predictive": [
        "F1_L_vs_B2_source_pert_mean",
        "F1_L_vs_B5_source_ridge",
        "F1_L_vs_B6_bipert_inspired_lowrank",
        "F1_L_vs_B7_basal_gated_linear",
        "F1_L_vs_B8_matched_mlp",
        "F1_L_vs_B9_reduced_rank_regression",
        "F1_L_vs_B10_cpa_style_ae",
        "F1_L_vs_B11_linear_basal_shift",
        "F1_L_vs_B12_zo1_basal_ratio",
        "F1_L_vs_B13_calibrated_lowrank",
        "F1_cMSE_vs_B6_bipert_inspired_lowrank",
        "F1_cMSE_vs_B12_zo1_basal_ratio",
        "F1_cMSE_vs_B13_calibrated_lowrank",
    ],
    "F2_primary_jurkat_basal": [
        "F2_L_vs_G4_2_Substitution",
        "F2_cMSE_vs_G4_2_Substitution",
        "F2_L_vs_G4_3_FloorControlledSub",
        "F2_cMSE_vs_G4_3_FloorControlledSub",
    ],
    "F3_key_secondary_external": [
        "F3_sciplex3_primary_L_vs_B2_source_pert_mean",
        "F3_sciplex3_primary_L_vs_B6_bipert_inspired_lowrank",
        "F3_sciplex3_primary_L_vs_B12_zo1_basal_ratio",
        "F3_sciplex3_primary_L_vs_B13_calibrated_lowrank",
        "F3_sciplex3_primary_L_vs_G4_3_FloorControlledSub",
        "F3_op3_primary_L_vs_B2_source_pert_mean",
        "F3_op3_primary_L_vs_B6_bipert_inspired_lowrank",
        "F3_op3_primary_L_vs_B12_zo1_basal_ratio",
        "F3_op3_primary_L_vs_B13_calibrated_lowrank",
        "F3_op3_primary_L_vs_G4_3_FloorControlledSub",
        "F3_frangieh21_secondary_L_vs_B2_source_pert_mean",
        "F3_frangieh21_secondary_L_vs_B6_bipert_inspired_lowrank",
        "F3_frangieh21_secondary_L_vs_B12_zo1_basal_ratio",
        "F3_frangieh21_secondary_L_vs_B13_calibrated_lowrank",
        "F3_frangieh21_secondary_L_vs_G4_3_FloorControlledSub",
    ],
    "F4_sensitivities_and_secondary": [
        "F4_jurkat_centroid_pearson_vs_B6_bipert_inspired_lowrank",
        "F4_jurkat_centroid_pearson_vs_B12_zo1_basal_ratio",
        "F4_jurkat_centroid_pearson_vs_B13_calibrated_lowrank",
        "F4_jurkat_top20_signed_overlap_vs_B6_bipert_inspired_lowrank",
        "F4_jurkat_top20_signed_overlap_vs_B12_zo1_basal_ratio",
        "F4_jurkat_top20_signed_overlap_vs_B13_calibrated_lowrank",
        "F4_jurkat_pds_l2_vs_B6_bipert_inspired_lowrank",
        "F4_jurkat_pds_l2_vs_B12_zo1_basal_ratio",
        "F4_jurkat_pds_l2_vs_B13_calibrated_lowrank",
        "F4_jurkat_all4_unrestricted2000_L_vs_B6",
        "F4_jurkat_ge2dev_trans_L_vs_B6",
        "F4_sciplex3_K562_L_vs_B6",
        "F4_op3_noposctrl_133_L_vs_B6",
        "F4_op3_plate_matched_L_vs_B6",
        "F4_op3_donor_disjoint_L_vs_B6",
        "F4_frangieh21_guide_disjoint_L_vs_B6",
        "F4_sealed20_trans_L_vs_B6",
    ],
    "F5_biological_validation": [
        "F5_sciplex3_moa_l1_auroc_vs_B6",
        "F5_jurkat_func_module_auroc_vs_B6_bipert_inspired_lowrank",
        "F5_jurkat_func_module_auroc_vs_B12_zo1_basal_ratio",
        "F5_jurkat_func_module_auroc_vs_B13_calibrated_lowrank",
        "F5_jurkat_func_module_auroc_vs_B2_source_pert_mean",
        "F5_jurkat_basal_depleted_cmse_vs_B6",
    ],
}


def assign_jurkat_functional_module(gene_sym: str) -> str:
    s = str(gene_sym).upper()
    if s.startswith(("MRPL", "MRPS")):
        return "MitoRibosome"
    if (s.startswith("RPL") or s.startswith("RPS")) and ("P" not in s[3:]):
        return "Ribosome"
    if s.startswith(("PSMA", "PSMB", "PSMC", "PSMD")):
        return "Proteasome"
    if s.startswith(("SF3", "SRSF", "PRPF", "SNRNP", "SNRPA", "SNRPB", "SNRPC", "SNRPD", "SNRPE", "SNRPF", "SNRPG")):
        return "Spliceosome"
    if s.startswith(("POLR1", "POLR2", "POLR3")):
        return "RNAPol"
    if s.startswith("MED") and len(s) >= 4 and s[3].isdigit():
        return "Mediator"
    return "Other"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_bytes(obj: Any) -> bytes:
    """Strict RFC-8259 JSON serialization (allow_nan=False; rejects bare NaN/Infinity!)."""
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _validate_safe_identifier(name: str, label: str) -> str:
    _require(
        isinstance(name, str) and bool(SAFE_IDENT_RE.fullmatch(name)) and (".." not in name),
        f"Unsafe {label} identifier '{name}' (must match {SAFE_IDENT_RE.pattern} without '..')",
    )
    return name


def _canonical_pred_relpath(fid: str, arm: str) -> str:
    _validate_safe_identifier(fid, "fold_id")
    _validate_safe_identifier(arm, "arm")
    return f"predictions/{fid}/{arm}.npy"


def _check_not_overlapping_forbidden(target_path: pathlib.Path, label: str) -> None:
    tpath = target_path.resolve()
    for forb in FORBIDDEN_REHEARSAL_ROOTS:
        fp = pathlib.Path(forb).resolve()
        _require(
            tpath != fp and fp not in tpath.parents and tpath not in fp.parents,
            f"Rehearsal {label} ({tpath}) overlaps forbidden root {forb}",
        )


def _check_no_symlink_ancestors(target_path: pathlib.Path, label: str) -> pathlib.Path:
    """P0-09A-R6: Reject ANY unresolved '..' parent reference BEFORE normalization,
    AND reject ANY symbolic link in ANY ancestor component OR final component!
    """
    raw_p = pathlib.Path(target_path)
    _require(".." not in raw_p.parts, f"Forbidden unresolved parent reference '..' in {label}: {raw_p}")
    abs_p = pathlib.Path(os.path.abspath(str(raw_p)))
    chain = list(reversed(abs_p.parents)) + [abs_p]
    for idx, node in enumerate(chain):
        is_final = (idx == len(chain) - 1)
        _require(not node.is_symlink(), f"Forbidden symlink in {label} path component: {node}")
        if not is_final and node.exists():
            _require(node.is_dir(), f"Non-directory ancestor in {label} path: {node}")
    return abs_p


def _check_dir_target_safe(dir_path: pathlib.Path, label: str) -> pathlib.Path:
    abs_p = _check_no_symlink_ancestors(dir_path, label)
    if abs_p.exists():
        _require(abs_p.is_dir(), f"Destination {label} exists and is not a directory: {abs_p}")
    return abs_p


def _dir_inode(dir_path: pathlib.Path, label: str) -> Tuple[int, int]:
    _check_dir_target_safe(dir_path, label)
    st = os.lstat(dir_path)
    _require(stat.S_ISDIR(st.st_mode), f"Expected directory ({label}): {dir_path}")
    return (int(st.st_dev), int(st.st_ino))


def _check_file_dest_safe(
    file_path: pathlib.Path,
    out_abs: pathlib.Path,
    label: str,
    check_forbidden: bool = False,
    require_absent: bool = False,
) -> pathlib.Path:
    abs_f = _check_no_symlink_ancestors(file_path, label)
    if abs_f.exists():
        _require(not abs_f.is_dir(), f"File destination {label} is an existing directory: {abs_f}")
        if require_absent:
            raise RuntimeError(f"Fresh output destination required; already exists: {abs_f}")
    _require(out_abs in abs_f.parents, f"File destination {label} escapes out_dir: {abs_f} not under {out_abs}")
    if check_forbidden:
        _check_not_overlapping_forbidden(abs_f, label)
    return abs_f


def _validated_canonical_pred_path(
    out_dir: pathlib.Path,
    fid: str,
    arm: str,
    check_forbidden: bool = False,
    require_absent: bool = False,
) -> pathlib.Path:
    rel = _canonical_pred_relpath(fid, arm)
    out_abs = _check_dir_target_safe(out_dir, "--out-dir")
    pred_root = _check_dir_target_safe(out_abs / "predictions", "predictions dir")
    raw_dir = _check_dir_target_safe(pred_root / fid, f"predictions/{fid} dir")
    raw_file = _check_file_dest_safe(raw_dir / f"{arm}.npy", out_abs, f"prediction {fid}/{arm}", check_forbidden=check_forbidden, require_absent=require_absent)
    expected = pathlib.Path(os.path.abspath(str(out_abs / rel)))
    _require(raw_file == expected, f"Non-canonical prediction destination: {raw_file} != {expected}")
    return raw_file


def _validate_output_tree_destinations(
    out_dir: pathlib.Path,
    fold_specs: List[Dict[str, Any]],
    check_forbidden: bool = False,
    require_fresh: bool = False,
    lock_path: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    out_abs = _check_dir_target_safe(out_dir, "--out-dir")
    if check_forbidden:
        _check_not_overlapping_forbidden(out_abs, "--out-dir")

    if lock_path is not None:
        lock_abs = _check_no_symlink_ancestors(lock_path, "canonical_study_lock_path")
        _require(not (lock_abs.exists() and lock_abs.is_dir()), f"Canonical lock path is a directory: {lock_abs}")
        _require(
            out_abs != lock_abs and lock_abs not in out_abs.parents and out_abs not in lock_abs.parents,
            f"Collision between --out-dir ({out_abs}) and canonical study lock ({lock_abs})!",
        )

    _check_dir_target_safe(out_abs / "predictions", "predictions dir")
    _check_file_dest_safe(
        out_abs / "prediction_commit_manifest.json",
        out_abs,
        "prediction_commit_manifest.json",
        check_forbidden=check_forbidden,
        require_absent=require_fresh,
    )
    _check_file_dest_safe(
        out_abs / "locked_evaluation_report_v1_10.json",
        out_abs,
        "locked_evaluation_report_v1_10.json",
        check_forbidden=check_forbidden,
        require_absent=require_fresh,
    )
    seen_fids: Set[str] = set()
    for fs in fold_specs:
        fid = _validate_safe_identifier(fs["fold_id"], "fold_id")
        _require(fid not in seen_fids, f"Duplicate fold_id in schedule: {fid}")
        seen_fids.add(fid)
        arms_l = list(fs.get("arms", []))
        _require(len(arms_l) == len(set(arms_l)) and len(arms_l) >= 1, f"Invalid/duplicate arms in {fid}")
        for arm in arms_l:
            _validated_canonical_pred_path(out_abs, fid, arm, check_forbidden=check_forbidden, require_absent=require_fresh)
    return out_abs


def _write_all_fd(fd: int, data: bytes, label: str) -> None:
    """Loop os.write until 100% of bytes are written; propagate short/zero writes and OSErrors."""
    view = memoryview(data)
    total = 0
    while total < len(view):
        n = os.write(fd, view[total:])
        if n <= 0:
            raise RuntimeError(f"Short/zero write to {label}: wrote {total}/{len(view)} bytes")
        total += n


def _collect_locked_dir_file_inodes(locked_dir: pathlib.Path, label: str = "--locked-dir") -> Tuple[pathlib.Path, Set[Tuple[int, int]]]:
    """P0-09B-R9a: Explicit fail-closed traversal via os.listdir + os.lstat ONLY (NO os.walk /
    DirEntry.is_dir exception swallowing!). Every entry MUST classify unambiguously as S_ISDIR
    (pushed onto stack) or S_ISREG (recorded); symlinks, special files, directory cycles, or ANY
    OSError fail immediately with zero file opens!
    """
    ld_abs = _check_dir_target_safe(locked_dir, label)
    try:
        st_root = os.lstat(ld_abs)
    except OSError as exc:
        raise RuntimeError(f"Failed to lstat protected root {label} ({ld_abs}): {exc}") from exc
    _require(not stat.S_ISLNK(st_root.st_mode) and stat.S_ISDIR(st_root.st_mode), f"Missing or non-directory {label}: {ld_abs}")
    inodes: Set[Tuple[int, int]] = set()
    visited_dirs: Set[Tuple[int, int]] = {(int(st_root.st_dev), int(st_root.st_ino))}
    stack: List[pathlib.Path] = [ld_abs]
    while stack:
        cur_dir = stack.pop()
        try:
            names = sorted(os.listdir(str(cur_dir)))
        except OSError as exc:
            raise RuntimeError(f"Directory enumeration failed inside {label} ({cur_dir}): {exc}") from exc
        for name in names:
            child = cur_dir / name
            try:
                st = os.lstat(child)
            except OSError as exc:
                raise RuntimeError(f"Entry lstat classification failed inside {label} ({child}): {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"Forbidden symlink inside {label}: {child}")
            if stat.S_ISDIR(st.st_mode):
                dino = (int(st.st_dev), int(st.st_ino))
                _require(dino not in visited_dirs, f"Directory inode cycle detected inside {label}: {child}")
                visited_dirs.add(dino)
                stack.append(child)
            elif stat.S_ISREG(st.st_mode):
                inodes.add((int(st.st_dev), int(st.st_ino)))
            else:
                raise RuntimeError(f"Forbidden non-regular/non-directory entry inside {label}: {child} (mode={oct(st.st_mode)})")
    _require(len(inodes) >= 1, f"Protected {label} contains zero regular files: {ld_abs}")
    return ld_abs, inodes


def _write_file_nofollow(
    path: pathlib.Path,
    data: bytes,
    readonly: bool = False,
    exclusive: bool = False,
    expected_dir_checks: Optional[List[Tuple[pathlib.Path, Tuple[int, int], str]]] = None,
) -> None:
    """P0-09A-R6: Safe write with unresolved-'..' & ancestor symlink rejection, persistent directory
    inode verification, POSIX `dir_fd`-bound `openat(..., O_CREAT | O_EXCL | O_NOFOLLOW)` when
    exclusive, and descriptor-bound `os.fchmod(fd, 0o444)` BEFORE closing `fd` (mandatory; NEVER
    suppresses OSError!).
    """
    abs_p = _check_no_symlink_ancestors(path, str(path.name))
    expected_parent_inode: Optional[Tuple[int, int]] = None
    if expected_dir_checks:
        for dpath, dino, dlbl in expected_dir_checks:
            d_abs = _check_dir_target_safe(dpath, dlbl)
            _require(_dir_inode(d_abs, dlbl) == dino, f"Directory inode drifted before write ({dlbl}): {d_abs}")
            if d_abs == abs_p.parent:
                expected_parent_inode = dino
    _require(not (abs_p.exists() and abs_p.is_dir()), f"Refusing write over directory: {abs_p}")
    create_flag = (os.O_CREAT | os.O_EXCL) if exclusive else (os.O_CREAT | os.O_TRUNC)
    flags = os.O_WRONLY | create_flag | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)

    use_dir_fd = os.open in getattr(os, "supports_dir_fd", set())
    if use_dir_fd:
        pflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        parent_fd = os.open(str(abs_p.parent), pflags)
        try:
            st_p = os.fstat(parent_fd)
            _require(stat.S_ISDIR(st_p.st_mode), f"Parent fd is not a directory: {abs_p.parent}")
            cur_p_ino = (int(st_p.st_dev), int(st_p.st_ino))
            if expected_parent_inode is not None:
                _require(cur_p_ino == expected_parent_inode, f"Parent directory fd inode drifted before openat: {abs_p.parent}")
            try:
                fd = os.open(abs_p.name, flags, 0o644, dir_fd=parent_fd)
            except FileExistsError as exc:
                raise RuntimeError(f"Exclusive creation refused; destination already exists: {abs_p}") from exc
        finally:
            os.close(parent_fd)
    else:
        try:
            fd = os.open(str(abs_p), flags, 0o644)
        except FileExistsError as exc:
            raise RuntimeError(f"Exclusive creation refused; destination already exists: {abs_p}") from exc

    try:
        _write_all_fd(fd, data, str(abs_p))
        if readonly and hasattr(os, "fchmod"):
            os.fchmod(fd, 0o444)
    finally:
        os.close(fd)
    if readonly and not hasattr(os, "fchmod"):
        os.chmod(abs_p, 0o444)


def _stat_inode(path: pathlib.Path, label: str) -> Tuple[int, int]:
    _check_no_symlink_ancestors(path, label)
    _require(path.exists() and not path.is_symlink(), f"Missing or symlinked file ({label}): {path}")
    st = os.lstat(path)
    _require(stat.S_ISREG(st.st_mode), f"Not a regular file ({label}): {path}")
    return (int(st.st_dev), int(st.st_ino))


def _read_bytes_verified_inode(
    path: pathlib.Path,
    expected_inode: Tuple[int, int],
    forbidden_inodes: Set[Tuple[int, int]],
    label: str,
    is_truth: bool = False,
    _instrumentation: Optional[Dict[str, int]] = None,
) -> bytes:
    """P0-09B-R6b: Open via O_NOFOLLOW, verify os.fstat(fd) matches expected_inode AND is disjoint
    from forbidden_inodes BEFORE reading a single byte, with exact open/attempt/byte accounting!
    """
    _check_no_symlink_ancestors(path, label)
    if _instrumentation is not None and is_truth:
        _instrumentation["truth_open_attempts"] = _instrumentation.get("truth_open_attempts", 0) + 1
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode), f"Opened fd is not regular file ({label}): {path}")
        cur_ino = (int(st.st_dev), int(st.st_ino))
        if cur_ino in forbidden_inodes:
            if _instrumentation is not None:
                _instrumentation["unexpected_forbidden_fd_opens"] = _instrumentation.get("unexpected_forbidden_fd_opens", 0) + 1
            raise RuntimeError(f"Opened fd ({label}) matches forbidden inode {cur_ino} (0 bytes read)!")
        if cur_ino != expected_inode:
            raise RuntimeError(f"Identity drift between stat and open ({label}): {cur_ino} != {expected_inode} (0 bytes read)!")
        if _instrumentation is not None and is_truth:
            _instrumentation["truth_files_opened"] = _instrumentation.get("truth_files_opened", 0) + 1
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            if _instrumentation is not None and is_truth:
                _instrumentation["truth_bytes_read"] = _instrumentation.get("truth_bytes_read", 0) + len(buf)
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _probe_host_landlock_abi() -> int:
    if not sys.platform.startswith("linux"):
        return 0
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    return int(libc.syscall(444, None, 0, 1))


def _check_exact_int(val: Any, label: str) -> int:
    _require(type(val) is int and val >= 1, f"{label}: expected positive exact int, got {val!r} ({type(val).__name__})")
    return val


def _check_binary_array(arr: np.ndarray, label: str) -> np.ndarray:
    if arr.dtype.kind == "b":
        return arr.copy()
    if arr.dtype.kind in ("i", "u", "f"):
        af = arr.astype(np.float64)
        _require(bool(np.all(np.isfinite(af))), f"{label}: non-finite values in binary mask")
        _require(bool(np.all((af == 0.0) | (af == 1.0))), f"{label}: non-binary values in mask")
        return af > 0.5
    raise RuntimeError(f"{label}: invalid binary mask dtype {arr.dtype} (kind={arr.dtype.kind})")


def _check_real_float_array(arr: np.ndarray, label: str) -> None:
    _require(arr.dtype.kind == "f", f"{label}: expected real floating-point array (kind='f'), got dtype={arr.dtype} (kind={arr.dtype.kind})")
    _require(bool(np.all(np.isfinite(arr))), f"{label}: non-finite values")


def _check_nonneg_count_array(
    arr: np.ndarray,
    label: str,
    min_val: int = 0,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    _require(
        arr.dtype.kind in ("i", "u"),
        f"{label}: expected exact integer count dtype (kind in {{'i','u'}}), got {arr.dtype} (kind={arr.dtype.kind})",
    )
    ai = arr.astype(np.int64)
    _require(bool(np.all(ai >= 0)), f"{label}: negative count values found (min={int(ai.min())})")
    sub = ai[mask] if mask is not None else ai
    if sub.size > 0:
        _require(bool(np.all(sub >= int(min_val))), f"{label}: count below minimum {min_val} (min={int(sub.min())})")
    return ai.astype(np.float64)


def _check_str_1d(arr: np.ndarray, expected_len: int, label: str, unique: bool = True) -> List[str]:
    _require(arr.dtype.kind == "U", f"{label}: expected Unicode np.str_ dtype (kind='U'), got {arr.dtype}")
    _require(arr.shape == (expected_len,), f"{label}: shape {arr.shape} != ({expected_len},)")
    vals = [str(x) for x in arr.tolist()]
    _require(all(len(v.strip()) > 0 for v in vals), f"{label}: empty identifier string found")
    if unique:
        _require(len(set(vals)) == expected_len, f"{label}: duplicate identifiers found")
    return vals


def _check_scalar_str(arr: np.ndarray, label: str) -> str:
    _require(arr.dtype.kind == "U", f"{label}: expected Unicode np.str_ scalar (kind='U'), got dtype={arr.dtype}")
    _require(arr.ndim == 0, f"{label}: expected 0-D scalar identifier, got shape={arr.shape}")
    val = str(arr.item())
    _require(len(val.strip()) > 0, f"{label}: empty scalar identifier")
    return val


def _check_bool_1d(arr: np.ndarray, expected_len: int, label: str) -> None:
    _require(arr.dtype.kind == "b", f"{label}: expected boolean dtype (kind='b'), got {arr.dtype}")
    _require(arr.shape == (expected_len,), f"{label}: shape {arr.shape} != ({expected_len},)")


def _validate_input_npz_obj(
    zi: Any,
    label: str,
    expected_S: Optional[int] = None,
    expected_P: Optional[int] = None,
    expected_G: Optional[int] = None,
) -> Dict[str, Any]:
    allowed_in_keys = REQUIRED_INPUT_KEYS | {"gene_ids", "gene_ensg"}
    in_keys = set(zi.files)
    _require("target_Y" not in in_keys, f"FATAL LEAKAGE: target_Y inside {label}")
    _require(REQUIRED_INPUT_KEYS.issubset(in_keys), f"{label}: missing input keys {sorted(REQUIRED_INPUT_KEYS - in_keys)}")
    _require(in_keys.issubset(allowed_in_keys), f"{label}: unexpected input keys {sorted(in_keys - allowed_in_keys)}")
    for k in zi.files:
        _require(zi[k].dtype != object, f"{label}[{k}] has forbidden object dtype")
    _require(zi["source_Y"].ndim == 3, f"{label}: source_Y must be 3-D")
    S, P, G = zi["source_Y"].shape
    if expected_S is not None:
        _require(S == _check_exact_int(expected_S, f"{label}[expected_S]"), f"{label}: S={S} != manifest n_sources={expected_S}")
    if expected_P is not None:
        _require(P == _check_exact_int(expected_P, f"{label}[expected_P]"), f"{label}: P={P} != manifest n_perts={expected_P}")
    if expected_G is not None:
        _require(G == _check_exact_int(expected_G, f"{label}[expected_G]"), f"{label}: G={G} != manifest n_genes={expected_G}")
    _require(S >= 2 and P >= 2 and G >= 20, f"{label}: invalid dimensions {(S, P, G)}")
    for fk in ("source_Y", "source_V_block", "source_V_cell", "source_basal", "source_basal_detect", "source_basal_se", "target_basal", "target_basal_detect", "target_basal_se", "source_n_eff_blocks"):
        _check_real_float_array(zi[fk], f"{label}[{fk}]")
    _require(zi["source_V_block"].shape == (S, P, G) and zi["source_V_cell"].shape == (S, P, G), f"{label}: source variance shape mismatch")
    _require(zi["source_basal"].shape == (S, G) and zi["source_basal_detect"].shape == (S, G) and zi["source_basal_se"].shape == (S, G), f"{label}: source basal shape mismatch")
    _require(zi["target_basal"].shape == (G,) and zi["target_basal_detect"].shape == (G,) and zi["target_basal_se"].shape == (G,), f"{label}: target basal shape mismatch")
    _require(zi["source_n_cells"].shape == (S, P) and zi["source_n_blocks"].shape == (S, P) and zi["source_n_eff_blocks"].shape == (S, P), f"{label}: source count shape mismatch")
    vm = _check_binary_array(zi["source_valid_mask"], f"{label}[source_valid_mask]")
    vbv = _check_binary_array(zi["source_v_block_valid"], f"{label}[source_v_block_valid]")
    _require(vm.shape == (S, P) and vbv.shape == (S, P), f"{label}: mask shape mismatch")
    _require(not bool(np.any(vbv & ~vm)), f"{label}: source_v_block_valid true where source_valid_mask is false")
    _require(int(vm.sum(axis=0).min()) >= 2 and int(vm.sum(axis=1).min()) >= 1, f"{label}: insufficient valid source coverage")
    _check_nonneg_count_array(zi["source_n_cells"], f"{label}[source_n_cells]", min_val=1, mask=vm)
    nb = _check_nonneg_count_array(zi["source_n_blocks"], f"{label}[source_n_blocks]", min_val=0)
    neff = zi["source_n_eff_blocks"].astype(np.float64)
    _require(bool(np.all(neff >= 0.0)) and bool(np.all(neff <= nb)), f"{label}: invalid source_n_eff_blocks vs source_n_blocks")
    if np.any(vbv):
        _require(bool(np.all(nb[vbv] >= 2.0)), f"{label}: source_v_block_valid true where source_n_blocks < 2")
    _require(float(zi["source_basal"].min()) >= -1e-6 and float(zi["target_basal"].min()) >= -1e-6, f"{label}: negative basal")
    _require(float(zi["source_basal_detect"].min()) >= -1e-6 and float(zi["source_basal_detect"].max()) <= 1.0 + 1e-6, f"{label}: source_basal_detect out of [0,1]")
    _require(float(zi["target_basal_detect"].min()) >= -1e-6 and float(zi["target_basal_detect"].max()) <= 1.0 + 1e-6, f"{label}: target_basal_detect out of [0,1]")
    _require(float(zi["source_basal_se"].min()) >= 0.0 and float(zi["target_basal_se"].min()) >= 0.0, f"{label}: negative basal_se")
    _require(float(zi["source_V_cell"][vm].min()) >= 0.0 and float(zi["source_V_block"][vm].min()) >= 0.0, f"{label}: negative source variance")
    gid_keys = [k for k in ("gene_ids", "gene_ensg") if k in in_keys]
    _require(len(gid_keys) == 1, f"{label}: expected exactly one gene ID column in {{gene_ids, gene_ensg}}")
    gid_k = gid_keys[0]
    tname = _check_scalar_str(zi["target_name"], f"{label}[target_name]")
    snames = _check_str_1d(zi["source_names"], S, f"{label}[source_names]", unique=True)
    _require(tname not in set(snames), f"{label}: target_name '{tname}' overlaps source_names")
    _check_str_1d(zi["pert_names"], P, f"{label}[pert_names]", unique=True)
    _check_str_1d(zi["gene_symbols"], G, f"{label}[gene_symbols]", unique=True)
    _check_str_1d(zi[gid_k], G, f"{label}[{gid_k}]", unique=True)
    return {
        "S": int(S),
        "P": int(P),
        "G": int(G),
        "gid_k": gid_k,
        "source_Y": zi["source_Y"].copy(),
        "source_valid_mask": vm,
        "source_basal": zi["source_basal"].copy(),
        "target_basal": zi["target_basal"].copy(),
        "pert_names": zi["pert_names"].copy(),
        "gene_symbols": zi["gene_symbols"].copy(),
        "gene_id_arr": zi[gid_k].copy(),
        "source_names": zi["source_names"].copy(),
        "target_name": zi["target_name"].copy(),
    }


def _validate_input_bytes_schema(
    raw: bytes,
    label: str,
    expected_S: Optional[int] = None,
    expected_P: Optional[int] = None,
    expected_G: Optional[int] = None,
) -> Dict[str, Any]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as zi:
        return _validate_input_npz_obj(zi, label, expected_S, expected_P, expected_G)


# =====================================================================
# Phase 1: Single-Threaded Landlock + Verified In-Memory Registry & Estimator + Canonical Input Order!
# =====================================================================
ISOLATED_WORKER_CODE = r"""
import ctypes, hashlib, json, os, pathlib, random, sys, time

registry_path = sys.argv[1]
train_path = sys.argv[2]
expected_rebat_sha = sys.argv[3]
expected_registry_sha = sys.argv[4]
expected_input_sha = sys.argv[5]
arm_name = sys.argv[6]
in_npz = sys.argv[7]
out_npy = sys.argv[8]
meta_json = sys.argv[9]
seed = int(sys.argv[10])
out_dir_str = sys.argv[11]
probe_json = sys.argv[12]
min_landlock_abi = int(sys.argv[13])

needs_torch = arm_name.startswith(("B8_", "B10_"))

# 1. Verify staged directory contains ONLY fold_input.npz, frozen_registry.py, frozen_train.py
cwd_entries = sorted(os.listdir(os.getcwd()))
if cwd_entries != ["fold_input.npz", "frozen_registry.py", "frozen_train.py"]:
    raise RuntimeError(f"Isolation violation: unexpected cwd contents {cwd_entries}")

# 2. Measure thread count BEFORE Landlock restriction (None when unmeasured; MUST be == 1 on Linux!)
pre_landlock_threads = None
if sys.platform.startswith("linux"):
    if not os.path.isdir("/proc/self/task"):
        raise RuntimeError("Landlock confinement violation: /proc/self/task unavailable to verify single-threaded state!")
    pre_landlock_threads = len(os.listdir("/proc/self/task"))
    if pre_landlock_threads != 1:
        raise RuntimeError(f"Landlock confinement violation: {pre_landlock_threads} threads exist before landlock_restrict_self!")

# 3. Engage OS-kernel Linux Landlock LSM (NO recursive /dev; exclusive GPU scoping!)
landlock_abi = 0
handled_fs = 0
if not sys.platform.startswith("linux"):
    if min_landlock_abi > 0:
        raise RuntimeError(f"Production/confined execution requires Linux Landlock ABI >= {min_landlock_abi}, got platform={sys.platform}")
else:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    SYS_landlock_create_ruleset = 444
    SYS_landlock_add_rule = 445
    SYS_landlock_restrict_self = 446
    LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
    LANDLOCK_RULE_PATH_BENEATH = 1
    PR_SET_NO_NEW_PRIVS = 38

    landlock_abi = int(libc.syscall(SYS_landlock_create_ruleset, None, 0, LANDLOCK_CREATE_RULESET_VERSION))
    if landlock_abi < max(1, min_landlock_abi):
        raise RuntimeError(f"Linux Landlock ABI {landlock_abi} < required minimum {max(1, min_landlock_abi)} (errno={ctypes.get_errno()})")

    class _RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class _PathBeneathAttr(ctypes.Structure):
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]
        _pack_ = 1

    handled_fs = (1 << 13) - 1
    if landlock_abi >= 2:
        handled_fs |= (1 << 13)  # LANDLOCK_ACCESS_FS_REFER
    if landlock_abi >= 3:
        handled_fs |= (1 << 14)  # LANDLOCK_ACCESS_FS_TRUNCATE
    if landlock_abi >= 5:
        handled_fs |= (1 << 15)  # LANDLOCK_ACCESS_FS_IOCTL_DEV

    ACCESS_RO_DIR = (1 << 0) | (1 << 2) | (1 << 3)    # EXECUTE | READ_FILE | READ_DIR
    ACCESS_RO_FILE = (1 << 0) | (1 << 2)              # EXECUTE | READ_FILE
    ACCESS_RW_DIR = handled_fs & ~(1 << 15)           # R/W/create/remove/rename/truncate inside private td_out only
    ACCESS_POSIX_RO_DEV = (1 << 2)                    # READ_FILE (/dev/zero, /dev/urandom, /dev/random)
    ACCESS_POSIX_NULL_DEV = (1 << 1) | (1 << 2) | ((1 << 14) if landlock_abi >= 3 else 0)
    ACCESS_GPU_DEV = (1 << 1) | (1 << 2) | ((1 << 14) if landlock_abi >= 3 else 0) | ((1 << 15) if landlock_abi >= 5 else 0)
    ACCESS_PROC_TASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | ((1 << 14) if landlock_abi >= 3 else 0)

    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise RuntimeError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: errno={ctypes.get_errno()}")

    attr = _RulesetAttr(handled_access_fs=handled_fs)
    rfd = int(libc.syscall(SYS_landlock_create_ruleset, ctypes.byref(attr), ctypes.sizeof(attr), 0))
    if rfd < 0:
        raise RuntimeError(f"landlock_create_ruleset failed: errno={ctypes.get_errno()}")

    def _add_path(p_str: str, access_mask: int) -> None:
        if not p_str or not os.path.exists(p_str):
            return
        fd = os.open(p_str, os.O_PATH | os.O_CLOEXEC)
        try:
            pb = _PathBeneathAttr(allowed_access=access_mask, parent_fd=fd)
            rc = int(libc.syscall(SYS_landlock_add_rule, rfd, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(pb), 0))
            if rc != 0:
                raise RuntimeError(f"landlock_add_rule failed on {p_str}: errno={ctypes.get_errno()}")
        finally:
            os.close(fd)

    # NEVER include "/dev" recursively in ro_dirs!
    ro_dirs = [
        "/usr", "/lib", "/lib64", "/etc", "/proc", "/sys",
        sys.prefix, sys.base_prefix, sys.exec_prefix,
        os.path.dirname(os.path.realpath(sys.executable)),
        os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))),
    ]
    for sp_dir in sys.path:
        if sp_dir and os.path.isdir(sp_dir) and ("site-packages" in sp_dir or "dist-packages" in sp_dir or sp_dir.startswith("/usr")):
            ro_dirs.append(sp_dir)
    for d in sorted(set(os.path.realpath(x) for x in ro_dirs if x and os.path.exists(x))):
        _add_path(d, ACCESS_RO_DIR)

    for fpath in (in_npz, train_path, registry_path):
        _add_path(os.path.realpath(fpath), ACCESS_RO_FILE)
    _add_path(os.path.realpath(out_dir_str), ACCESS_RW_DIR)
    if os.path.exists("/dev/null"):
        _add_path("/dev/null", ACCESS_POSIX_NULL_DEV)
    for pdev in ("/dev/zero", "/dev/urandom", "/dev/random"):
        if os.path.exists(pdev):
            _add_path(pdev, ACCESS_POSIX_RO_DEV)
    if needs_torch:
        if os.path.exists("/proc/self/task"):
            _add_path("/proc/self/task", ACCESS_PROC_TASK)
        if os.path.exists("/dev/nvidia-caps"):
            _add_path("/dev/nvidia-caps", ACCESS_RO_DIR)
        for dev_node in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset", "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2", "/dev/nvidia3", "/dev/nvidia4", "/dev/nvidia5"):
            if os.path.exists(dev_node):
                _add_path(dev_node, ACCESS_GPU_DEV)

    rc_res = int(libc.syscall(SYS_landlock_restrict_self, rfd, 0))
    os.close(rfd)
    if rc_res != 0:
        raise RuntimeError(f"landlock_restrict_self failed: errno={ctypes.get_errno()}")

# Optional adversarial confinement probe
if probe_json != "NONE":
    probes = json.loads(probe_json)
    probe_results = {}
    for label, spec_p in probes.items():
        op = spec_p["op"]
        target_p = spec_p["path"]
        try:
            if op == "read":
                with open(target_p, "rb") as _f:
                    _f.read(1)
            elif op == "truncate":
                os.truncate(target_p, 0)
            elif op == "write":
                with open(target_p, "wb") as _f:
                    _f.write(b"X")
            else:
                raise ValueError(f"Unknown probe op {op}")
            probe_results[label] = "ALLOWED_VIOLATION"
        except PermissionError:
            probe_results[label] = "DENIED_EACCES"
        except Exception as exc:
            probe_results[label] = f"OTHER_ERR:{type(exc).__name__}"
    with open(meta_json, "w") as f:
        json.dump({
            "landlock_abi": landlock_abi,
            "handled_fs": handled_fs,
            "pre_landlock_threads": pre_landlock_threads,
            "probe_results": probe_results,
        }, f, allow_nan=False)
    sys.exit(0)

# Import numpy / linecache / types STRICTLY AFTER Landlock restriction so all worker threads inherit domain!
import io, linecache, types
import numpy as np

def _sha256_bytes_local(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

# Read & SHA-256 verify train.py, registry.py, and staged fold_input.npz ONCE into memory!
_train_real = os.path.realpath(train_path)
_train_st = os.stat(_train_real)
_train_target_ino = (int(_train_st.st_dev), int(_train_st.st_ino))
_reg_real = os.path.realpath(registry_path)
_reg_st = os.stat(_reg_real)
_reg_target_ino = (int(_reg_st.st_dev), int(_reg_st.st_ino))
_train_open_counter = [0]
_reg_open_counter = [0]

def _source_open_audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            st_a = os.stat(os.fsdecode(args[0]))
            ino_a = (int(st_a.st_dev), int(st_a.st_ino))
            if ino_a == _train_target_ino:
                _train_open_counter[0] += 1
            if ino_a == _reg_target_ino:
                _reg_open_counter[0] += 1
        except Exception:
            pass

sys.addaudithook(_source_open_audit)

train_bytes = pathlib.Path(train_path).read_bytes()
reg_bytes = pathlib.Path(registry_path).read_bytes()
in_bytes = pathlib.Path(in_npz).read_bytes()
actual_train_sha = _sha256_bytes_local(train_bytes)
actual_reg_sha = _sha256_bytes_local(reg_bytes)
actual_in_sha = _sha256_bytes_local(in_bytes)
if expected_rebat_sha != "NONE" and actual_train_sha != expected_rebat_sha:
    raise RuntimeError("Worker execution-time train.py SHA-256 mismatch!")
if expected_registry_sha != "NONE" and actual_reg_sha != expected_registry_sha:
    raise RuntimeError("Worker execution-time registry.py SHA-256 mismatch!")
if expected_input_sha != "NONE" and actual_in_sha != expected_input_sha:
    raise RuntimeError("Worker execution-time staged input SHA-256 mismatch!")

# Pre-populate linecache from verified in-memory buffers (mtime=None => never reloaded from disk!)
_train_src = train_bytes.decode("utf-8")
_reg_src = reg_bytes.decode("utf-8")
for _fp, _src in ((train_path, _train_src), (_train_real, _train_src), (registry_path, _reg_src), (_reg_real, _reg_src)):
    linecache.cache[_fp] = (len(_src), None, _src.splitlines(True), _fp)

random.seed(seed)
np.random.seed(seed)
cuda_used = False
if needs_torch:
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        cuda_used = True
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

# P0-09B-R6a/R7: Compile & execute BOTH verified registry.py AND verified train.py directly from memory (1 open each!)
verified_train_mod = types.ModuleType("frozen_rebat_v1_1")
verified_train_mod.__file__ = train_path
sys.modules["frozen_rebat_v1_1"] = verified_train_mod
exec(compile(_train_src, train_path, "exec"), verified_train_mod.__dict__)

reg = types.ModuleType("locked_models_registry")
reg.__file__ = registry_path
sys.modules["locked_models_registry"] = reg
exec(compile(_reg_src, registry_path, "exec"), reg.__dict__)

def _verified_in_memory_rebat_loader(tp, exp_sha=None):
    if os.path.realpath(str(tp)) != _train_real:
        raise RuntimeError(f"Unexpected train_path requested by registry: {tp} != {train_path}")
    if exp_sha is not None and actual_train_sha != exp_sha:
        raise RuntimeError(f"Verified in-memory ReBaT SHA-256 mismatch: {actual_train_sha} != {exp_sha}")
    return verified_train_mod, actual_train_sha

reg.load_rebat_module = _verified_in_memory_rebat_loader

with np.load(io.BytesIO(in_bytes), allow_pickle=False) as z:
    fold = {k: z[k].copy() for k in z.files}
if "target_Y" in fold:
    raise RuntimeError("FATAL LEAKAGE: target_Y present inside staged worker input!")

# P0-11-R6: Canonically order ALL perturbation-indexed inputs lexicographically by pert_names BEFORE dispatch!
orig_pnames = fold["pert_names"]
canon_ord = np.argsort(np.asarray([str(x) for x in orig_pnames], dtype=np.str_), kind="stable")
fold_canon = dict(fold)
for k3 in ("source_Y", "source_V_block", "source_V_cell"):
    if k3 in fold_canon:
        fold_canon[k3] = fold_canon[k3][:, canon_ord, :]
for k2 in ("source_n_cells", "source_n_blocks", "source_n_eff_blocks", "source_valid_mask", "source_v_block_valid"):
    if k2 in fold_canon:
        fold_canon[k2] = fold_canon[k2][:, canon_ord]
fold_canon["pert_names"] = orig_pnames[canon_ord]

t0 = time.perf_counter()
pred_canon, diag = reg.run_arm(
    arm_name,
    fold_canon,
    pathlib.Path(train_path),
    expected_rebat_sha if expected_rebat_sha != "NONE" else None,
)
dt = time.perf_counter() - t0
vram_mb = 0.0
if needs_torch:
    import torch
    if torch.cuda.is_available():
        cuda_used = True
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

pred_canon = np.asarray(pred_canon, dtype=np.float32)
expected_shape = fold["source_Y"].shape[1:]
if pred_canon.shape != expected_shape:
    raise RuntimeError(f"Shape mismatch for {arm_name}: {pred_canon.shape} != {expected_shape}")
if not np.all(np.isfinite(pred_canon)):
    raise RuntimeError(f"Non-finite prediction produced by {arm_name}")

if _train_open_counter[0] != 1:
    raise RuntimeError(f"P0-09B-R6a violation: train.py opened {_train_open_counter[0]} times (expected exactly 1 verified read)!")
if _reg_open_counter[0] != 1:
    raise RuntimeError(f"P0-09B-R6a violation: registry.py opened {_reg_open_counter[0]} times (expected exactly 1 verified read)!")

# Restore archive perturbation ordering so committed prediction aligns 1:1 with archive pert_names!
pred = np.empty_like(pred_canon)
pred[canon_ord] = pred_canon

np.save(out_npy, pred)
with open(meta_json, "w") as f:
    json.dump({
        "runtime_sec": dt,
        "peak_vram_mb": vram_mb,
        "cuda_used": cuda_used,
        "landlock_abi": landlock_abi,
        "handled_fs": handled_fs,
        "pre_landlock_threads": pre_landlock_threads,
        "train_source_opens": int(_train_open_counter[0]),
        "registry_source_opens": int(_reg_open_counter[0]),
        "internal_diagnostics": diag,
    }, f, allow_nan=False)
"""


def run_isolated_single_fold_worker(
    python_bin: str,
    registry_path: pathlib.Path,
    train_path: pathlib.Path,
    expected_rebat_sha: Optional[str],
    arm_name: str,
    in_path: pathlib.Path,
    commit_npy_path: pathlib.Path,
    seed: int = PAIRED_SEED,
    probe_ops: Optional[Dict[str, Dict[str, str]]] = None,
    expected_registry_sha: Optional[str] = None,
    min_landlock_abi: int = MIN_PRODUCTION_LANDLOCK_ABI,
    allowed_out_root: Optional[pathlib.Path] = None,
    verified_input_bytes: Optional[bytes] = None,
    expected_input_sha: Optional[str] = None,
    expected_dir_checks: Optional[List[Tuple[pathlib.Path, Tuple[int, int], str]]] = None,
    exclusive_write: bool = False,
    verified_train_bytes: Optional[bytes] = None,
    verified_registry_bytes: Optional[bytes] = None,
    forbidden_source_inodes: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    if not probe_ops and allowed_out_root is not None:
        out_abs = _check_dir_target_safe(allowed_out_root, "--out-dir")
        _check_file_dest_safe(commit_npy_path, out_abs, f"worker commit {arm_name}", require_absent=exclusive_write)

    forb_inos = set(forbidden_source_inodes or set())

    # P0-09B-R8c: Bind workers ONLY to verified in-memory source & input snapshots staged inside private td_p!
    if verified_train_bytes is not None:
        raw_train = verified_train_bytes
    else:
        tr_ino = _stat_inode(train_path, "worker train.py")
        _require(tr_ino not in forb_inos, "Worker blocked: train.py shares inode with a forbidden archive!")
        raw_train = _read_bytes_verified_inode(train_path, tr_ino, forb_inos, "worker train.py")
    train_sha_actual = sha256_bytes(raw_train)
    if expected_rebat_sha:
        _require(train_sha_actual == expected_rebat_sha, f"Staged train.py SHA-256 mismatch: {train_sha_actual} != {expected_rebat_sha}")

    if verified_registry_bytes is not None:
        raw_reg = verified_registry_bytes
    else:
        rg_ino = _stat_inode(registry_path, "worker registry.py")
        _require(rg_ino not in forb_inos, "Worker blocked: registry.py shares inode with a forbidden archive!")
        raw_reg = _read_bytes_verified_inode(registry_path, rg_ino, forb_inos, "worker registry.py")
    reg_sha_actual = sha256_bytes(raw_reg)
    if expected_registry_sha:
        _require(reg_sha_actual == expected_registry_sha, f"Staged registry.py SHA-256 mismatch: {reg_sha_actual} != {expected_registry_sha}")

    if verified_input_bytes is not None:
        raw_in = verified_input_bytes
    else:
        in_ino = _stat_inode(in_path, f"worker input {in_path.name}")
        _require(in_ino not in forb_inos, f"Worker blocked: input {in_path.name} shares inode with a forbidden archive!")
        raw_in = _read_bytes_verified_inode(in_path, in_ino, forb_inos, f"worker input {in_path.name}")
    in_sha_actual = sha256_bytes(raw_in)
    if expected_input_sha:
        _require(in_sha_actual == expected_input_sha, f"Staged input SHA-256 mismatch for {in_path.name}: {in_sha_actual} != {expected_input_sha}")
    with np.load(io.BytesIO(raw_in), allow_pickle=False) as z:
        _require("target_Y" not in z.files, f"FATAL LEAKAGE: target_Y found inside input archive {in_path}!")

    with tempfile.TemporaryDirectory(prefix="locked_worker_") as td, tempfile.TemporaryDirectory(prefix="locked_out_") as td_out:
        td_p = pathlib.Path(td)
        staged_in = td_p / "fold_input.npz"
        staged_train = td_p / "frozen_train.py"
        staged_reg = td_p / "frozen_registry.py"
        out_npy = pathlib.Path(td_out) / "pred.npy"
        meta_json = pathlib.Path(td_out) / "meta.json"
        staged_in.write_bytes(raw_in)
        staged_train.write_bytes(raw_train)
        staged_reg.write_bytes(raw_reg)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(td_out),
            "TMPDIR": str(td_out),
            "TEMP": str(td_out),
            "TMP": str(td_out),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "PYTHONHASHSEED": str(seed),
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
        }
        proc = subprocess.run(
            [
                python_bin,
                "-c",
                ISOLATED_WORKER_CODE,
                str(staged_reg),
                str(staged_train),
                expected_rebat_sha or train_sha_actual,
                expected_registry_sha or reg_sha_actual,
                in_sha_actual,
                arm_name,
                str(staged_in),
                str(out_npy),
                str(meta_json),
                str(seed),
                str(td_out),
                json.dumps(probe_ops) if probe_ops else "NONE",
                str(int(min_landlock_abi)),
            ],
            cwd=str(td_p),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated worker failed for {in_path.name} / {arm_name} (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if probe_ops:
            return meta
        pred = np.load(out_npy, allow_pickle=False)
        _require(pred.dtype == np.float32, f"Worker output dtype must be float32, got {pred.dtype}")
        buf = io.BytesIO()
        np.save(buf, pred)
        pred_bytes = buf.getvalue()
        if expected_dir_checks is None:
            commit_npy_path.parent.mkdir(parents=True, exist_ok=True)
        _write_file_nofollow(
            commit_npy_path,
            pred_bytes,
            readonly=True,
            exclusive=exclusive_write,
            expected_dir_checks=expected_dir_checks,
        )
        return {
            "pred_relpath": str(commit_npy_path),
            "pred_sha256": sha256_bytes(pred_bytes),
            "shape": list(pred.shape),
            "runtime_sec": float(meta["runtime_sec"]),
            "peak_vram_mb": float(meta["peak_vram_mb"]),
            "cuda_used": bool(meta.get("cuda_used", False)),
            "landlock_abi": int(meta.get("landlock_abi", 0)),
            "handled_fs": int(meta.get("handled_fs", 0)),
            "pre_landlock_threads": meta.get("pre_landlock_threads"),
            "train_source_opens": int(meta.get("train_source_opens", 0)),
            "registry_source_opens": int(meta.get("registry_source_opens", 0)),
            "internal_diagnostics": meta.get("internal_diagnostics", {}),
        }


def phase1_generate_and_commit(
    fold_specs: List[Dict[str, Any]],
    out_dir: pathlib.Path,
    python_bin: str,
    registry_path: pathlib.Path,
    train_path: pathlib.Path,
    expected_rebat_sha: Optional[str],
    expected_registry_sha: Optional[str] = None,
    sap_path: Optional[pathlib.Path] = None,
    expected_sap_sha: Optional[str] = None,
    production_manifest_sha: Optional[str] = None,
    launch_record_sha: Optional[str] = None,
    min_landlock_abi: int = MIN_PRODUCTION_LANDLOCK_ABI,
    rehearsal_forbidden_check: bool = False,
    require_fresh: bool = False,
    expected_existing_out_inode: Optional[Tuple[int, int]] = None,
    expected_existing_dir_inodes: Optional[Dict[str, Any]] = None,
    expected_truth_inodes: Optional[Dict[str, Tuple[int, int]]] = None,
    _pre_commit_hook: Optional[Any] = None,
) -> Tuple[pathlib.Path, str, Dict[str, Any], Dict[str, Tuple[int, int]]]:
    """Phase 1: Verify ALL scheduled truths exist & match expected_truth_inodes, read each verified
    input ONCE, stage exact verified bytes to Landlock workers, persist validated directory inodes
    AND validated truth physical inodes, commit all predictions exclusively with descriptor-bound
    `fchmod 0o444`, and return (commit_manifest_path, retained_manifest_sha256, persisted_dir_inodes,
    phase1_truth_inodes).
    """
    out_abs = _validate_output_tree_destinations(out_dir, fold_specs, check_forbidden=rehearsal_forbidden_check, require_fresh=require_fresh)
    exp_out_ino = expected_existing_out_inode
    if expected_existing_dir_inodes and expected_existing_dir_inodes.get("out_dir") is not None:
        exp_out_ino = expected_existing_dir_inodes["out_dir"]
    if exp_out_ino is not None:
        _require(out_abs.exists() and _dir_inode(out_abs, "--out-dir") == exp_out_ino, "Validated existing --out-dir identity changed before Phase 1!")
    exp_pred_ino = expected_existing_dir_inodes.get("predictions") if expected_existing_dir_inodes else None
    if exp_pred_ino is not None:
        _require((out_abs / "predictions").exists() and _dir_inode(out_abs / "predictions", "predictions dir") == exp_pred_ino, "Validated existing predictions/ identity changed before Phase 1!")
    exp_fold_inos = dict(expected_existing_dir_inodes.get("fold_dirs", {})) if expected_existing_dir_inodes else {}
    for fid_chk, fino_chk in exp_fold_inos.items():
        _require((out_abs / "predictions" / fid_chk).exists() and _dir_inode(out_abs / "predictions" / fid_chk, f"predictions/{fid_chk}") == fino_chk, f"Validated existing predictions/{fid_chk} identity changed before Phase 1!")

    # P0-09B-R7b: Require ALL scheduled truth archives to exist & match expected_truth_inodes BEFORE reading components or inputs!
    phase1_truth_inodes: Dict[str, Tuple[int, int]] = {}
    seen_p1_truth: Set[Tuple[int, int]] = set()
    for fs in fold_specs:
        fid = fs["fold_id"]
        tp = pathlib.Path(fs["truth_path"])
        ti = _stat_inode(tp, f"phase1 truth {fid}")
        _require(ti not in seen_p1_truth, f"Phase 1 blocked: duplicate physical truth inode on {fid}!")
        seen_p1_truth.add(ti)
        phase1_truth_inodes[fid] = ti
    if expected_truth_inodes is not None:
        _require(
            set(expected_truth_inodes.keys()) == set(phase1_truth_inodes.keys()),
            "Phase 1 blocked: expected_truth_inodes fold set mismatch!",
        )
        for fid, exp_ti in expected_truth_inodes.items():
            _require(phase1_truth_inodes[fid] == exp_ti, f"Phase 1 blocked: truth inode changed since preflight on {fid}!")
    truth_inodes: Set[Tuple[int, int]] = seen_p1_truth | set((expected_truth_inodes or {}).values())

    # Verify components are physically disjoint from all truth archives before hashing; retain verified bytes for worker staging (P0-09B-R8c)!
    comp_items = [("train.py", train_path), ("registry.py", registry_path), ("evaluate_locked.py", pathlib.Path(__file__))]
    if sap_path and sap_path.exists():
        comp_items.append(("SAP", sap_path))
    comp_inodes_p1: Dict[str, Tuple[pathlib.Path, Tuple[int, int]]] = {}
    for clbl, cp in comp_items:
        c_ino = _stat_inode(cp, f"phase1 {clbl}")
        _require(c_ino not in truth_inodes, f"Phase 1 blocked: {clbl} shares inode with a truth archive!")
        comp_inodes_p1[clbl] = (cp, c_ino)
    comp_bytes: Dict[str, bytes] = {}
    comp_shas: Dict[str, str] = {}
    for clbl, (cp, c_ino) in comp_inodes_p1.items():
        raw_c = _read_bytes_verified_inode(cp, c_ino, truth_inodes, f"phase1 {clbl}")
        comp_bytes[clbl] = raw_c
        comp_shas[clbl] = sha256_bytes(raw_c)

    rebat_sha = comp_shas["train.py"]
    reg_sha = comp_shas["registry.py"]
    eval_sha = comp_shas["evaluate_locked.py"]
    sap_sha = comp_shas.get("SAP")
    if expected_rebat_sha:
        _require(rebat_sha == expected_rebat_sha, f"Frozen ReBaT SHA-256 mismatch: {rebat_sha} != {expected_rebat_sha}")
    if expected_registry_sha:
        _require(reg_sha == expected_registry_sha, f"Frozen Registry SHA-256 mismatch: {reg_sha} != {expected_registry_sha}")
    if expected_sap_sha:
        _require(sap_sha == expected_sap_sha, f"Frozen SAP SHA-256 mismatch: {sap_sha} != {expected_sap_sha}")

    # Pass 1A: Stat ALL inputs across the entire schedule BEFORE reading the first input archive!
    input_inodes: Dict[str, Tuple[int, int]] = {}
    for fs in fold_specs:
        fid = fs["fold_id"]
        ip = pathlib.Path(fs["input_path"])
        in_ino = _stat_inode(ip, f"phase1 input {fid}")
        _require(in_ino not in truth_inodes, f"Phase 1 blocked: input {fid} shares inode with a truth archive!")
        input_inodes[fid] = in_ino

    # Pass 1B: Single-read & verify ALL input archives in memory BEFORE running workers!
    verified_in_bytes: Dict[str, Tuple[bytes, str, int, int, int]] = {}
    for fs in fold_specs:
        fid = fs["fold_id"]
        ip = pathlib.Path(fs["input_path"])
        raw_in = _read_bytes_verified_inode(ip, input_inodes[fid], truth_inodes, f"phase1 input {fid}")
        in_sha = sha256_bytes(raw_in)
        if fs.get("expected_input_sha256"):
            _require(in_sha == fs["expected_input_sha256"], f"Input SHA-256 mismatch for {fid}")
        info = _validate_input_bytes_schema(raw_in, ip.name, fs.get("n_sources"), fs.get("n_perts"), fs.get("n_genes"))
        verified_in_bytes[fid] = (raw_in, in_sha, info["S"], info["P"], info["G"])

    out_abs.mkdir(parents=True, exist_ok=True)
    out_inode = _dir_inode(out_abs, "--out-dir")
    if exp_out_ino is not None:
        _require(out_inode == exp_out_ino, "Existing --out-dir inode drifted on mkdir!")
    pred_dir = out_abs / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_root_inode = _dir_inode(pred_dir, "predictions dir")
    if exp_pred_ino is not None:
        _require(pred_root_inode == exp_pred_ino, "Existing predictions/ inode drifted on mkdir!")
    fold_dir_inodes: Dict[str, Tuple[int, int]] = {}

    manifest: Dict[str, Any] = {
        "schema_version": "1.10",
        "phase1_completed_utc": None,
        "paired_seed": PAIRED_SEED,
        "required_min_landlock_abi": int(min_landlock_abi),
        "launch_record_sha256": launch_record_sha,
        "production_manifest_sha256": production_manifest_sha,
        "rebat_train_path": str(train_path),
        "rebat_train_sha256": rebat_sha,
        "registry_path": str(registry_path),
        "registry_sha256": reg_sha,
        "evaluator_sha256": eval_sha,
        "sap_path": str(sap_path) if sap_path else None,
        "sap_sha256": sap_sha,
        "folds": {},
    }

    t0_all = time.perf_counter()
    for fs in fold_specs:
        fid = fs["fold_id"]
        in_path = pathlib.Path(fs["input_path"])
        arms: List[str] = list(fs["arms"])
        raw_in, in_sha, S_v, P_v, G_v = verified_in_bytes[fid]
        fdir = pred_dir / fid
        fdir.mkdir(parents=True, exist_ok=True)
        fdir_ino = _dir_inode(fdir, f"predictions/{fid}")
        if fid in exp_fold_inos:
            _require(fdir_ino == exp_fold_inos[fid], f"Existing predictions/{fid} inode drifted on mkdir!")
        fold_dir_inodes[fid] = fdir_ino
        dir_checks_fold = [
            (out_abs, out_inode, "--out-dir"),
            (pred_dir, pred_root_inode, "predictions dir"),
            (fdir, fdir_ino, f"predictions/{fid}"),
        ]
        print(f"[Phase 1] Fold {fid}: running {len(arms)} single-threaded Landlock-isolated workers...", flush=True)
        arm_records = {}
        for arm in arms:
            cpath = _validated_canonical_pred_path(out_abs, fid, arm, check_forbidden=rehearsal_forbidden_check, require_absent=require_fresh)
            rec = run_isolated_single_fold_worker(
                python_bin,
                registry_path,
                train_path,
                expected_rebat_sha,
                arm,
                in_path,
                cpath,
                PAIRED_SEED,
                expected_registry_sha=expected_registry_sha or reg_sha,
                min_landlock_abi=min_landlock_abi,
                allowed_out_root=out_abs,
                verified_input_bytes=raw_in,
                expected_input_sha=in_sha,
                expected_dir_checks=dir_checks_fold,
                exclusive_write=require_fresh,
                verified_train_bytes=comp_bytes["train.py"],
                verified_registry_bytes=comp_bytes["registry.py"],
                forbidden_source_inodes=truth_inodes,
            )
            rec["pred_relpath"] = _canonical_pred_relpath(fid, arm)
            arm_records[arm] = rec
        manifest["folds"][fid] = {
            "cohort": fs["cohort"],
            "tier": fs["tier"],
            "input_path": str(in_path),
            "truth_path": str(fs["truth_path"]),
            "input_sha256": in_sha,
            "expected_truth_sha256": fs.get("expected_truth_sha256"),
            "n_sources": int(S_v),
            "n_perts": int(P_v),
            "n_genes": int(G_v),
            "cluster_key": fs.get("cluster_key"),
            "arms": arm_records,
        }

    if _pre_commit_hook is not None:
        _pre_commit_hook()

    # P0-09B-R8b: Revalidate complete persisted truth-identity map IMMEDIATELY BEFORE committing prediction_commit_manifest.json!
    for fs in fold_specs:
        fid_chk = fs["fold_id"]
        tp_chk = pathlib.Path(fs["truth_path"])
        ti_now = _stat_inode(tp_chk, f"phase1 pre-commit truth {fid_chk}")
        _require(ti_now == phase1_truth_inodes[fid_chk], f"Phase 1 pre-commit blocked: truth identity drifted/replaced during generation on {fid_chk}!")

    manifest["phase1_completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["phase1_elapsed_sec"] = float(time.perf_counter() - t0_all)
    manifest_bytes = _strict_json_bytes(manifest)
    retained_commit_sha = sha256_bytes(manifest_bytes)
    mpath = out_abs / "prediction_commit_manifest.json"
    _check_file_dest_safe(mpath, out_abs, "prediction_commit_manifest.json", check_forbidden=rehearsal_forbidden_check, require_absent=require_fresh)
    _write_file_nofollow(
        mpath,
        manifest_bytes,
        readonly=True,
        exclusive=require_fresh,
        expected_dir_checks=[(out_abs, out_inode, "--out-dir"), (pred_dir, pred_root_inode, "predictions dir")],
    )
    persisted_dir_inodes = {
        "out_dir": out_inode,
        "predictions": pred_root_inode,
        "fold_dirs": fold_dir_inodes,
    }
    print(f"[Phase 1] ALL predictions committed & hashed to {mpath} in {manifest['phase1_elapsed_sec']:.1f}s", flush=True)
    return mpath, retained_commit_sha, persisted_dir_inodes, phase1_truth_inodes


# =====================================================================
# Phase 2: Complete Pre-Truth Disjointness + fstat-Bound Single-Read Verification + Canonical Float64 Scoring
# =====================================================================
def _safe_pearson_rows(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    pc = p - p.mean(axis=1, keepdims=True)
    tc = t - t.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1)
    out = np.zeros(len(p), dtype=np.float64)
    valid = denom > 1e-12
    out[valid] = np.sum(pc[valid] * tc[valid], axis=1) / denom[valid]
    return out


def _pds_l2_per_pert(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    P = pred.shape[0]
    p64 = np.asarray(pred, dtype=np.float64)
    t64 = np.asarray(true, dtype=np.float64)
    p = p64 - p64.mean(axis=0, keepdims=True)
    t = t64 - t64.mean(axis=0, keepdims=True)
    p2 = np.sum(p * p, axis=1, keepdims=True)
    t2 = np.sum(t * t, axis=1, keepdims=True).T
    dist = np.maximum(p2 + t2 - 2.0 * (p @ t.T), 0.0)
    diag = np.diag(dist)[:, None]
    strictly_worse = (dist > diag + 1e-12).sum(axis=1)
    ties = (np.abs(dist - diag) <= 1e-12).sum(axis=1) - 1
    return (strictly_worse + 0.5 * ties) / float(P - 1)


def _signed_top_k_per_pert(pred: np.ndarray, true: np.ndarray, k: int = 20) -> np.ndarray:
    P, _ = true.shape
    p64 = np.asarray(pred, dtype=np.float64)
    t64 = np.asarray(true, dtype=np.float64)
    p = p64 - p64.mean(axis=0, keepdims=True)
    t = t64 - t64.mean(axis=0, keepdims=True)
    t_idx = np.argsort(-np.abs(t), axis=1, kind="stable")[:, :k]
    p_idx = np.argsort(-np.abs(p), axis=1, kind="stable")[:, :k]
    overlaps = np.empty(P, dtype=np.float64)
    for i in range(P):
        ts = {int(g): (1 if t[i, g] > 0 else -1) for g in t_idx[i] if abs(t[i, g]) > 1e-12}
        ps = {int(g): (1 if p[i, g] > 0 else -1) for g in p_idx[i] if abs(p[i, g]) > 1e-12}
        overlaps[i] = sum(1 for g, s in ts.items() if ps.get(g, 0) == s) / float(k)
    return overlaps


def compute_source_scales(source_Y: np.ndarray, source_vm: Optional[np.ndarray]) -> Tuple[float, float]:
    S_Y = np.asarray(source_Y, dtype=np.float64)
    if source_vm is not None and not np.all(source_vm):
        m_H, m_Q = [], []
        for s in range(S_Y.shape[0]):
            vm = source_vm[s].astype(bool)
            Ys = S_Y[s, vm]
            Qs = Ys.mean(axis=0, keepdims=True)
            Hs = Ys - Qs
            m_H.append(float(np.mean(Hs ** 2)))
            m_Q.append(float(np.mean(Qs ** 2)))
        d_H = 1e-8 + float(np.mean(m_H))
        d_Q = d_H + float(np.mean(m_Q))
    else:
        S_Q = S_Y.mean(axis=1, keepdims=True)
        S_H = S_Y - S_Q
        d_H = 1e-8 + float(np.mean(S_H ** 2))
        d_Q = d_H + float(np.mean(S_Q ** 2))
    return d_H, d_Q


def score_fold_full(
    pred: np.ndarray,
    true: np.ndarray,
    d_H: float,
    d_Q: float,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    Y = np.asarray(true, dtype=np.float64)
    Yh = np.asarray(pred, dtype=np.float64)
    E = Yh - Y
    QE = E.mean(axis=0, keepdims=True)
    HE = E - QE
    per_pert_cmse = np.mean(HE ** 2, axis=1)
    mse_H = float(np.mean(per_pert_cmse))
    mse_Q = float(np.mean(QE ** 2))
    mse_raw = float(np.mean(E ** 2))

    decomp_err = abs(mse_raw - (mse_H + mse_Q))
    _require(decomp_err < 1e-10, f"Exact MSE decomposition invariant violated: {decomp_err}")

    L_fold = 0.9 * (mse_H / d_H) + 0.1 * (mse_Q / d_Q)

    Yc = Y - Y.mean(axis=0, keepdims=True)
    Yhc = Yh - Yh.mean(axis=0, keepdims=True)
    per_pert_r = _safe_pearson_rows(Yhc, Yc)
    per_pert_pds = _pds_l2_per_pert(Yh, Y)
    per_pert_top20 = _signed_top_k_per_pert(Yh, Y, k=20)

    pred_rms = float(np.sqrt(np.mean(Yhc ** 2)))
    true_rms = float(np.sqrt(np.mean(Yc ** 2)))
    cmse_zero = float(np.mean(Yc ** 2))
    pred_energy = float(np.sum(Yhc ** 2))
    cal_slope = float(np.sum(Yhc * Yc) / pred_energy) if pred_energy > 1e-12 else 0.0
    r2_zero = float(1.0 - mse_H / max(cmse_zero, 1e-12))

    _, _, Vt_t = np.linalg.svd(Yc, full_matrices=False)
    v0_t = Vt_t[0]
    y0_t = (Yc @ v0_t)[:, None] * v0_t[None, :]
    yh0_t = (Yhc @ v0_t)[:, None] * v0_t[None, :]
    err_tot = float(np.sum((Yhc - Yc) ** 2))
    true_m0_ef = float(np.sum(y0_t ** 2) / max(np.sum(Yc ** 2), 1e-12))
    pred_on_true_m0_ef = float(np.sum(yh0_t ** 2) / max(pred_energy, 1e-12)) if pred_energy > 1e-12 else 0.0
    true_m0_err_frac = float(np.sum((yh0_t - y0_t) ** 2) / max(err_tot, 1e-12))

    if pred_energy > 1e-12:
        _, _, Vt_p = np.linalg.svd(Yhc, full_matrices=False)
        v0_p = Vt_p[0]
        yp0 = (Yhc @ v0_p)[:, None] * v0_p[None, :]
        yt0 = (Yc @ v0_p)[:, None] * v0_p[None, :]
        pred_top1_ef = float(np.sum(yp0 ** 2) / pred_energy)
        pred_top1_err_frac = float(np.sum((yp0 - yt0) ** 2) / max(err_tot, 1e-12))
    else:
        pred_top1_ef = 0.0
        pred_top1_err_frac = 0.0

    metrics = {
        "L_fold": float(L_fold),
        "centered_mse": mse_H,
        "shared_mse": mse_Q,
        "raw_mse": mse_raw,
        "mse_decomp_abs_err": float(decomp_err),
        "d_H": float(d_H),
        "d_Q": float(d_Q),
        "pred_rms": pred_rms,
        "true_rms": true_rms,
        "norm_ratio": pred_rms / max(true_rms, 1e-12),
        "calibration_slope": cal_slope,
        "cmse_zero": cmse_zero,
        "r2_centered_vs_zero": r2_zero,
        "true_mode0_energy_frac": true_m0_ef,
        "pred_on_true_mode0_energy_frac": pred_on_true_m0_ef,
        "true_mode0_err_frac": true_m0_err_frac,
        "pred_top1_energy_frac": pred_top1_ef,
        "pred_top1_err_frac": pred_top1_err_frac,
        "centroid_pearson": float(np.mean(per_pert_r)),
        "raw_pearson": float(np.mean(_safe_pearson_rows(Yh, Y))),
        "pds_l2": float(np.mean(per_pert_pds)),
        "top20_signed_overlap": float(np.mean(per_pert_top20)),
    }
    per_pert = {"cmse": per_pert_cmse, "r_cent": per_pert_r, "pds": per_pert_pds, "top20": per_pert_top20}
    return metrics, per_pert


def build_shared_bootstrap_weights(
    P: int,
    n_boot: int,
    seed: int,
    clusters: Optional[np.ndarray] = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, P), dtype=np.int64)
    if clusters is not None:
        uniq = np.unique(clusters)
        K = len(uniq)
        _require(K >= 2, f"Cluster bootstrap requires >= 2 clusters, found {K}")
        c_idx = [np.flatnonzero(clusters == u) for u in uniq]
        draws = rng.integers(0, K, size=(n_boot, K))
        for b in range(n_boot):
            bc = np.bincount(draws[b], minlength=K)
            for ci, cnt in enumerate(bc):
                if cnt:
                    counts[b, c_idx[ci]] += int(cnt)
        W = counts.astype(np.float64)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    else:
        draws = rng.integers(0, P, size=(n_boot, P))
        rows = np.repeat(np.arange(n_boot, dtype=np.int64), P)
        np.add.at(counts, (rows, draws.ravel()), 1)
        W = counts.astype(np.float64) / float(P)
    return W


def slice_union_bootstrap_weights(W_union: np.ndarray, union_ids: List[str], fold_ids: List[str]) -> np.ndarray:
    id_to_col = {pid: idx for idx, pid in enumerate(union_ids)}
    cols = np.array([id_to_col[pid] for pid in fold_ids], dtype=np.int64)
    W_sub = np.asarray(W_union[:, cols], dtype=np.float64).copy()
    row_sums = W_sub.sum(axis=1, keepdims=True)
    empty = (row_sums[:, 0] <= 1e-12)
    if np.any(empty):
        W_sub[empty] = 1.0 / float(len(fold_ids))
        row_sums[empty] = 1.0
    W_sub /= row_sums
    return W_sub


def recentered_loss_bootstrap_series(
    E: np.ndarray,
    W: np.ndarray,
    d_H: float,
    d_Q: float,
    chunk: int = 250,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    E64 = np.asarray(E, dtype=np.float64)
    W64 = np.asarray(W, dtype=np.float64)
    _, G = E64.shape
    n_boot = W64.shape[0]

    mu = np.mean(E64, axis=0, keepdims=True)
    D = E64 - mu
    row_D2 = np.mean(D * D, axis=1)
    raw_D_boot = W64 @ row_D2

    smse_boot = np.empty(n_boot, dtype=np.float64)
    cmse_boot = np.empty(n_boot, dtype=np.float64)

    inv_G = 1.0 / float(G)
    active_cols = np.any(D != D[0:1], axis=0)
    D_act = D[:, active_cols]
    has_active = bool(D_act.shape[1] > 0)
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        Wc = W64[start:end]
        WD = Wc @ D
        EW = mu + WD
        smse_boot[start:end] = np.mean(EW * EW, axis=1)

        if not has_active:
            cmse_boot[start:end] = 0.0
            continue

        smse_D = np.mean(WD * WD, axis=1)
        raw_c = raw_D_boot[start:end]
        cmse_c = np.where(raw_c <= 0.0, 0.0, np.maximum(raw_c - smse_D, 0.0))

        need_exact = (raw_c > 0.0) & (smse_D > 0.25 * raw_c)
        if np.any(need_exact):
            for li in np.flatnonzero(need_exact):
                w_row = Wc[li]
                nz = w_row > 0.0
                wb = w_row[nz]
                Db = D_act[nz]
                mu_b = wb @ Db
                diff_b = Db - mu_b[None, :]
                cmse_c[li] = float(np.dot(wb, np.einsum("ij,ij->i", diff_b, diff_b)) * inv_G)
        cmse_boot[start:end] = cmse_c

    L_boot = 0.9 * (cmse_boot / float(d_H)) + 0.1 * (smse_boot / float(d_Q))
    return L_boot, cmse_boot, smse_boot


def bounded_paired_bootstrap_p(diff_boot: np.ndarray, tol: float = 1e-15) -> float:
    d = np.asarray(diff_boot, dtype=np.float64)
    B = len(d)
    if B == 0 or float(np.max(np.abs(d))) <= tol:
        return 1.0
    n_neg = float(np.sum(d < -tol))
    n_pos = float(np.sum(d > tol))
    n_tie = float(B) - n_neg - n_pos
    p_lo = (1.0 + n_neg + 0.5 * n_tie) / float(B + 1)
    p_hi = (1.0 + n_pos + 0.5 * n_tie) / float(B + 1)
    return float(min(1.0, 2.0 * min(p_lo, p_hi)))


def summarize_paired_boot(
    diff_boot: np.ndarray,
    point_diff: float,
    per_pert_diff: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    lo, hi = np.quantile(diff_boot, [0.025, 0.975])
    out: Dict[str, Any] = {
        "estimable": True,
        "delta": float(point_diff),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "boot_p_two_sided": bounded_paired_bootstrap_p(diff_boot),
    }
    if per_pert_diff is not None:
        nz = per_pert_diff[np.abs(per_pert_diff) > 1e-15]
        out["wilcoxon_p_supporting"] = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    return out


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    rmax = 0.0
    for rank, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, float(p) * float(m - rank)))
        adj[k] = rmax
    return adj


def pairwise_cosine_auroc_tiesafe(
    pred: np.ndarray,
    labels: np.ndarray,
    min_group_size: int = 2,
    exclude_labels: Tuple[str, ...] = ("Other", "Vehicle", "nan", ""),
    pert_ids: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    n_orig = len(labels)
    if pert_ids is not None:
        pids_str = np.asarray([str(x) for x in pert_ids], dtype=np.str_)
        _require(len(pids_str) == n_orig, "pert_ids length mismatch in pairwise_cosine_auroc_tiesafe")
        ord_idx = np.argsort(pids_str, kind="stable")
        P64 = np.asarray(pred, dtype=np.float64)[ord_idx]
        lbls = np.asarray([str(x) for x in labels], dtype=np.str_)[ord_idx]
    else:
        ord_idx = None
        P64 = np.asarray(pred, dtype=np.float64)
        lbls = np.asarray([str(x) for x in labels], dtype=np.str_)

    X = P64 - P64.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xu = np.where(norms > 1e-12, X / np.maximum(norms, 1e-12), 0.0)
    S = Xu @ Xu.T

    excl = set(exclude_labels)
    counts: Dict[str, int] = {}
    for lb in lbls.tolist():
        if lb not in excl:
            counts[lb] = counts.get(lb, 0) + 1
    eligible_ord = np.array([counts.get(lb, 0) >= min_group_size for lb in lbls.tolist()], dtype=bool)
    idx_elig = np.flatnonzero(eligible_ord)

    def _unorder(pp_arr: np.ndarray, elig_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if ord_idx is None:
            return pp_arr, elig_arr
        pp_out = np.empty_like(pp_arr)
        el_out = np.empty_like(elig_arr)
        pp_out[ord_idx] = pp_arr
        el_out[ord_idx] = elig_arr
        return pp_out, el_out

    if len(idx_elig) < 4:
        pp_u, el_u = _unorder(np.full(n_orig, np.nan, dtype=np.float64), np.zeros(n_orig, dtype=bool))
        return 0.5, pp_u, el_u

    S_sub = S[np.ix_(idx_elig, idx_elig)]
    lbl_sub = lbls[idx_elig]
    m = len(idx_elig)
    iu, ju = np.triu_indices(m, k=1)
    scores_arr = S_sub[iu, ju]
    y_arr = (lbl_sub[iu] == lbl_sub[ju]).astype(np.int32)
    n_pos = int(y_arr.sum())
    n_neg = int(len(y_arr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        pp_u, el_u = _unorder(np.full(n_orig, np.nan, dtype=np.float64), np.zeros(n_orig, dtype=bool))
        return 0.5, pp_u, el_u

    ranks = rankdata(scores_arr, method="average")
    auroc = float((ranks[y_arr == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    per_pert_ord = np.full(n_orig, np.nan, dtype=np.float64)
    for local_i, global_i in enumerate(idx_elig):
        other_mask = np.ones(m, dtype=bool)
        other_mask[local_i] = False
        sc_i = S_sub[local_i, other_mask]
        y_i = (lbl_sub[other_mask] == lbl_sub[local_i]).astype(np.int32)
        np_i = int(y_i.sum())
        nn_i = int(len(y_i) - np_i)
        if np_i > 0 and nn_i > 0:
            rk_i = rankdata(sc_i, method="average")
            per_pert_ord[global_i] = float((rk_i[y_i == 1].sum() - np_i * (np_i + 1) / 2.0) / (np_i * nn_i))
    pp_u, el_u = _unorder(per_pert_ord, np.isfinite(per_pert_ord))
    return auroc, pp_u, el_u


def paired_auroc_bootstrap(
    pp_a: np.ndarray,
    pp_b: np.ndarray,
    W: np.ndarray,
) -> Dict[str, Any]:
    valid = np.isfinite(pp_a) & np.isfinite(pp_b)
    if int(valid.sum()) < 5:
        return {
            "estimable": False,
            "n_eligible": int(valid.sum()),
            "n_empty_draws_uniform_fallback": 0,
            "empty_draw_frac": 0.0,
            "delta": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "boot_p_two_sided": 1.0,
        }
    Wv = np.asarray(W[:, valid], dtype=np.float64).copy()
    rs = Wv.sum(axis=1, keepdims=True)
    empty = rs[:, 0] <= 1e-12
    n_empty = int(np.sum(empty))
    if n_empty > 0:
        Wv[empty] = 1.0 / float(valid.sum())
        rs[empty] = 1.0
    Wv /= rs
    diff_v = (pp_a[valid] - pp_b[valid]).astype(np.float64)
    diff_boot = Wv @ diff_v
    res = summarize_paired_boot(diff_boot, float(diff_v.mean()), diff_v)
    res["estimand"] = "mean_per_perturbation_auroc"
    res["n_eligible"] = int(valid.sum())
    res["n_empty_draws_uniform_fallback"] = n_empty
    res["empty_draw_frac"] = float(n_empty / max(W.shape[0], 1))
    res["mean_a"] = float(pp_a[valid].mean())
    res["mean_b"] = float(pp_b[valid].mean())
    return res


def basal_gene_strata_analysis(
    pred_rebat: np.ndarray,
    pred_b6: np.ndarray,
    true_Y: np.ndarray,
    sb: np.ndarray,
    tb: np.ndarray,
    W: np.ndarray,
) -> Dict[str, Any]:
    b_src_mean = np.asarray(sb, dtype=np.float64).mean(axis=0)
    tb64 = np.asarray(tb, dtype=np.float64)
    Er_full = np.asarray(pred_rebat, dtype=np.float64) - np.asarray(true_Y, dtype=np.float64)
    Eb_full = np.asarray(pred_b6, dtype=np.float64) - np.asarray(true_Y, dtype=np.float64)
    strata = {
        "target_silenced (bt<0.05, bs>0.25)": (tb64 < 0.05) & (b_src_mean > 0.25),
        DEPLETED_STRATUM_KEY: (tb64 + 0.02) / (b_src_mean + 0.02) < 0.5,
        "basal_invariant (0.7<=(bt+0.05)/(bs+0.05)<=1.4)": ((tb64 + 0.05) / (b_src_mean + 0.05) >= 0.7) & ((tb64 + 0.05) / (b_src_mean + 0.05) <= 1.4),
        "target_enriched ((bt+0.02)/(bs+0.02) > 2.0)": (tb64 + 0.02) / (b_src_mean + 0.02) > 2.0,
        "target_activated (bt>0.25, bs<0.05)": (tb64 > 0.25) & (b_src_mean < 0.05),
    }
    out_strata = {}
    for sname, mask in strata.items():
        cnt = int(mask.sum())
        if cnt < 5:
            out_strata[sname] = {
                "n_genes": cnt,
                "paired_cmse_diff": {"estimable": False, "delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "boot_p_two_sided": 1.0},
            }
            continue
        Er_sub = Er_full[:, mask]
        Eb_sub = Eb_full[:, mask]
        HEr = Er_sub - Er_sub.mean(axis=0, keepdims=True)
        HEb = Eb_sub - Eb_sub.mean(axis=0, keepdims=True)
        er_p = np.mean(HEr ** 2, axis=1)
        eb_p = np.mean(HEb ** 2, axis=1)
        mse_r = float(er_p.mean())
        mse_b = float(eb_p.mean())
        _, cmse_r_boot, _ = recentered_loss_bootstrap_series(Er_sub, W, 1.0, 1.0)
        _, cmse_b_boot, _ = recentered_loss_bootstrap_series(Eb_sub, W, 1.0, 1.0)
        st = summarize_paired_boot(cmse_r_boot - cmse_b_boot, mse_r - mse_b, er_p - eb_p)
        out_strata[sname] = {
            "n_genes": cnt,
            "rebat_cmse": mse_r,
            "b6_cmse": mse_b,
            "rel_improvement_pct": float(100.0 * (mse_b - mse_r) / max(mse_b, 1e-12)),
            "paired_cmse_diff": st,
        }
    return {"strata": out_strata}


def _verify_all_commitments_before_truth(
    manifest: Dict[str, Any],
    out_dir: pathlib.Path,
    expected_schedule: Optional[List[Dict[str, Any]]] = None,
    expected_code_hashes: Optional[Dict[str, str]] = None,
    component_paths: Optional[Dict[str, pathlib.Path]] = None,
    pre_collected_truth_inodes: Optional[Set[Tuple[int, int]]] = None,
    expected_dir_inodes: Optional[Dict[str, Any]] = None,
    expected_truth_inodes: Optional[Dict[str, Tuple[int, int]]] = None,
    min_landlock_abi: int = 0,
    _instrumentation: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, np.ndarray]], Dict[str, Tuple[int, int]], Set[Tuple[int, int]]]:
    """GLOBAL PRE-TRUTH BARRIER (P0-09B-R7b):
    Pass 1A: Stat ALL truth archives FIRST (`os.lstat` only, rejecting missing, duplicate, or
             drifted identities vs expected_truth_inodes) BEFORE reading ANY live component,
             input, or prediction!
    Pass 1B: Verify live component files are physically disjoint from ALL protected truth inodes
             (including original expected_truth_inodes), then read each via `fstat`-verified open.
    Pass 1C: Validate ALL folds' exact-int dimensions, truth digests, paths, and input inodes
             across ALL folds FIRST, then validate ALL arms' confinement metadata (`landlock_abi`,
             `handled_fs`, `pre_landlock_threads`, `train_source_opens==1`, `registry_source_opens==1`),
             canonical paths, persistent subdirectory inodes, and prediction inode disjointness!
    Pass 2:  Open each input & prediction via `O_NOFOLLOW` + `os.fstat(fd)` BEFORE reading a single
             byte; verify exact digests, strict input schema, and strict float32 prediction dtype!
    """
    # Pass 1A: Collect ALL truth inodes FIRST (os.lstat only; zero opens!)
    if expected_schedule is not None:
        exp_fids = [fs["fold_id"] for fs in expected_schedule]
        got_fids = list(manifest["folds"].keys())
        _require(
            set(got_fids) == set(exp_fids) and len(got_fids) == len(exp_fids),
            f"Scheduled fold mismatch: missing={sorted(set(exp_fids)-set(got_fids))} extra={sorted(set(got_fids)-set(exp_fids))}",
        )
        exp_by_fid = {fs["fold_id"]: fs for fs in expected_schedule}
    else:
        exp_by_fid = {}

    known_truth_resolved: Set[str] = set()
    truth_inodes: Set[Tuple[int, int]] = set(pre_collected_truth_inodes or set()) | set((expected_truth_inodes or {}).values())
    for fs in (expected_schedule or []):
        tp = pathlib.Path(fs["truth_path"])
        known_truth_resolved.add(str(tp.resolve()))
        ti_s = _stat_inode(tp, f"schedule truth {fs['fold_id']}")
        if expected_truth_inodes is not None:
            _require(fs["fold_id"] in expected_truth_inodes and ti_s == expected_truth_inodes[fs["fold_id"]], f"Truth inode changed since Phase 1 on {fs['fold_id']}!")
        truth_inodes.add(ti_s)
    fold_truth_inodes: Dict[str, Tuple[int, int]] = {}
    seen_fold_truth_inodes: Set[Tuple[int, int]] = set()
    for fid, finfo in manifest["folds"].items():
        tp = pathlib.Path(finfo["truth_path"])
        known_truth_resolved.add(str(tp.resolve()))
        ti = _stat_inode(tp, f"truth {fid}")
        _require(ti not in seen_fold_truth_inodes, f"Duplicate truth physical inode across folds on {fid}")
        if expected_truth_inodes is not None:
            _require(fid in expected_truth_inodes and ti == expected_truth_inodes[fid], f"Manifest truth inode drifted since Phase 1 on {fid}!")
        seen_fold_truth_inodes.add(ti)
        fold_truth_inodes[fid] = ti
        truth_inodes.add(ti)
    if expected_truth_inodes is not None:
        _require(set(fold_truth_inodes.keys()) == set(expected_truth_inodes.keys()), "Manifest fold set mismatch vs expected_truth_inodes!")

    # Pass 1B: Live component physical disjointness from truth_inodes BEFORE hashing ANY component!
    eval_path_self = pathlib.Path(__file__)
    eval_ino = _stat_inode(eval_path_self, "evaluator")
    _require(eval_ino not in truth_inodes, "Evaluator file shares inode with a truth archive!")
    cur_eval_sha = sha256_bytes(_read_bytes_verified_inode(eval_path_self, eval_ino, truth_inodes, "evaluator", _instrumentation=_instrumentation))
    _require(
        manifest.get("evaluator_sha256") == cur_eval_sha,
        f"Evaluator SHA-256 mismatch: manifest={manifest.get('evaluator_sha256')} != running={cur_eval_sha}",
    )
    if expected_code_hashes:
        if expected_code_hashes.get("evaluator_sha256"):
            _require(
                cur_eval_sha == expected_code_hashes["evaluator_sha256"],
                f"Running evaluator SHA-256 mismatch vs frozen launch pin: {cur_eval_sha} != {expected_code_hashes['evaluator_sha256']}",
            )
        for key, exp_val in expected_code_hashes.items():
            if exp_val:
                actual_val = manifest.get(key)
                _require(actual_val == exp_val, f"Global commitment check failed: manifest[{key}] {actual_val} != {exp_val}")

    effective_comp_paths: Dict[str, pathlib.Path] = {}
    for sha_k, path_k in (
        ("rebat_train_sha256", "rebat_train_path"),
        ("registry_sha256", "registry_path"),
        ("sap_sha256", "sap_path"),
    ):
        if manifest.get(path_k) and manifest.get(sha_k):
            effective_comp_paths[sha_k] = pathlib.Path(manifest[path_k])
    if component_paths:
        effective_comp_paths.update(component_paths)
    # Stat ALL components for truth-inode disjointness FIRST before reading any component!
    comp_inodes: Dict[str, Tuple[pathlib.Path, Tuple[int, int]]] = {}
    for key, cpath in effective_comp_paths.items():
        _require(cpath is not None, f"Missing component path for {key}")
        c_ino = _stat_inode(cpath, f"component {key}")
        _require(c_ino not in truth_inodes, f"Component {key} shares inode with a truth archive!")
        comp_inodes[key] = (cpath, c_ino)
    for key, (cpath, c_ino) in comp_inodes.items():
        live_sha = sha256_bytes(_read_bytes_verified_inode(cpath, c_ino, truth_inodes, f"component {key}", _instrumentation=_instrumentation))
        if manifest.get(key):
            _require(live_sha == manifest[key], f"Execution-time component drift after Phase 1 ({key}): live={live_sha} != manifest={manifest[key]}")
        if expected_code_hashes and expected_code_hashes.get(key):
            _require(live_sha == expected_code_hashes[key], f"Execution-time component mismatch vs frozen pin ({key}): live={live_sha} != {expected_code_hashes[key]}")

    # Verify persisted directory inodes across predictions/ & predictions/<fid> if passed from Phase 1!
    if expected_dir_inodes is not None:
        _require(_dir_inode(out_dir, "--out-dir") == expected_dir_inodes["out_dir"], "--out-dir inode drifted between Phase 1 and Phase 2!")
        _require(_dir_inode(out_dir / "predictions", "predictions dir") == expected_dir_inodes["predictions"], "predictions/ dir inode drifted between Phase 1 and Phase 2!")
        for fid, f_ino in expected_dir_inodes.get("fold_dirs", {}).items():
            _require(_dir_inode(out_dir / "predictions" / fid, f"predictions/{fid}") == f_ino, f"predictions/{fid} dir inode drifted between Phase 1 and Phase 2!")

    # Pass 1C: Fold metadata, exact-int dims, & ALL-folds input inode collection FIRST!
    validated_inputs: List[Tuple[str, pathlib.Path, Tuple[int, int], str, Optional[str], int, int, int]] = []
    seen_input_inodes: Set[Tuple[int, int]] = set()
    for fid, finfo in manifest["folds"].items():
        _validate_safe_identifier(fid, "fold_id")
        ip_p = pathlib.Path(finfo["input_path"])
        tp_p = pathlib.Path(finfo["truth_path"])
        ip_res = ip_p.resolve()
        tp_res = tp_p.resolve()
        _require(str(ip_res) != str(tp_res), f"Input path equals truth path on {fid}")
        _require(str(ip_res) not in known_truth_resolved, f"Input path points to a truth archive on {fid}: {ip_res}")

        ii = _stat_inode(ip_p, f"input {fid}")
        _require(ii not in truth_inodes, f"Cross-category physical alias: input {fid} shares inode with a truth archive!")
        seen_input_inodes.add(ii)

        f_S = _check_exact_int(finfo.get("n_sources"), f"manifest[{fid}][n_sources]")
        f_P = _check_exact_int(finfo.get("n_perts"), f"manifest[{fid}][n_perts]")
        f_G = _check_exact_int(finfo.get("n_genes"), f"manifest[{fid}][n_genes]")

        efs = exp_by_fid.get(fid)
        if efs is not None:
            _require(finfo.get("cohort") == efs.get("cohort"), f"Cohort mismatch on {fid}: {finfo.get('cohort')} != {efs.get('cohort')}")
            _require(finfo.get("tier") == efs.get("tier"), f"Tier mismatch on {fid}: {finfo.get('tier')} != {efs.get('tier')}")
            _require(finfo.get("cluster_key") == efs.get("cluster_key"), f"Cluster key metadata mismatch on {fid}: {finfo.get('cluster_key')} != {efs.get('cluster_key')}")
            _require(f_S == _check_exact_int(efs.get("n_sources"), f"schedule[{fid}][n_sources]"), f"n_sources mismatch on {fid}")
            _require(f_P == _check_exact_int(efs.get("n_perts"), f"schedule[{fid}][n_perts]"), f"n_perts mismatch on {fid}")
            _require(f_G == _check_exact_int(efs.get("n_genes"), f"schedule[{fid}][n_genes]"), f"n_genes mismatch on {fid}")
            if efs.get("expected_truth_sha256") is not None:
                _require(
                    finfo.get("expected_truth_sha256") == efs["expected_truth_sha256"],
                    f"Recorded expected_truth_sha256 mismatch on {fid}: {finfo.get('expected_truth_sha256')} != {efs['expected_truth_sha256']}",
                )
            _require(str(ip_res) == str(pathlib.Path(efs["input_path"]).resolve()), f"Input path mismatch vs frozen schedule on {fid}")
            _require(str(tp_res) == str(pathlib.Path(efs["truth_path"]).resolve()), f"Truth path mismatch vs frozen schedule on {fid}")
            exp_arms = list(efs["arms"])
            got_arms = list(finfo["arms"].keys())
            _require(
                set(got_arms) == set(exp_arms) and len(got_arms) == len(exp_arms),
                f"Arm schedule mismatch on {fid}: missing={sorted(set(exp_arms)-set(got_arms))} extra={sorted(set(got_arms)-set(exp_arms))}",
            )

        validated_inputs.append((fid, ip_p, ii, str(finfo["input_sha256"]), efs.get("expected_input_sha256") if efs else None, f_S, f_P, f_G))

    # Arm-level metadata, canonical pred paths, & prediction inode disjointness vs ALL folds' inputs & truths!
    validated_preds: List[Tuple[str, str, pathlib.Path, Tuple[int, int], str]] = []
    seen_pred_relpaths: Set[str] = set()
    seen_pred_inodes: Set[Tuple[int, int]] = set()
    for fid, finfo in manifest["folds"].items():
        for arm, arec in finfo["arms"].items():
            exp_rel = _canonical_pred_relpath(fid, arm)
            raw_rel = str(arec.get("pred_relpath", ""))
            _require(raw_rel == exp_rel, f"Non-canonical or swapped pred_relpath for {fid}/{arm}: got '{raw_rel}', expected '{exp_rel}'")
            _require(exp_rel not in seen_pred_relpaths, f"Duplicate canonical prediction path: {exp_rel}")
            seen_pred_relpaths.add(exp_rel)
            psha = arec.get("pred_sha256")
            _require(isinstance(psha, str) and bool(HEX64_RE.fullmatch(psha)), f"Invalid pred_sha256 on {fid}/{arm}")
            for rk in ("runtime_sec", "peak_vram_mb"):
                rv = arec.get(rk)
                _require(isinstance(rv, (int, float)) and not isinstance(rv, bool) and np.isfinite(rv) and float(rv) >= 0.0, f"Missing/invalid {rk} on {fid}/{arm}: {rv!r}")
            # DC-3R7 Section 3: Strictly validate worker confinement & single-open metadata BEFORE opening ANY truth!
            man_min_abi = manifest.get("required_min_landlock_abi", 0)
            _require(type(man_min_abi) is int and man_min_abi >= 0, f"Invalid required_min_landlock_abi in manifest: {man_min_abi!r}")
            eff_min_abi = max(int(min_landlock_abi), int(man_min_abi))
            t_opens = arec.get("train_source_opens")
            r_opens = arec.get("registry_source_opens")
            _require(type(t_opens) is int and t_opens == 1, f"Invalid train_source_opens on {fid}/{arm}: {t_opens!r} (expected exact 1)")
            _require(type(r_opens) is int and r_opens == 1, f"Invalid registry_source_opens on {fid}/{arm}: {r_opens!r} (expected exact 1)")
            ll_abi = arec.get("landlock_abi")
            h_fs = arec.get("handled_fs")
            pre_thr = arec.get("pre_landlock_threads")
            _require(type(ll_abi) is int and ll_abi >= eff_min_abi, f"Worker landlock_abi={ll_abi!r} < required {eff_min_abi} on {fid}/{arm}")
            _require(type(h_fs) is int and h_fs >= 0, f"Invalid handled_fs on {fid}/{arm}: {h_fs!r}")
            if eff_min_abi > 0:
                req_mask = 0xFFFF if ll_abi >= 5 else (0x7FFF if ll_abi >= 3 else (0x3FFF if ll_abi == 2 else 0x1FFF))
                _require(h_fs == req_mask, f"Exact Landlock handled_fs mismatch for ABI {ll_abi}: got {hex(h_fs)}, required {hex(req_mask)} on {fid}/{arm}")
                _require(type(pre_thr) is int and pre_thr == 1, f"Worker pre_landlock_threads={pre_thr!r} != 1 on {fid}/{arm}")
            else:
                req_mask_any = 0 if ll_abi == 0 else (0xFFFF if ll_abi >= 5 else (0x7FFF if ll_abi >= 3 else (0x3FFF if ll_abi == 2 else 0x1FFF)))
                _require(h_fs == req_mask_any, f"Exact Landlock handled_fs mismatch for ABI {ll_abi}: got {hex(h_fs)}, required {hex(req_mask_any)} on {fid}/{arm}")
                _require(pre_thr is None or (type(pre_thr) is int and pre_thr == 1), f"Invalid pre_landlock_threads={pre_thr!r} on {fid}/{arm}")
            ppath = _validated_canonical_pred_path(out_dir, fid, arm)
            _require(str(ppath.resolve()) not in known_truth_resolved, f"Prediction path points to truth archive: {fid}/{arm}")
            pi = _stat_inode(ppath, f"prediction {fid}/{arm}")
            _require(pi not in seen_pred_inodes, f"Duplicate physical file alias (hardlink) across predictions: {fid}/{arm}")
            _require(pi not in truth_inodes, f"Cross-category physical alias: prediction {fid}/{arm} shares inode with a truth archive!")
            _require(pi not in seen_input_inodes, f"Cross-category physical alias: prediction {fid}/{arm} shares inode with an input archive!")
            seen_pred_inodes.add(pi)
            validated_preds.append((fid, arm, ppath, pi, psha))

    # Pass 2: fstat-verified single-read verification of ALL inputs & canonical float32 predictions (ZERO truth bytes read!)
    verified_inputs: Dict[str, Dict[str, Any]] = {}
    for fid, ip, exp_in_ino, recorded_sha, exp_sched_sha, exp_S, exp_P, exp_G in validated_inputs:
        raw_in = _read_bytes_verified_inode(ip, exp_in_ino, truth_inodes, f"input {fid}", _instrumentation=_instrumentation)
        cur_in_sha = sha256_bytes(raw_in)
        _require(cur_in_sha == recorded_sha, f"Input SHA-256 drifted since Phase 1 for {fid}")
        if exp_sched_sha:
            _require(cur_in_sha == exp_sched_sha, f"Input SHA-256 mismatch vs frozen schedule for {fid}")
        verified_inputs[fid] = _validate_input_bytes_schema(raw_in, ip.name, exp_S, exp_P, exp_G)

    verified_preds: Dict[str, Dict[str, np.ndarray]] = {}
    pred_forbidden_inodes = truth_inodes | seen_input_inodes
    for fid, arm, ppath, exp_p_ino, exp_psha in validated_preds:
        raw_pred = _read_bytes_verified_inode(ppath, exp_p_ino, pred_forbidden_inodes, f"prediction {fid}/{arm}", _instrumentation=_instrumentation)
        _require(sha256_bytes(raw_pred) == exp_psha, f"Committed prediction tampered before scoring: {fid}/{arm}")
        pred_arr = np.load(io.BytesIO(raw_pred), allow_pickle=False)
        _require(pred_arr.dtype == np.float32, f"Committed prediction dtype must be float32 on {fid}/{arm}, got {pred_arr.dtype}")
        P_exp, G_exp = verified_inputs[fid]["P"], verified_inputs[fid]["G"]
        _require(pred_arr.shape == (P_exp, G_exp) and bool(np.all(np.isfinite(pred_arr))), f"Invalid verified prediction array: {fid}/{arm}")
        verified_preds.setdefault(fid, {})[arm] = pred_arr

    return verified_inputs, verified_preds, fold_truth_inodes, (seen_input_inodes | seen_pred_inodes)


def _verify_all_truths_before_scoring(
    manifest: Dict[str, Any],
    verified_inputs: Dict[str, Dict[str, Any]],
    fold_truth_inodes: Dict[str, Tuple[int, int]],
    non_truth_inodes: Set[Tuple[int, int]],
    expected_schedule: Optional[List[Dict[str, Any]]] = None,
    _instrumentation: Optional[Dict[str, int]] = None,
) -> Dict[str, Dict[str, Any]]:
    exp_by_fid = {fs["fold_id"]: fs for fs in expected_schedule} if expected_schedule else {}
    verified_truths: Dict[str, Dict[str, Any]] = {}
    for fid, finfo in manifest["folds"].items():
        tp = pathlib.Path(finfo["truth_path"])
        _require(tp.exists(), f"Missing truth archive for {fid}: {tp}")
        efs = exp_by_fid.get(fid, {})
        vin = verified_inputs[fid]
        S, P, G, gid_k = vin["S"], vin["P"], vin["G"], vin["gid_k"]

        raw_tr = _read_bytes_verified_inode(
            tp,
            fold_truth_inodes[fid],
            non_truth_inodes,
            f"truth {fid}",
            is_truth=True,
            _instrumentation=_instrumentation,
        )
        tr_sha = sha256_bytes(raw_tr)
        exp_tr = efs.get("expected_truth_sha256") or finfo.get("expected_truth_sha256")
        if exp_tr:
            _require(tr_sha == exp_tr, f"Truth SHA-256 mismatch (swapped or altered truth archive!) for {fid}: {tr_sha} != {exp_tr}")

        cohort = str(finfo["cohort"])
        ckey = finfo.get("cluster_key")
        req_extra = set(REQUIRED_EXTRA_TRUTH_KEYS_BY_COHORT.get(cohort, set()))
        if ckey:
            req_extra.add(ckey)
        allowed_tr_keys = REQUIRED_TRUTH_KEYS | {gid_k} | req_extra

        with np.load(io.BytesIO(raw_tr), allow_pickle=False) as zt:
            tr_keys = set(zt.files)
            tr_gid_keys = [k for k in ("gene_ids", "gene_ensg") if k in tr_keys]
            _require(tr_gid_keys == [gid_k], f"{tp.name}: expected strictly single gene-ID key [{gid_k}], got {tr_gid_keys}")
            req_all = REQUIRED_TRUTH_KEYS | {gid_k} | req_extra
            _require(req_all.issubset(tr_keys), f"{tp.name}: missing required truth keys {sorted(req_all - tr_keys)}")
            _require(tr_keys.issubset(allowed_tr_keys), f"{tp.name}: unexpected truth keys {sorted(tr_keys - allowed_tr_keys)}")
            for k in zt.files:
                _require(zt[k].dtype != object, f"Forbidden object dtype in {tp.name}[{k}]")
            for fk in ("target_Y", "source_Y", "target_V_block", "target_V_cell"):
                _check_real_float_array(zt[fk], f"{tp.name}[{fk}]")
            _require(zt["target_Y"].shape == (P, G), f"{tp.name}: target_Y shape {zt['target_Y'].shape} != {(P, G)}")
            _require(zt["source_Y"].shape == (S, P, G), f"{tp.name}: source_Y shape {zt['source_Y'].shape} != {(S, P, G)}")
            _require(zt["target_V_block"].shape == (P, G) and zt["target_V_cell"].shape == (P, G), f"{tp.name}: target variance shape mismatch")
            _require(zt["target_n_cells"].shape == (P,), f"{tp.name}: target_n_cells shape mismatch")
            _check_nonneg_count_array(zt["target_n_cells"], f"{tp.name}[target_n_cells]", min_val=1)
            _require(float(zt["target_V_cell"].min()) >= 0.0 and float(zt["target_V_block"].min()) >= 0.0, f"{tp.name}: negative target variance")

            vm_in = vin["source_valid_mask"]
            vm_tr = _check_binary_array(zt["source_valid_mask"], f"{tp.name}[source_valid_mask]")
            _require(vm_tr.shape == (S, P) and np.array_equal(vm_in, vm_tr), f"source_valid_mask mismatch between input and truth on {fid}")
            _require(bool(np.array_equal(vin["source_Y"][vm_in], zt["source_Y"][vm_in])), f"Duplicated source_Y values mismatch between input and truth on {fid}")

            tname_tr = _check_scalar_str(zt["target_name"], f"{tp.name}[target_name]")
            snames_tr = _check_str_1d(zt["source_names"], S, f"{tp.name}[source_names]", unique=True)
            _require(tname_tr not in set(snames_tr), f"{tp.name}: target_name '{tname_tr}' overlaps source_names")
            _check_str_1d(zt["pert_names"], P, f"{tp.name}[pert_names]", unique=True)
            _check_str_1d(zt["gene_symbols"], G, f"{tp.name}[gene_symbols]", unique=True)
            _check_str_1d(zt[gid_k], G, f"{tp.name}[{gid_k}]", unique=True)
            _require(bool(np.array_equal(vin["pert_names"], zt["pert_names"])), f"pert_names mismatch on {fid}")
            _require(bool(np.array_equal(vin["gene_symbols"], zt["gene_symbols"])), f"gene_symbols mismatch on {fid}")
            _require(bool(np.array_equal(vin["gene_id_arr"], zt[gid_k])), f"{gid_k} mismatch on {fid}")
            _require(bool(np.array_equal(vin["source_names"], zt["source_names"])), f"source_names mismatch on {fid}")
            _require(bool(np.array_equal(vin["target_name"], zt["target_name"])), f"target_name mismatch on {fid}")

            for mk in req_extra:
                if mk in BOOLEAN_META_KEYS:
                    _check_bool_1d(zt[mk], P, f"{tp.name}[{mk}]")
                else:
                    mvals = _check_str_1d(zt[mk], P, f"{tp.name}[{mk}]", unique=False)
                    if mk in ("drug_pathway", "drug_target", "drug_pathway_l1"):
                        _require(
                            all(v.strip().lower() not in ("nan", "none", "null") for v in mvals),
                            f"Annotation key '{mk}' on {fid} contains forbidden literal nan/none/null label!",
                        )

            clusters_list = None
            if ckey:
                clusters_list = _check_str_1d(zt[ckey], P, f"{tp.name}[{ckey}]", unique=False)
                _require(
                    all(v.strip().lower() not in ("nan", "none", "null") for v in clusters_list),
                    f"Cluster key '{ckey}' on {fid} contains forbidden literal nan/none/null label!",
                )
                _require(len(set(clusters_list)) >= 2, f"Cluster key '{ckey}' on {fid} has < 2 distinct clusters ({len(set(clusters_list))})!")

            verified_truths[fid] = {
                "truth_sha256": tr_sha,
                "pert_names": zt["pert_names"].tolist(),
                "pert_names_arr": zt["pert_names"].copy(),
                "clusters": clusters_list,
                "target_Y": zt["target_Y"].copy(),
                "source_Y": zt["source_Y"].copy(),
                "source_valid_mask": vm_tr,
                "drug_pathway": zt["drug_pathway"].copy() if "drug_pathway" in tr_keys else None,
                "drug_pathway_l1": zt["drug_pathway_l1"].copy() if "drug_pathway_l1" in tr_keys else None,
            }
    return verified_truths


def _evaluate_registered_hypothesis_families(
    fold_reports: Dict[str, Any],
    cohort_macros: Dict[str, Any],
    bio_tests: Dict[str, Any],
    strict_full_families: bool = False,
) -> Dict[str, Any]:
    families: Dict[str, List[Dict[str, Any]]] = {k: [] for k in REGISTERED_HYPOTHESIS_IDS}

    def _add_hyp(fam: str, hid: str, cohort: str, comp: str, endpoint: str, unit: str, direction: str, stat_obj: Optional[Dict[str, Any]]):
        if stat_obj is None or not stat_obj.get("estimable", True):
            rec_ne: Dict[str, Any] = {
                "hypothesis_id": hid,
                "cohort": cohort,
                "comparison": comp,
                "endpoint": endpoint,
                "inferential_unit": unit,
                "direction": direction,
                "estimable": False,
                "delta": 0.0,
                "ci95_lo": 0.0,
                "ci95_hi": 0.0,
                "p_boot_two_sided": 1.0,
                "wilcoxon_p_supporting": None,
                "favorable_direction": False,
                "ci95_excludes_zero_favorably": False,
            }
            if stat_obj is not None and "n_empty_draws_uniform_fallback" in stat_obj:
                rec_ne["n_empty_draws_uniform_fallback"] = int(stat_obj["n_empty_draws_uniform_fallback"])
                rec_ne["empty_draw_frac"] = float(stat_obj["empty_draw_frac"])
            elif "auroc" in endpoint:
                rec_ne["n_empty_draws_uniform_fallback"] = 0
                rec_ne["empty_draw_frac"] = 0.0
            families[fam].append(rec_ne)
            return
        p_raw = float(stat_obj["boot_p_two_sided"])
        delta = float(stat_obj["delta"])
        ci_lo = float(stat_obj["ci95_lo"])
        ci_hi = float(stat_obj["ci95_hi"])
        favorable = (delta < 0.0) if direction == "lower_better" else (delta > 0.0)
        ci_excludes_zero = (ci_hi < 0.0) if direction == "lower_better" else (ci_lo > 0.0)
        rec_h = {
            "hypothesis_id": hid,
            "cohort": cohort,
            "comparison": comp,
            "endpoint": endpoint,
            "inferential_unit": unit,
            "direction": direction,
            "estimable": True,
            "delta": delta,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "p_boot_two_sided": p_raw,
            "wilcoxon_p_supporting": stat_obj.get("wilcoxon_p_supporting"),
            "favorable_direction": favorable,
            "ci95_excludes_zero_favorably": ci_excludes_zero,
        }
        if "n_empty_draws_uniform_fallback" in stat_obj:
            rec_h["n_empty_draws_uniform_fallback"] = int(stat_obj["n_empty_draws_uniform_fallback"])
            rec_h["empty_draw_frac"] = float(stat_obj["empty_draw_frac"])
        families[fam].append(rec_h)

    if "jurkat_all4_trans" in fold_reports:
        jf = fold_reports["jurkat_all4_trans"]
        for base in ("B2_source_pert_mean", "B5_source_ridge", "B6_bipert_inspired_lowrank", "B7_basal_gated_linear", "B8_matched_mlp", "B9_reduced_rank_regression", "B10_cpa_style_ae", "B11_linear_basal_shift", "B12_zo1_basal_ratio", "B13_calibrated_lowrank"):
            if base in jf["paired_vs_rebat"]["L"]:
                _add_hyp("F1_primary_jurkat_predictive", f"F1_L_vs_{base}", "jurkat_all4_trans", f"ReBaT vs {base}", "L_fold", "perturbation (P=1264)", "lower_better", jf["paired_vs_rebat"]["L"][base])
        for base in ("B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank"):
            if base in jf["paired_vs_rebat"]["cmse"]:
                _add_hyp("F1_primary_jurkat_predictive", f"F1_cMSE_vs_{base}", "jurkat_all4_trans", f"ReBaT vs {base}", "centered_mse", "perturbation (P=1264)", "lower_better", jf["paired_vs_rebat"]["cmse"][base])

        for arm in ("G4_2_Substitution", "G4_3_FloorControlledSub"):
            if arm in jf["paired_vs_rebat"]["L"]:
                _add_hyp("F2_primary_jurkat_basal", f"F2_L_vs_{arm}", "jurkat_all4_trans", f"ReBaT vs {arm}", "L_fold", "perturbation (P=1264)", "lower_better", jf["paired_vs_rebat"]["L"][arm])
                _add_hyp("F2_primary_jurkat_basal", f"F2_cMSE_vs_{arm}", "jurkat_all4_trans", f"ReBaT vs {arm}", "centered_mse", "perturbation (P=1264)", "lower_better", jf["paired_vs_rebat"]["cmse"][arm])

        for mkey, ep in (("r_cent", "centroid_pearson"), ("top20", "top20_signed_overlap"), ("pds", "pds_l2")):
            for base in ("B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank"):
                if base in jf["paired_vs_rebat"][mkey]:
                    _add_hyp("F4_sensitivities_and_secondary", f"F4_jurkat_{ep}_vs_{base}", "jurkat_all4_trans", f"ReBaT vs {base}", ep, "perturbation (P=1264)", "higher_better", jf["paired_vs_rebat"][mkey][base])

    for cname, unit_desc in (
        ("sciplex3_primary", "drug_pathway_l1 cluster (2-context macro)"),
        ("op3_primary", "compound (4-cell-type macro)"),
        ("frangieh21_secondary", "perturbation (3-context macro)"),
    ):
        if cname in cohort_macros:
            cm = cohort_macros[cname]
            for arm in ("B2_source_pert_mean", "B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank", "G4_3_FloorControlledSub"):
                if arm in cm["paired_vs_rebat"]:
                    _add_hyp("F3_key_secondary_external", f"F3_{cname}_L_vs_{arm}", cname, f"ReBaT vs {arm}", "L_fold_macro", unit_desc, "lower_better", cm["paired_vs_rebat"][arm]["L_diff"])

    for fid in ("jurkat_all4_unrestricted2000", "jurkat_ge2dev_trans", "sciplex3_K562"):
        if fid in fold_reports and "B6_bipert_inspired_lowrank" in fold_reports[fid]["paired_vs_rebat"]["L"]:
            ck_used = fold_reports[fid].get("bootstrap_clustered_by")
            unit_lbl = f"{ck_used} cluster ({fid})" if ck_used else f"perturbation ({fid})"
            _add_hyp("F4_sensitivities_and_secondary", f"F4_{fid}_L_vs_B6", fid, "ReBaT vs B6_bipert_inspired_lowrank", "L_fold", unit_lbl, "lower_better", fold_reports[fid]["paired_vs_rebat"]["L"]["B6_bipert_inspired_lowrank"])
    for cname in ("op3_noposctrl_133", "op3_plate_matched", "op3_donor_disjoint", "frangieh21_guide_disjoint", "sealed20_trans"):
        if cname in cohort_macros and "B6_bipert_inspired_lowrank" in cohort_macros[cname]["paired_vs_rebat"]:
            _add_hyp("F4_sensitivities_and_secondary", f"F4_{cname}_L_vs_B6", cname, "ReBaT vs B6_bipert_inspired_lowrank", "L_fold_macro", f"identity-aligned macro ({cname})", "lower_better", cohort_macros[cname]["paired_vs_rebat"]["B6_bipert_inspired_lowrank"]["L_diff"])

    if "sciplex3_primary" in cohort_macros:
        _add_hyp("F5_biological_validation", "F5_sciplex3_moa_l1_auroc_vs_B6", "sciplex3_primary", "ReBaT vs B6_bipert_inspired_lowrank", "moa_l1_mean_per_pert_auroc", "drug_pathway_l1 cluster", "higher_better", bio_tests.get("sciplex3_primary_moa_l1_vs_B6"))
    if "jurkat_all4_trans" in fold_reports:
        for base in ("B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank", "B2_source_pert_mean"):
            k = f"jurkat_func_module_auroc_vs_{base}"
            _add_hyp("F5_biological_validation", f"F5_{k}", "jurkat_all4_trans", f"ReBaT vs {base}", "functional_module_mean_per_pert_auroc", "perturbation (module-annotated)", "higher_better", bio_tests.get(k))
        _add_hyp("F5_biological_validation", "F5_jurkat_basal_depleted_cmse_vs_B6", "jurkat_all4_trans", "ReBaT vs B6_bipert_inspired_lowrank", "basal_depleted_genes_cmse", "perturbation (P=1264, recentered)", "lower_better", bio_tests.get("jurkat_basal_depleted_cmse_vs_B6"))

    if strict_full_families:
        for fname, exp_ids in REGISTERED_HYPOTHESIS_IDS.items():
            got_ids = [h["hypothesis_id"] for h in families[fname]]
            _require(
                got_ids == exp_ids,
                f"Registered family {fname} ID/cardinality mismatch: expected {len(exp_ids)} ({exp_ids}), got {len(got_ids)} ({got_ids})",
            )

    out_families: Dict[str, Any] = {}
    for fname, hyps in families.items():
        if not hyps:
            out_families[fname] = {"n_hypotheses": 0, "alpha": 0.05, "hypotheses": []}
            continue
        raw_map = {h["hypothesis_id"]: h["p_boot_two_sided"] for h in hyps}
        adj_map = holm_bonferroni(raw_map)
        for h in hyps:
            p_adj = adj_map[h["hypothesis_id"]]
            h["p_holm_family"] = float(p_adj)
            h["significant_holm_0_05"] = bool(h["estimable"] and h["favorable_direction"] and (p_adj < 0.05))
        out_families[fname] = {
            "n_hypotheses": len(hyps),
            "n_estimable": int(sum(1 for h in hyps if h["estimable"])),
            "alpha": 0.05,
            "n_significant_favorable": int(sum(1 for h in hyps if h["significant_holm_0_05"])),
            "hypotheses": hyps,
        }

    f1_by_id = {h["hypothesis_id"]: h for h in out_families["F1_primary_jurkat_predictive"]["hypotheses"]}
    joint_primary = {}
    for base in ("B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank"):
        hL = f1_by_id.get(f"F1_L_vs_{base}")
        hC = f1_by_id.get(f"F1_cMSE_vs_{base}")
        if hL and hC:
            joint_primary[f"ReBaT_vs_{base}"] = {
                "L_pass": bool(hL["significant_holm_0_05"]),
                "cMSE_pass": bool(hC["significant_holm_0_05"]),
                "joint_primary_claim_accepted": bool(hL["significant_holm_0_05"] and hC["significant_holm_0_05"]),
            }
    out_families["joint_primary_decision_summary"] = joint_primary
    return out_families


def phase2_score_committed(
    commit_manifest_path: pathlib.Path,
    out_dir: pathlib.Path,
    n_boot: int = PRODUCTION_N_BOOT,
    expected_schedule: Optional[List[Dict[str, Any]]] = None,
    expected_code_hashes: Optional[Dict[str, str]] = None,
    component_paths: Optional[Dict[str, pathlib.Path]] = None,
    expected_commit_manifest_sha256: Optional[str] = None,
    expected_dir_inodes: Optional[Dict[str, Any]] = None,
    expected_truth_inodes: Optional[Dict[str, Tuple[int, int]]] = None,
    min_landlock_abi: Optional[int] = None,
    strict_full_families: bool = False,
    _instrumentation: Optional[Dict[str, int]] = None,
    _post_verify_hook: Optional[Any] = None,
    rehearsal_forbidden_check: bool = False,
    require_fresh_report: bool = False,
) -> Dict[str, Any]:
    if _instrumentation is not None:
        _instrumentation["truth_open_attempts"] = 0
        _instrumentation["truth_files_opened"] = 0
        _instrumentation["truth_bytes_read"] = 0
        _instrumentation["unexpected_forbidden_fd_opens"] = 0

    eff_min_abi = (MIN_PRODUCTION_LANDLOCK_ABI if sys.platform.startswith("linux") else 0) if min_landlock_abi is None else int(min_landlock_abi)

    out_abs = _check_dir_target_safe(out_dir, "--out-dir")
    out_inode = _dir_inode(out_abs, "--out-dir")
    if expected_dir_inodes is not None:
        _require(out_inode == expected_dir_inodes["out_dir"], "--out-dir inode drifted before Phase 2!")
    report_path = _check_file_dest_safe(
        out_abs / "locked_evaluation_report_v1_10.json",
        out_abs,
        "locked_evaluation_report_v1_10.json",
        check_forbidden=rehearsal_forbidden_check,
        require_absent=require_fresh_report,
    )

    # P0-09B-R7b: Protect BOTH original expected_truth_inodes AND live scheduled truth inodes BEFORE reading commit_manifest_path!
    protected_truth_inodes: Set[Tuple[int, int]] = set((expected_truth_inodes or {}).values())
    seen_sched_truth: Set[Tuple[int, int]] = set()
    for fs in (expected_schedule or []):
        fid_s = fs["fold_id"]
        tp = pathlib.Path(fs["truth_path"])
        ti = _stat_inode(tp, f"schedule truth {fid_s}")
        _require(ti not in seen_sched_truth, f"Duplicate physical truth inode in schedule: {fid_s}")
        if expected_truth_inodes is not None:
            _require(fid_s in expected_truth_inodes and ti == expected_truth_inodes[fid_s], f"Scheduled truth inode changed since Phase 1 on {fid_s}!")
        seen_sched_truth.add(ti)
        protected_truth_inodes.add(ti)
    if expected_truth_inodes is not None and expected_schedule is not None:
        _require(set(expected_truth_inodes.keys()) == {fs["fold_id"] for fs in expected_schedule}, "Schedule fold set mismatch vs expected_truth_inodes!")

    cm_ino = _stat_inode(commit_manifest_path, "commit_manifest_path")
    _require(cm_ino not in protected_truth_inodes, "Commitment manifest shares physical inode with a protected truth archive!")
    raw_cm = _read_bytes_verified_inode(
        commit_manifest_path,
        cm_ino,
        protected_truth_inodes,
        "commit_manifest_path",
        _instrumentation=_instrumentation,
    )
    commit_sha = sha256_bytes(raw_cm)
    if expected_commit_manifest_sha256:
        _require(
            commit_sha == expected_commit_manifest_sha256,
            f"Phase 1 commit manifest altered before Phase 2: {commit_sha} != {expected_commit_manifest_sha256}",
        )
    manifest = json.loads(raw_cm.decode("utf-8"))

    print("\n[Phase 2.0] Global pre-truth verification & fstat-verified single-read commitment snapshots...", flush=True)
    verified_inputs, verified_preds, fold_truth_inodes, non_truth_inodes = _verify_all_commitments_before_truth(
        manifest,
        out_abs,
        expected_schedule=expected_schedule,
        expected_code_hashes=expected_code_hashes,
        component_paths=component_paths,
        pre_collected_truth_inodes=protected_truth_inodes,
        expected_dir_inodes=expected_dir_inodes,
        expected_truth_inodes=expected_truth_inodes,
        min_landlock_abi=eff_min_abi,
        _instrumentation=_instrumentation,
    )

    print("[Phase 2.1] Single-read fstat-verified truth digests, 1:1 required schemas, & snapshots...", flush=True)
    verified_truths = _verify_all_truths_before_scoring(
        manifest,
        verified_inputs=verified_inputs,
        fold_truth_inodes=fold_truth_inodes,
        non_truth_inodes=non_truth_inodes,
        expected_schedule=expected_schedule,
        _instrumentation=_instrumentation,
    )

    if _post_verify_hook is not None:
        _post_verify_hook()

    print(f"[Phase 2.2] Scoring 100% from canonically-ordered verified snapshots (n_boot={n_boot}, zero filesystem re-reads)...", flush=True)

    cohort_to_fids: Dict[str, List[str]] = {}
    for fid, finfo in manifest["folds"].items():
        cohort_to_fids.setdefault(finfo["cohort"], []).append(fid)

    fold_W: Dict[str, np.ndarray] = {}
    cohort_W_union: Dict[str, Tuple[List[str], np.ndarray]] = {}
    cohort_union_info: Dict[str, Dict[str, Any]] = {}
    for cohort, fids in cohort_to_fids.items():
        all_pids: Set[str] = set()
        pid_to_cluster: Dict[str, str] = {}
        is_clustered = any(manifest["folds"][f].get("cluster_key") is not None for f in fids)
        for f in fids:
            p_list = verified_truths[f]["pert_names"]
            all_pids.update(p_list)
            if is_clustered:
                c_list = verified_truths[f]["clusters"]
                _require(c_list is not None and len(c_list) == len(p_list), f"Missing clusters on {f}")
                for pid, cl in zip(p_list, c_list):
                    if pid in pid_to_cluster:
                        _require(pid_to_cluster[pid] == cl, f"Inconsistent cluster label for {pid} across {cohort}")
                    pid_to_cluster[pid] = cl
        union_ids = sorted(all_pids)
        union_clusters = np.asarray([pid_to_cluster[p] for p in union_ids], dtype=np.str_) if is_clustered else None
        W_union = build_shared_bootstrap_weights(len(union_ids), n_boot, PAIRED_SEED, clusters=union_clusters)
        cohort_W_union[cohort] = (union_ids, W_union)
        cohort_union_info[cohort] = {"n_union_perts": len(union_ids), "clustered": is_clustered, "identity_aligned_shared_draws": True}
        for f in fids:
            canon_fids = sorted(verified_truths[f]["pert_names"])
            fold_W[f] = slice_union_bootstrap_weights(W_union, union_ids, canon_fids)

    fold_reports: Dict[str, Any] = {}
    cohort_boot_cache: Dict[str, List[Dict[str, Any]]] = {}
    bio_tests: Dict[str, Any] = {}
    sciplex3_moa_by_pid: Dict[str, Dict[str, Dict[str, float]]] = {}

    for fid, finfo in manifest["folds"].items():
        vin = verified_inputs[fid]
        vtr = verified_truths[fid]
        raw_pnames = vtr["pert_names_arr"]
        canon_ord = np.argsort(np.asarray([str(x) for x in raw_pnames], dtype=np.str_), kind="stable")
        pert_names = raw_pnames[canon_ord]
        true_Y = vtr["target_Y"][canon_ord]
        source_Y = vtr["source_Y"][:, canon_ord, :]
        source_vm = vtr["source_valid_mask"][:, canon_ord]
        sb = vin["source_basal"]
        tb = vin["target_basal"]
        drug_pathway = vtr["drug_pathway"][canon_ord] if vtr["drug_pathway"] is not None else None
        drug_pathway_l1 = vtr["drug_pathway_l1"][canon_ord] if vtr["drug_pathway_l1"] is not None else None

        P, G = true_Y.shape
        d_H, d_Q = compute_source_scales(source_Y, source_vm)
        W = fold_W[fid]

        arm_metrics: Dict[str, Any] = {}
        arm_pp: Dict[str, Dict[str, np.ndarray]] = {}
        arm_boot: Dict[str, Dict[str, np.ndarray]] = {}
        preds_keep: Dict[str, np.ndarray] = {}

        is_jurkat_primary = (fid == "jurkat_all4_trans")
        j_mod_labels = np.asarray([assign_jurkat_functional_module(p) for p in pert_names.tolist()], dtype=np.str_) if is_jurkat_primary else None
        j_mod_pp: Dict[str, np.ndarray] = {}

        for arm, arec in finfo["arms"].items():
            pred = verified_preds[fid][arm][canon_ord]
            met, pp = score_fold_full(pred, true_Y, d_H, d_Q)
            met["runtime_sec"] = arec["runtime_sec"]
            met["peak_vram_mb"] = arec["peak_vram_mb"]
            met["landlock_abi"] = arec.get("landlock_abi", 0)
            met["handled_fs"] = arec.get("handled_fs", 0)
            if arec.get("internal_diagnostics"):
                met["internal_diagnostics"] = arec["internal_diagnostics"]
            if drug_pathway is not None:
                au, pp_au, _ = pairwise_cosine_auroc_tiesafe(pred, drug_pathway, min_group_size=2, pert_ids=pert_names)
                met["moa_auroc_pathway_pooled_pairwise"] = au
                fin_p = np.isfinite(pp_au)
                met["moa_auroc_pathway_mean_per_pert"] = float(pp_au[fin_p].mean()) if np.any(fin_p) else None
            if drug_pathway_l1 is not None:
                au1, pp_au1, _ = pairwise_cosine_auroc_tiesafe(pred, drug_pathway_l1, min_group_size=2, pert_ids=pert_names)
                met["moa_auroc_l1_pooled_pairwise"] = au1
                fin_l1 = np.isfinite(pp_au1)
                met["moa_auroc_l1_mean_per_pert"] = float(pp_au1[fin_l1].mean()) if np.any(fin_l1) else None
                if finfo["cohort"] == "sciplex3_primary" and arm in ("ReBaT", "B6_bipert_inspired_lowrank"):
                    sciplex3_moa_by_pid.setdefault(fid, {})[arm] = {
                        str(pid): float(val) for pid, val in zip(pert_names.tolist(), pp_au1.tolist())
                    }
            if is_jurkat_primary and j_mod_labels is not None:
                j_au, j_pp, _ = pairwise_cosine_auroc_tiesafe(pred, j_mod_labels, min_group_size=5, pert_ids=pert_names)
                met["jurkat_func_module_auroc_pooled_pairwise"] = j_au
                fin_j = np.isfinite(j_pp)
                met["jurkat_func_module_auroc_mean_per_pert"] = float(j_pp[fin_j].mean()) if np.any(fin_j) else None
                if arm in ("ReBaT", "B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank", "B2_source_pert_mean"):
                    j_mod_pp[arm] = j_pp

            arm_metrics[arm] = met
            arm_pp[arm] = pp

            E = np.asarray(pred, dtype=np.float64) - np.asarray(true_Y, dtype=np.float64)
            L_b, c_b, _ = recentered_loss_bootstrap_series(E, W, d_H, d_Q)
            r_b = W @ pp["r_cent"]
            t_b = W @ pp["top20"]
            pds_b = W @ pp["pds"]
            arm_boot[arm] = {"L": L_b, "cmse": c_b, "r_cent": r_b, "top20": t_b, "pds": pds_b}
            if arm in ("ReBaT", "B6_bipert_inspired_lowrank"):
                preds_keep[arm] = pred

        j_mod_summary = None
        if is_jurkat_primary and j_mod_labels is not None:
            true_j_au, true_j_pp, j_elig = pairwise_cosine_auroc_tiesafe(true_Y, j_mod_labels, min_group_size=5, pert_ids=pert_names)
            mod_counts = {m: int(np.sum(j_mod_labels == m)) for m in sorted(set(j_mod_labels.tolist())) if m != "Other" and int(np.sum(j_mod_labels == m)) >= 5}
            fin_tj = np.isfinite(true_j_pp)
            j_mod_summary = {
                "true_Y_auroc_pooled_pairwise": true_j_au,
                "true_Y_auroc_mean_per_pert": float(true_j_pp[fin_tj].mean()) if np.any(fin_tj) else None,
                "n_eligible_perts": int(j_elig.sum()),
                "module_counts": mod_counts,
                "paired_vs_rebat": {},
            }
            if "ReBaT" in j_mod_pp:
                for base in ("B6_bipert_inspired_lowrank", "B12_zo1_basal_ratio", "B13_calibrated_lowrank", "B2_source_pert_mean"):
                    if base in j_mod_pp:
                        res_jm = paired_auroc_bootstrap(j_mod_pp["ReBaT"], j_mod_pp[base], W)
                        j_mod_summary["paired_vs_rebat"][base] = res_jm
                        bio_tests[f"jurkat_func_module_auroc_vs_{base}"] = res_jm

        paired_vs_rebat: Dict[str, Dict[str, Any]] = {}
        for mkey, pkey in [("L", "L_fold"), ("cmse", "centered_mse"), ("r_cent", "centroid_pearson"), ("top20", "top20_signed_overlap"), ("pds", "pds_l2")]:
            entry = {}
            for arm in arm_metrics:
                if arm == "ReBaT":
                    continue
                diff_b = arm_boot["ReBaT"][mkey] - arm_boot[arm][mkey]
                pt = arm_metrics["ReBaT"][pkey] - arm_metrics[arm][pkey]
                pp_diff = (arm_pp["ReBaT"][mkey] - arm_pp[arm][mkey]) if mkey in arm_pp["ReBaT"] else None
                entry[arm] = summarize_paired_boot(diff_b, pt, pp_diff)
            paired_vs_rebat[mkey] = entry

        basal_summary: Dict[str, Any] = {}
        if "G4_2_Substitution" in arm_metrics:
            Lr = arm_metrics["ReBaT"]["L_fold"]
            Ls = arm_metrics["G4_2_Substitution"]["L_fold"]
            basal_summary["ReBaT_total_sub_gain_rel_pct"] = float(100.0 * (Ls - Lr) / max(Ls, 1e-12))
            if "G4_3_FloorControlledSub" in arm_metrics:
                Lfc = arm_metrics["G4_3_FloorControlledSub"]["L_fold"]
                basal_summary["ReBaT_floor_controlled_sub_gain_rel_pct"] = float(100.0 * (Lfc - Lr) / max(Lfc, 1e-12))
        for arm in arm_metrics:
            if arm.endswith("__basal_sub"):
                base = arm[: -len("__basal_sub")]
                if base in arm_metrics:
                    Lb = arm_metrics[base]["L_fold"]
                    Ls = arm_metrics[arm]["L_fold"]
                    basal_summary[f"{base}_sub_gain_rel_pct"] = float(100.0 * (Ls - Lb) / max(Ls, 1e-12))

        mech = None
        if "ReBaT" in preds_keep and "B6_bipert_inspired_lowrank" in preds_keep:
            mech = basal_gene_strata_analysis(preds_keep["ReBaT"], preds_keep["B6_bipert_inspired_lowrank"], true_Y, sb, tb, W)
            if is_jurkat_primary:
                bio_tests["jurkat_basal_depleted_cmse_vs_B6"] = mech["strata"][DEPLETED_STRATUM_KEY]["paired_cmse_diff"]

        fold_reports[fid] = {
            "cohort": finfo["cohort"],
            "tier": finfo["tier"],
            "n_perts": int(P),
            "n_genes": int(G),
            "n_sources": int(source_Y.shape[0]),
            "input_sha256": finfo["input_sha256"],
            "truth_sha256": vtr["truth_sha256"],
            "bootstrap_clustered_by": finfo.get("cluster_key"),
            "arms": arm_metrics,
            "paired_vs_rebat": paired_vs_rebat,
            "basal_summary": basal_summary,
            "mechanistic_basal_analysis": mech,
            "jurkat_functional_modules": j_mod_summary,
        }
        cohort_boot_cache.setdefault(finfo["cohort"], []).append({"fold_id": fid, "arm_metrics": arm_metrics, "arm_boot": arm_boot})

        mr = arm_metrics["ReBaT"]
        mb6 = arm_metrics.get("B6_bipert_inspired_lowrank", {})
        print(
            f"  [{fid:28s}] ReBaT L={mr['L_fold']:.5f} (B6={mb6.get('L_fold', float('nan')):.5f}) "
            f"cMSE={mr['centered_mse']:.6f} r={mr['centroid_pearson']:.4f} PDS={mr['pds_l2']:.4f} "
            f"Top20={mr['top20_signed_overlap']:.4f} cal={mr['calibration_slope']:.2f} "
            f"R2z={mr['r2_centered_vs_zero']:+.3f} sub={basal_summary.get('ReBaT_total_sub_gain_rel_pct', 0.0):+.2f}% "
            f"fcSub={basal_summary.get('ReBaT_floor_controlled_sub_gain_rel_pct', 0.0):+.2f}%",
            flush=True,
        )

    if len(sciplex3_moa_by_pid) == 2 and "sciplex3_primary" in cohort_W_union:
        f_list = sorted(sciplex3_moa_by_pid.keys())
        union_ids_sp, W_union_sp = cohort_W_union["sciplex3_primary"]
        p0_keys = set(sciplex3_moa_by_pid[f_list[0]]["ReBaT"].keys())
        p1_keys = set(sciplex3_moa_by_pid[f_list[1]]["ReBaT"].keys())
        _require(p0_keys == p1_keys == set(union_ids_sp), "SciPlex3 primary contexts have mismatched perturbation sets!")
        pp_r = np.array([
            0.5 * (sciplex3_moa_by_pid[f_list[0]]["ReBaT"][pid] + sciplex3_moa_by_pid[f_list[1]]["ReBaT"][pid])
            for pid in union_ids_sp
        ], dtype=np.float64)
        pp_b = np.array([
            0.5 * (sciplex3_moa_by_pid[f_list[0]]["B6_bipert_inspired_lowrank"][pid] + sciplex3_moa_by_pid[f_list[1]]["B6_bipert_inspired_lowrank"][pid])
            for pid in union_ids_sp
        ], dtype=np.float64)
        bio_tests["sciplex3_primary_moa_l1_vs_B6"] = paired_auroc_bootstrap(pp_r, pp_b, W_union_sp)

    cohort_macros: Dict[str, Any] = {}
    for cohort, items in cohort_boot_cache.items():
        if len(items) < 2:
            continue
        common_arms = sorted(set.intersection(*(set(it["arm_metrics"].keys()) for it in items)))
        macro_arms = {}
        for arm in common_arms:
            macro_arms[arm] = {
                k: float(np.mean([it["arm_metrics"][arm][k] for it in items]))
                for k in ("L_fold", "centered_mse", "shared_mse", "raw_mse", "centroid_pearson", "pds_l2", "top20_signed_overlap", "r2_centered_vs_zero", "calibration_slope", "norm_ratio")
            }
        macro_paired = {}
        for arm in common_arms:
            if arm == "ReBaT":
                continue
            L_rb = np.mean([it["arm_boot"]["ReBaT"]["L"] for it in items], axis=0)
            L_ab = np.mean([it["arm_boot"][arm]["L"] for it in items], axis=0)
            c_rb = np.mean([it["arm_boot"]["ReBaT"]["cmse"] for it in items], axis=0)
            c_ab = np.mean([it["arm_boot"][arm]["cmse"] for it in items], axis=0)
            r_rb = np.mean([it["arm_boot"]["ReBaT"]["r_cent"] for it in items], axis=0)
            r_ab = np.mean([it["arm_boot"][arm]["r_cent"] for it in items], axis=0)
            t_rb = np.mean([it["arm_boot"]["ReBaT"]["top20"] for it in items], axis=0)
            t_ab = np.mean([it["arm_boot"][arm]["top20"] for it in items], axis=0)

            ratio_L = 100.0 * (macro_arms[arm]["L_fold"] - macro_arms["ReBaT"]["L_fold"]) / max(macro_arms[arm]["L_fold"], 1e-12)
            mean_rel_L = float(np.mean([
                100.0 * (it["arm_metrics"][arm]["L_fold"] - it["arm_metrics"]["ReBaT"]["L_fold"]) / max(it["arm_metrics"][arm]["L_fold"], 1e-12)
                for it in items
            ]))
            ratio_c = 100.0 * (macro_arms[arm]["centered_mse"] - macro_arms["ReBaT"]["centered_mse"]) / max(macro_arms[arm]["centered_mse"], 1e-12)
            mean_rel_c = float(np.mean([
                100.0 * (it["arm_metrics"][arm]["centered_mse"] - it["arm_metrics"]["ReBaT"]["centered_mse"]) / max(it["arm_metrics"][arm]["centered_mse"], 1e-12)
                for it in items
            ]))
            macro_paired[arm] = {
                "L_diff": summarize_paired_boot(L_rb - L_ab, macro_arms["ReBaT"]["L_fold"] - macro_arms[arm]["L_fold"]),
                "cmse_diff": summarize_paired_boot(c_rb - c_ab, macro_arms["ReBaT"]["centered_mse"] - macro_arms[arm]["centered_mse"]),
                "r_cent_diff": summarize_paired_boot(r_rb - r_ab, macro_arms["ReBaT"]["centroid_pearson"] - macro_arms[arm]["centroid_pearson"]),
                "top20_diff": summarize_paired_boot(t_rb - t_ab, macro_arms["ReBaT"]["top20_signed_overlap"] - macro_arms[arm]["top20_signed_overlap"]),
                "L_ratio_of_means_imp_pct": float(ratio_L),
                "L_mean_of_fold_rel_imp_pct": mean_rel_L,
                "cMSE_ratio_of_means_imp_pct": float(ratio_c),
                "cMSE_mean_of_fold_rel_imp_pct": mean_rel_c,
            }
        cohort_macros[cohort] = {
            "n_folds": len(items),
            "fold_ids": [it["fold_id"] for it in items],
            "bootstrap_alignment": cohort_union_info[cohort],
            "arms": macro_arms,
            "paired_vs_rebat": macro_paired,
        }

    hypothesis_families = _evaluate_registered_hypothesis_families(fold_reports, cohort_macros, bio_tests, strict_full_families=strict_full_families)

    summary = {
        "schema_version": "1.10",
        "phase2_completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_boot": int(n_boot),
        "paired_seed": PAIRED_SEED,
        "launch_record_sha256": manifest.get("launch_record_sha256"),
        "production_manifest_sha256": manifest.get("production_manifest_sha256"),
        "rebat_train_sha256": manifest["rebat_train_sha256"],
        "registry_sha256": manifest["registry_sha256"],
        "evaluator_sha256": manifest["evaluator_sha256"],
        "sap_sha256": manifest.get("sap_sha256"),
        "commit_manifest_sha256": commit_sha,
        "folds": fold_reports,
        "cohort_macros": cohort_macros,
        "hypothesis_families": hypothesis_families,
    }
    _check_file_dest_safe(report_path, out_abs, "locked_evaluation_report_v1_10.json", check_forbidden=rehearsal_forbidden_check, require_absent=require_fresh_report)
    _write_file_nofollow(
        report_path,
        _strict_json_bytes(summary),
        readonly=require_fresh_report,
        exclusive=require_fresh_report,
        expected_dir_checks=[(out_abs, out_inode, "--out-dir")],
    )
    print(f"\n[Phase 2] Complete frozen report saved to {report_path}", flush=True)
    return summary


def _acquire_canonical_study_lock(lock_path: pathlib.Path, manifest_sha: str, launch_record_sha: str) -> None:
    lock_abs = _check_no_symlink_ancestors(lock_path, "canonical_study_lock_path")
    _require(not (lock_abs.exists() and lock_abs.is_dir()), f"Canonical lock path is a directory: {lock_abs}")
    lock_abs.parent.mkdir(parents=True, exist_ok=True)
    parent_ino = _dir_inode(lock_abs.parent, "canonical_study_lock parent")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if os.open in getattr(os, "supports_dir_fd", set()):
            parent_fd = os.open(str(lock_abs.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            try:
                st_p = os.fstat(parent_fd)
                _require(stat.S_ISDIR(st_p.st_mode) and (int(st_p.st_dev), int(st_p.st_ino)) == parent_ino, "Canonical lock parent directory drifted before openat!")
                fd = os.open(lock_abs.name, flags, 0o444, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
        else:
            fd = os.open(str(lock_abs), flags, 0o444)
        payload = (
            f"PRODUCTION_UNLOCK_UTC={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
            f"MANIFEST_SHA256={manifest_sha}\n"
            f"LAUNCH_RECORD_SHA256={launch_record_sha}\n"
        ).encode("utf-8")
        try:
            _write_all_fd(fd, payload, f"canonical study lock {lock_abs}")
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o444)
        finally:
            os.close(fd)
    except FileExistsError:
        raise RuntimeError(f"BLOCKED: Canonical single-use production lock already exists ({lock_abs})!")


def _validate_rehearsal_paths_isolated(
    locked_dir: pathlib.Path,
    out_dir: pathlib.Path,
    fold_specs: List[Dict[str, Any]],
    lock_path: Optional[pathlib.Path] = None,
) -> None:
    ld_abs = _check_dir_target_safe(locked_dir, "--locked-dir")
    _check_not_overlapping_forbidden(ld_abs, "--locked-dir")
    _validate_output_tree_destinations(out_dir, fold_specs, check_forbidden=True, require_fresh=False, lock_path=lock_path)
    for fs in fold_specs:
        for k in ("input_path", "truth_path"):
            p = pathlib.Path(fs[k]).resolve()
            _require(ld_abs.resolve() in p.parents, f"Rehearsal path {p} escapes --locked-dir {ld_abs}!")
            _check_not_overlapping_forbidden(p, f"rehearsal {k}")


def _preflight_production_before_lock(
    locked_dir: pathlib.Path,
    out_dir: pathlib.Path,
    train_path: pathlib.Path,
    registry_path: pathlib.Path,
    pm_path: pathlib.Path,
    lr_path: pathlib.Path,
    expected_lr_sha: str,
    _instrumentation: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, Dict[str, str], Dict[str, pathlib.Path], Dict[str, Any], Dict[str, Tuple[int, int]]]:
    """Complete non-truth preflight executed BEFORE consuming the single-use canonical lock (P0-09A/B-R8)."""
    abi = _probe_host_landlock_abi()
    _require(
        sys.platform.startswith("linux") and abi >= MIN_PRODUCTION_LANDLOCK_ABI,
        f"Production requires Linux Landlock ABI >= {MIN_PRODUCTION_LANDLOCK_ABI}, found platform={sys.platform}, abi={abi}",
    )

    # P0-09B-R8a: Independently enforce pinned production protected root & fail-closed os.walk BEFORE reading ANY config file!
    pinned_locked_abs = _check_dir_target_safe(pathlib.Path(FROZEN_PRODUCTION_LOCKED_DIR), "FROZEN_PRODUCTION_LOCKED_DIR")
    req_locked_abs = _check_dir_target_safe(locked_dir, "--locked-dir")
    _require(
        req_locked_abs == pinned_locked_abs,
        f"Pre-lock preflight blocked: --locked-dir ({req_locked_abs}) != pinned production protected root ({pinned_locked_abs})!",
    )
    locked_abs, locked_file_inodes = _collect_locked_dir_file_inodes(req_locked_abs, "--locked-dir")
    locked_res = locked_abs.resolve()

    _require(bool(expected_lr_sha) and bool(HEX64_RE.fullmatch(expected_lr_sha.lower())), "Production requires 64-hex --expected-launch-record-sha256 pin!")

    # Validate BOTH configuration files (launch_record & production_manifest) AND known live code files BEFORE reading EITHER config!
    lr_abs = _check_no_symlink_ancestors(lr_path, "launch_record")
    pm_abs = _check_no_symlink_ancestors(pm_path, "production_manifest")
    eval_abs = _check_no_symlink_ancestors(pathlib.Path(__file__), "evaluator")
    tr_abs = _check_no_symlink_ancestors(train_path, "train.py")
    rg_abs = _check_no_symlink_ancestors(registry_path, "registry.py")
    for cfg_lbl, cfg_p in (
        ("launch_record", lr_abs),
        ("production_manifest", pm_abs),
        ("evaluator", eval_abs),
        ("train.py", tr_abs),
        ("registry.py", rg_abs),
    ):
        _require(locked_res not in cfg_p.resolve().parents, f"{cfg_lbl} must reside outside --locked-dir: {cfg_p}")
    lr_ino = _stat_inode(lr_abs, "launch_record")
    pm_ino = _stat_inode(pm_abs, "production_manifest")
    eval_ino = _stat_inode(eval_abs, "evaluator")
    tr_ino = _stat_inode(tr_abs, "preflight train.py")
    rg_ino = _stat_inode(rg_abs, "preflight registry.py")
    for cfg_lbl, c_ino in (
        ("launch_record", lr_ino),
        ("production_manifest", pm_ino),
        ("evaluator", eval_ino),
        ("train.py", tr_ino),
        ("registry.py", rg_ino),
    ):
        _require(c_ino not in locked_file_inodes, f"Pre-lock preflight blocked: {cfg_lbl} shares physical inode with a protected file in --locked-dir!")
    _require(lr_ino != pm_ino, "Pre-lock preflight blocked: launch_record and production_manifest share the same inode!")

    # Only AFTER BOTH config files & known live code files are verified disjoint from ALL files in --locked-dir, read configs!
    lr_raw = _read_bytes_verified_inode(lr_abs, lr_ino, locked_file_inodes, "launch_record", _instrumentation=_instrumentation)
    lr_sha = sha256_bytes(lr_raw)
    _require(lr_sha == expected_lr_sha.lower(), f"Launch record SHA-256 mismatch: {lr_sha} != {expected_lr_sha.lower()}")
    lr = json.loads(lr_raw.decode("utf-8"))

    pm_raw = _read_bytes_verified_inode(pm_abs, pm_ino, locked_file_inodes, "production_manifest", _instrumentation=_instrumentation)
    pm_sha = sha256_bytes(pm_raw)
    _require(pm_sha == FROZEN_PRODUCTION_MANIFEST_SHA256, f"Production manifest SHA-256 mismatch vs code pin: {pm_sha} != {FROZEN_PRODUCTION_MANIFEST_SHA256}")
    _require(pm_sha == lr["production_manifest_sha256"], f"Production manifest SHA-256 mismatch vs launch record: {pm_sha} != {lr['production_manifest_sha256']}")
    pm = json.loads(pm_raw.decode("utf-8"))

    _require(int(pm["production_n_boot"]) == int(lr["production_n_boot"]) == PRODUCTION_N_BOOT, "Production n_boot mismatch!")
    _require(int(pm["paired_seed"]) == int(lr["paired_seed"]) == PAIRED_SEED, "Production paired_seed mismatch!")
    _require(pm["canonical_study_lock_path"] == lr["canonical_study_lock_path"], "Canonical study lock path mismatch!")
    _require(int(pm["total_folds"]) == 48 and int(pm["total_arms"]) == 780, "Production manifest fold/arm count mismatch!")

    fold_specs = pm["exact_48_fold_schedule"]
    _require(len(fold_specs) == 48 and sum(len(s["arms"]) for s in fold_specs) == 780, "Schedule length mismatch!")

    lock_path = pathlib.Path(pm["canonical_study_lock_path"])
    out_abs = _validate_output_tree_destinations(out_dir, fold_specs, check_forbidden=False, require_fresh=True, lock_path=lock_path)
    _require(out_abs != locked_abs and locked_abs not in out_abs.parents and out_abs not in locked_abs.parents, f"Collision between --out-dir ({out_abs}) and --locked-dir ({locked_abs})!")
    preflight_dir_inodes: Dict[str, Any] = {
        "out_dir": _dir_inode(out_abs, "--out-dir") if out_abs.exists() else None,
        "predictions": _dir_inode(out_abs / "predictions", "predictions dir") if (out_abs / "predictions").exists() else None,
        "fold_dirs": {
            fs["fold_id"]: _dir_inode(out_abs / "predictions" / fs["fold_id"], f"predictions/{fs['fold_id']}")
            for fs in fold_specs
            if (out_abs / "predictions" / fs["fold_id"]).exists()
        },
    }

    # Complete schedule-wide physical stat validation (ALL 48 truths + ALL 48 inputs strictly inside --locked-dir + SAP) BEFORE hashing evaluator, components, or the FIRST input!
    preflight_truth_inodes: Dict[str, Tuple[int, int]] = {}
    truth_inodes: Set[Tuple[int, int]] = set()
    for fs in fold_specs:
        fid = _validate_safe_identifier(fs["fold_id"], "fold_id")
        tp = _check_no_symlink_ancestors(pathlib.Path(fs["truth_path"]), f"preflight truth {fid}")
        _require(locked_res in tp.resolve().parents, f"Scheduled truth path escapes --locked-dir on {fid}: {tp}")
        ti = _stat_inode(tp, f"preflight truth {fid}")
        _require(ti in locked_file_inodes, f"Scheduled truth inode not present in pre-scanned --locked-dir on {fid}!")
        _require(ti not in truth_inodes, f"Pre-lock preflight blocked: duplicate physical truth inode on {fid}!")
        truth_inodes.add(ti)
        preflight_truth_inodes[fid] = ti

    non_locked_forbidden = locked_file_inodes | truth_inodes
    sap_path = pathlib.Path(pm["sap_path"])
    sap_abs = _check_no_symlink_ancestors(sap_path, "preflight SAP")
    _require(locked_res not in sap_abs.resolve().parents, f"SAP must reside outside --locked-dir: {sap_abs}")
    sap_ino = _stat_inode(sap_abs, "preflight SAP")
    _require(sap_ino not in non_locked_forbidden, "Pre-lock preflight blocked: SAP shares inode with a protected archive!")
    comp_inodes: Dict[str, Tuple[pathlib.Path, Tuple[int, int]]] = {
        "train.py": (tr_abs, tr_ino),
        "registry.py": (rg_abs, rg_ino),
        "SAP": (sap_abs, sap_ino),
    }

    input_inodes: Dict[str, Tuple[int, int]] = {}
    for fs in fold_specs:
        fid = fs["fold_id"]
        ip = _check_no_symlink_ancestors(pathlib.Path(fs["input_path"]), f"preflight input {fid}")
        _require(locked_res in ip.resolve().parents, f"Scheduled input path escapes --locked-dir on {fid}: {ip}")
        in_ino = _stat_inode(ip, f"preflight input {fid}")
        _require(in_ino not in truth_inodes, f"Pre-lock preflight blocked: input {fid} shares inode with a truth archive!")
        input_inodes[fid] = in_ino

    # Only AFTER ALL 48 truths, ALL 48 inputs, and ALL components are physically verified disjoint, hash evaluator, components, & inputs!
    cur_eval_sha = sha256_bytes(_read_bytes_verified_inode(pathlib.Path(__file__), eval_ino, non_locked_forbidden, "evaluator", _instrumentation=_instrumentation))
    _require(cur_eval_sha == lr["evaluator_sha256"], f"Evaluator SHA-256 mismatch vs launch record: {cur_eval_sha} != {lr['evaluator_sha256']}")

    live_rebat = sha256_bytes(_read_bytes_verified_inode(*comp_inodes["train.py"], non_locked_forbidden, "preflight train.py", _instrumentation=_instrumentation))
    live_reg = sha256_bytes(_read_bytes_verified_inode(*comp_inodes["registry.py"], non_locked_forbidden, "preflight registry.py", _instrumentation=_instrumentation))
    live_sap = sha256_bytes(_read_bytes_verified_inode(*comp_inodes["SAP"], non_locked_forbidden, "preflight SAP", _instrumentation=_instrumentation))
    _require(live_rebat == FROZEN_REBAT_SHA256 == pm["rebat_train_sha256"] == lr["rebat_train_sha256"], "ReBaT train.py SHA-256 mismatch across pins!")
    _require(live_reg == pm["registry_sha256"] == lr["registry_sha256"], "Registry SHA-256 mismatch across pins!")
    _require(live_sap == pm["sap_sha256"] == lr["sap_sha256"], "SAP SHA-256 mismatch across pins!")

    for fs in fold_specs:
        fid = fs["fold_id"]
        ip = pathlib.Path(fs["input_path"])
        raw_in = _read_bytes_verified_inode(ip, input_inodes[fid], truth_inodes, f"preflight input {fid}", _instrumentation=_instrumentation)
        _require(sha256_bytes(raw_in) == fs["expected_input_sha256"], f"Pre-lock preflight: input SHA-256 mismatch on {fid}")
        _validate_input_bytes_schema(raw_in, ip.name, fs.get("n_sources"), fs.get("n_perts"), fs.get("n_genes"))

    exp_code_hashes = {
        "launch_record_sha256": lr_sha,
        "production_manifest_sha256": pm_sha,
        "rebat_train_sha256": live_rebat,
        "registry_sha256": live_reg,
        "sap_sha256": live_sap,
        "evaluator_sha256": cur_eval_sha,
    }
    component_paths = {
        "launch_record_sha256": lr_path,
        "production_manifest_sha256": pm_path,
        "rebat_train_sha256": train_path,
        "registry_sha256": registry_path,
        "sap_sha256": sap_path,
    }
    return pm, lr, pm_sha, lr_sha, exp_code_hashes, component_paths, preflight_dir_inodes, preflight_truth_inodes


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly Isolated Two-Phase Locked Evaluator v1.10")
    ap.add_argument("--mode", choices=["synthetic_rehearsal", "production"], required=True)
    ap.add_argument("--authorize-unlock-token", default="")
    ap.add_argument("--locked-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-path", default="/data1/maziang/bioinfo_autoresearch/autoresearch_repo/train.py")
    ap.add_argument("--registry-path", default="/data1/maziang/bioinfo_autoresearch/trusted_runner/locked_models_registry.py")
    ap.add_argument("--production-manifest", default="/data1/maziang/bioinfo_autoresearch/trusted_runner/production_lock_manifest_v1_10.json")
    ap.add_argument("--launch-record", default="/data1/maziang/bioinfo_autoresearch/trusted_runner/production_launch_record_v1_10.json")
    ap.add_argument("--expected-launch-record-sha256", default="")
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--n-boot", type=int, default=PRODUCTION_N_BOOT)
    ap.add_argument("--fold-specs-json", default="")
    ap.add_argument("--strict-full-families", action="store_true")
    ap.add_argument("--rehearsal-canonical-lock-path", default="")
    args = ap.parse_args()

    locked_dir = pathlib.Path(args.locked_dir)
    out_dir = pathlib.Path(args.out_dir)
    train_path = pathlib.Path(args.train_path)
    registry_path = pathlib.Path(args.registry_path)

    if args.mode == "production":
        if args.authorize_unlock_token != PRODUCTION_UNLOCK_TOKEN:
            raise SystemExit(f"BLOCKED: Production unlock refused without verified {PRODUCTION_UNLOCK_TOKEN} authorization token!")
        if args.n_boot != PRODUCTION_N_BOOT:
            raise SystemExit(f"BLOCKED: Production --n-boot must be fixed at {PRODUCTION_N_BOOT}, got {args.n_boot}!")
        if args.rehearsal_canonical_lock_path:
            raise SystemExit("BLOCKED: --rehearsal-canonical-lock-path is forbidden in production mode!")

        pm_path = pathlib.Path(args.production_manifest)
        lr_path = pathlib.Path(args.launch_record)
        pm, _, pm_sha, lr_sha, exp_code_hashes, component_paths, preflight_dir_inodes, preflight_truth_inodes = _preflight_production_before_lock(
            locked_dir=locked_dir,
            out_dir=out_dir,
            train_path=train_path,
            registry_path=registry_path,
            pm_path=pm_path,
            lr_path=lr_path,
            expected_lr_sha=args.expected_launch_record_sha256,
        )

        _acquire_canonical_study_lock(pathlib.Path(pm["canonical_study_lock_path"]), pm_sha, lr_sha)
        out_abs = _check_dir_target_safe(out_dir, "--out-dir")
        out_abs.mkdir(parents=True, exist_ok=True)
        out_ino_now = _dir_inode(out_abs, "--out-dir")
        if preflight_dir_inodes.get("out_dir") is not None:
            _require(out_ino_now == preflight_dir_inodes["out_dir"], "Existing --out-dir inode drifted after lock!")
        preflight_dir_inodes["out_dir"] = out_ino_now

        fold_specs = pm["exact_48_fold_schedule"]
        sap_path = pathlib.Path(pm["sap_path"])
        commit_manifest, retained_commit_sha, dir_inodes, phase1_truth_inodes = phase1_generate_and_commit(
            fold_specs=fold_specs,
            out_dir=out_abs,
            python_bin=args.python_bin,
            registry_path=registry_path,
            train_path=train_path,
            expected_rebat_sha=FROZEN_REBAT_SHA256,
            expected_registry_sha=pm["registry_sha256"],
            sap_path=sap_path,
            expected_sap_sha=pm["sap_sha256"],
            production_manifest_sha=pm_sha,
            launch_record_sha=lr_sha,
            min_landlock_abi=MIN_PRODUCTION_LANDLOCK_ABI,
            rehearsal_forbidden_check=False,
            require_fresh=True,
            expected_existing_dir_inodes=preflight_dir_inodes,
            expected_truth_inodes=preflight_truth_inodes,
        )
        phase2_score_committed(
            commit_manifest,
            out_abs,
            n_boot=PRODUCTION_N_BOOT,
            expected_schedule=fold_specs,
            expected_code_hashes=exp_code_hashes,
            component_paths=component_paths,
            expected_commit_manifest_sha256=retained_commit_sha,
            expected_dir_inodes=dir_inodes,
            expected_truth_inodes=phase1_truth_inodes,
            min_landlock_abi=MIN_PRODUCTION_LANDLOCK_ABI,
            strict_full_families=True,
            rehearsal_forbidden_check=False,
            require_fresh_report=True,
        )
    else:
        _require(bool(args.fold_specs_json), "synthetic_rehearsal requires --fold-specs-json")
        _, reh_locked_inodes = _collect_locked_dir_file_inodes(locked_dir, "--locked-dir")
        fsp = pathlib.Path(args.fold_specs_json)
        fsp_ino = _stat_inode(fsp, "--fold-specs-json")
        _require(fsp_ino not in reh_locked_inodes, "--fold-specs-json shares inode with a file inside --locked-dir!")
        fold_specs = json.loads(_read_bytes_verified_inode(fsp, fsp_ino, reh_locked_inodes, "--fold-specs-json").decode("utf-8"))
        rlp = pathlib.Path(args.rehearsal_canonical_lock_path) if args.rehearsal_canonical_lock_path else None
        _validate_rehearsal_paths_isolated(locked_dir, out_dir, fold_specs, lock_path=rlp)
        reh_truth_inodes: Optional[Dict[str, Tuple[int, int]]] = None
        if rlp is not None:
            _check_not_overlapping_forbidden(rlp, "--rehearsal-canonical-lock-path")
            reh_truth_inodes = {}
            truth_inodes_set: Set[Tuple[int, int]] = set()
            for fs in fold_specs:
                ti = _stat_inode(pathlib.Path(fs["truth_path"]), f"reh truth {fs['fold_id']}")
                _require(ti not in truth_inodes_set, f"Duplicate truth inode: {fs['fold_id']}")
                truth_inodes_set.add(ti)
                reh_truth_inodes[fs["fold_id"]] = ti
            in_inodes = {}
            for fs in fold_specs:
                ii = _stat_inode(pathlib.Path(fs["input_path"]), f"reh input {fs['fold_id']}")
                _require(ii not in truth_inodes_set, f"Rehearsal input shares inode with truth: {fs['fold_id']}")
                in_inodes[fs["fold_id"]] = ii
            for fs in fold_specs:
                ip = pathlib.Path(fs["input_path"])
                raw_in = _read_bytes_verified_inode(ip, in_inodes[fs["fold_id"]], truth_inodes_set, f"reh input {fs['fold_id']}")
                if fs.get("expected_input_sha256"):
                    _require(sha256_bytes(raw_in) == fs["expected_input_sha256"], f"Rehearsal pre-lock preflight: input hash mismatch on {fs['fold_id']}")
                _validate_input_bytes_schema(raw_in, ip.name, fs.get("n_sources"), fs.get("n_perts"), fs.get("n_genes"))
            _acquire_canonical_study_lock(rlp, "REHEARSAL_MANIFEST", "REHEARSAL_LAUNCH")
        out_abs = _check_dir_target_safe(out_dir, "--out-dir")
        existing_out_inode = _dir_inode(out_abs, "--out-dir") if out_abs.exists() else None
        out_abs.mkdir(parents=True, exist_ok=True)
        out_ino_now = _dir_inode(out_abs, "--out-dir")
        if existing_out_inode is not None:
            _require(out_ino_now == existing_out_inode, "Existing --out-dir inode drifted on mkdir!")
        min_abi = MIN_PRODUCTION_LANDLOCK_ABI if sys.platform.startswith("linux") else 0
        commit_manifest, retained_commit_sha, dir_inodes, phase1_truth_inodes = phase1_generate_and_commit(
            fold_specs=fold_specs,
            out_dir=out_abs,
            python_bin=args.python_bin,
            registry_path=registry_path,
            train_path=train_path,
            expected_rebat_sha=FROZEN_REBAT_SHA256,
            min_landlock_abi=min_abi,
            rehearsal_forbidden_check=True,
            require_fresh=False,
            expected_existing_out_inode=out_ino_now,
            expected_truth_inodes=reh_truth_inodes,
        )
        phase2_score_committed(
            commit_manifest,
            out_abs,
            n_boot=args.n_boot,
            expected_schedule=fold_specs,
            expected_commit_manifest_sha256=retained_commit_sha,
            expected_dir_inodes=dir_inodes,
            expected_truth_inodes=phase1_truth_inodes,
            min_landlock_abi=min_abi,
            strict_full_families=args.strict_full_families,
            rehearsal_forbidden_check=True,
            require_fresh_report=False,
        )


if __name__ == "__main__":
    main()
