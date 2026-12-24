#!/usr/bin/env python3
"""Post-unlock exploratory perturbation/gene case studies & cross-cohort scale diagnostics.

Explicitly labeled EXPLORATORY per SAP_v1.10.md. Reads committed predictions from
/data1/maziang/bioinfo_autoresearch/locked_results_v1_10/predictions/ and sealed
inputs/truths strictly AFTER single-shot production evaluation completion.
Reports BOTH top ReBaT wins AND top ReBaT failures vs B6 side-by-side.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import numpy as np

BASE_DIR = pathlib.Path("/data1/maziang/bioinfo_autoresearch")
LOCKED_DIR = BASE_DIR / "locked"
RES_DIR = BASE_DIR / "locked_results_v1_10"
OUT_JSON = BASE_DIR / "secondary_results" / "exploratory_case_studies_v1_10.json"


def _analyze_fold(fid: str, manifest_fold: Dict[str, Any], report_fold: Dict[str, Any]) -> Dict[str, Any]:
    with np.load(manifest_fold["input_path"], allow_pickle=False) as zin:
        perts = [str(x) for x in zin["pert_names"]]
        genes = [str(x) for x in zin["gene_symbols"]]
        sb = np.asarray(zin["source_basal"], dtype=np.float64)
        tb = np.asarray(zin["target_basal"], dtype=np.float64)
        sy = np.asarray(zin["source_Y"], dtype=np.float64)
        svm = np.asarray(zin["source_valid_mask"], dtype=bool)
    with np.load(manifest_fold["truth_path"], allow_pickle=False) as ztr:
        Y = np.asarray(ztr["target_Y"], dtype=np.float64)
        extra_meta = {}
        for k in ("drug_pathway_l1", "drug_pathway_l2", "moa", "target", "pert_groups"):
            if k in ztr.files:
                extra_meta[k] = [str(x) for x in ztr[k]]

    p_rb = np.load(RES_DIR / "predictions" / fid / "ReBaT.npy", allow_pickle=False).astype(np.float64)
    p_b6 = np.load(RES_DIR / "predictions" / fid / "B6_bipert_inspired_lowrank.npy", allow_pickle=False).astype(np.float64)
    p_b12 = np.load(RES_DIR / "predictions" / fid / "B12_zo1_basal_ratio.npy", allow_pickle=False).astype(np.float64)
    p_g3 = np.load(RES_DIR / "predictions" / fid / "G4_3_FloorControlledSub.npy", allow_pickle=False).astype(np.float64)

    Yc = Y - Y.mean(axis=0, keepdims=True)
    rb_c = p_rb - p_rb.mean(axis=0, keepdims=True)
    b6_c = p_b6 - p_b6.mean(axis=0, keepdims=True)
    b12_c = p_b12 - p_b12.mean(axis=0, keepdims=True)
    g3_c = p_g3 - p_g3.mean(axis=0, keepdims=True)

    e_rb = (rb_c - Yc) ** 2
    e_b6 = (b6_c - Yc) ** 2
    e_g3 = (g3_c - Yc) ** 2

    # Per-perturbation metrics
    cmse_rb_p = e_rb.mean(axis=1)
    cmse_b6_p = e_b6.mean(axis=1)
    cmse_g3_p = e_g3.mean(axis=1)
    delta_p = cmse_rb_p - cmse_b6_p  # negative = ReBaT win, positive = ReBaT failure

    def _row_r(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        ac = A - A.mean(axis=1, keepdims=True)
        bc = B - B.mean(axis=1, keepdims=True)
        dn = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
        out = np.zeros(len(A), dtype=np.float64)
        m = dn > 1e-12
        out[m] = (ac[m] * bc[m]).sum(axis=1) / dn[m]
        return out

    r_rb_p = _row_r(rb_c, Yc)
    r_b6_p = _row_r(b6_c, Yc)
    r_b12_p = _row_r(b12_c, Yc)
    true_rms_p = np.sqrt(np.mean(Yc ** 2, axis=1))
    rb_rms_p = np.sqrt(np.mean(rb_c ** 2, axis=1))
    b6_rms_p = np.sqrt(np.mean(b6_c ** 2, axis=1))

    def _pert_rec(i: int) -> Dict[str, Any]:
        # Top 3 genes driving the difference e_rb[i] - e_b6[i]
        gd = e_rb[i] - e_b6[i]
        top_win_g = np.argsort(gd)[:3]
        top_loss_g = np.argsort(-gd)[:3]
        rec = {
            "pert": perts[i],
            "rebat_cmse": float(cmse_rb_p[i]),
            "b6_cmse": float(cmse_b6_p[i]),
            "g4_3_cmse": float(cmse_g3_p[i]),
            "delta_cmse_vs_b6": float(delta_p[i]),
            "rel_imp_pct_vs_b6": float(100.0 * (cmse_b6_p[i] - cmse_rb_p[i]) / max(cmse_b6_p[i], 1e-12)),
            "rebat_r": float(r_rb_p[i]),
            "b6_r": float(r_b6_p[i]),
            "b12_r": float(r_b12_p[i]),
            "true_rms": float(true_rms_p[i]),
            "rebat_rms": float(rb_rms_p[i]),
            "b6_rms": float(b6_rms_p[i]),
            "top_gain_genes": [
                {"gene": genes[g], "tb": float(tb[g]), "sb_mean": float(sb[:, g].mean()), "true": float(Yc[i, g]), "rebat": float(rb_c[i, g]), "b6": float(b6_c[i, g])}
                for g in top_win_g
            ],
            "top_loss_genes": [
                {"gene": genes[g], "tb": float(tb[g]), "sb_mean": float(sb[:, g].mean()), "true": float(Yc[i, g]), "rebat": float(rb_c[i, g]), "b6": float(b6_c[i, g])}
                for g in top_loss_g
            ],
        }
        for mk, mv in extra_meta.items():
            rec[mk] = mv[i]
        return rec

    win_idx = np.where(delta_p < 0.0)[0]
    fail_idx = np.where(delta_p > 0.0)[0]
    ord_win = win_idx[np.argsort(delta_p[win_idx])][:10]
    ord_fail = fail_idx[np.argsort(-delta_p[fail_idx])][:10]
    ord_r_win = np.argsort(-(r_rb_p - r_b6_p))[:10]

    # Per-gene basal-silenced (bt < 0.05 & bs > 0.25) AND basal-depleted (ratio < 0.5) analyses
    sb_mean = sb.mean(axis=0)
    ratio = (tb + 0.02) / (sb_mean + 0.02)
    cmse_rb_g = e_rb.mean(axis=0)
    cmse_b6_g = e_b6.mean(axis=0)
    cmse_g3_g = e_g3.mean(axis=0)
    delta_g = cmse_rb_g - cmse_b6_g
    dep_idx = np.where(ratio < 0.5)[0]
    dep_sorted = dep_idx[np.argsort(delta_g[dep_idx])][:15]
    sil_idx = np.where((tb < 0.05) & (sb_mean > 0.25))[0]
    sil_sorted = sil_idx[np.argsort(delta_g[sil_idx])][:15]

    def _gene_rec(g: int) -> Dict[str, Any]:
        return {
            "gene": genes[g],
            "target_basal": float(tb[g]),
            "source_basal_mean": float(sb_mean[g]),
            "basal_ratio": float(ratio[g]),
            "is_silenced_bt_lt_0_05_bs_gt_0_25": bool((tb[g] < 0.05) and (sb_mean[g] > 0.25)),
            "rebat_cmse": float(cmse_rb_g[g]),
            "b6_cmse": float(cmse_b6_g[g]),
            "g4_3_cmse": float(cmse_g3_g[g]),
            "rel_imp_pct_vs_b6": float(100.0 * (cmse_b6_g[g] - cmse_rb_g[g]) / max(cmse_b6_g[g], 1e-12)),
            "rel_imp_pct_vs_g4_3": float(100.0 * (cmse_g3_g[g] - cmse_rb_g[g]) / max(cmse_g3_g[g], 1e-12)),
        }

    top_depleted_genes = [_gene_rec(int(g)) for g in dep_sorted]
    top_silenced_genes = [_gene_rec(int(g)) for g in sil_sorted]

    # Source vs target RMS ratio (quantifying unobservable global amplitude attenuation!)
    src_rms_list = []
    for s in range(sy.shape[0]):
        ys = sy[s, svm[s]]
        ys_c = ys - ys.mean(axis=0, keepdims=True)
        src_rms_list.append(float(np.sqrt(np.mean(ys_c ** 2))))
    target_rms = float(np.sqrt(np.mean(Yc ** 2)))
    mean_src_rms = float(np.mean(src_rms_list))

    return {
        "fold_id": fid,
        "n_perts": len(perts),
        "n_genes": len(genes),
        "frac_perts_rebat_beats_b6_cmse": float(np.mean(delta_p < 0.0)),
        "frac_perts_rebat_beats_b6_r": float(np.mean(r_rb_p > r_b6_p)),
        "frac_perts_rebat_beats_b12_r": float(np.mean(r_rb_p > r_b12_p)),
        "target_rms": target_rms,
        "mean_source_rms": mean_src_rms,
        "target_to_source_rms_ratio": float(target_rms / max(mean_src_rms, 1e-12)),
        "rebat_cal_slope": float(report_fold["arms"]["ReBaT"]["calibration_slope"]),
        "b12_cal_slope": float(report_fold["arms"]["B12_zo1_basal_ratio"]["calibration_slope"]),
        "n_perts_rebat_beats_b6_cmse": int(len(win_idx)),
        "n_perts_rebat_worse_b6_cmse": int(len(fail_idx)),
        "top10_rebat_wins_cmse_vs_b6": [_pert_rec(int(i)) for i in ord_win],
        "top10_rebat_failures_cmse_vs_b6": [_pert_rec(int(i)) for i in ord_fail],
        "top10_rebat_wins_r_vs_b6": [_pert_rec(int(i)) for i in ord_r_win],
        "top15_basal_depleted_genes": top_depleted_genes,
        "top15_basal_silenced_genes": top_silenced_genes,
    }


def main() -> None:
    cm = json.loads((RES_DIR / "prediction_commit_manifest.json").read_text(encoding="utf-8"))
    rep = json.loads((RES_DIR / "locked_evaluation_report_v1_10.json").read_text(encoding="utf-8"))

    # Full scale-attenuation diagnostic across all 14 representative single-target contexts
    scale_fids = [
        "jurkat_all4_trans",
        "sciplex3_A549", "sciplex3_MCF7", "sciplex3_K562",
        "op3_B_cells", "op3_Myeloid_cells", "op3_NK_cells", "op3_T_cells",
        "frangieh21_none", "frangieh21_IFNg", "frangieh21_coculture",
        "D1_k562_sealed20_trans", "D2_rpe1_sealed20_trans", "D3_hepg2_sealed20_trans",
    ]
    scale_rows = []
    for fid in scale_fids:
        mf = cm["folds"][fid]
        rf = rep["folds"][fid]
        with np.load(mf["input_path"], allow_pickle=False) as zin:
            sy = np.asarray(zin["source_Y"], dtype=np.float64)
            svm = np.asarray(zin["source_valid_mask"], dtype=bool)
        src_rms = []
        for s in range(sy.shape[0]):
            ys = sy[s, svm[s]]
            ys_c = ys - ys.mean(axis=0, keepdims=True)
            src_rms.append(float(np.sqrt(np.mean(ys_c ** 2))))
        mean_src = float(np.mean(src_rms))
        t_rms = float(rf["arms"]["ReBaT"]["true_rms"])
        rb = rf["arms"]["ReBaT"]
        b6 = rf["arms"]["B6_bipert_inspired_lowrank"]
        b12 = rf["arms"]["B12_zo1_basal_ratio"]
        scale_rows.append({
            "fold_id": fid,
            "cohort": rf["cohort"],
            "target_rms": t_rms,
            "mean_source_rms": mean_src,
            "target_to_source_rms_ratio": float(t_rms / max(mean_src, 1e-12)),
            "rebat_cal_slope": float(rb["calibration_slope"]),
            "b6_cal_slope": float(b6["calibration_slope"]),
            "b12_cal_slope": float(b12["calibration_slope"]),
            "rebat_norm_ratio": float(rb["norm_ratio"]),
            "b12_norm_ratio": float(b12["norm_ratio"]),
            "rebat_r": float(rb["centroid_pearson"]),
            "b6_r": float(b6["centroid_pearson"]),
            "b12_r": float(b12["centroid_pearson"]),
            "rebat_vs_b12_L_imp_pct": float(100.0 * (b12["L_fold"] - rb["L_fold"]) / b12["L_fold"]),
            "rebat_vs_b6_L_imp_pct": float(100.0 * (b6["L_fold"] - rb["L_fold"]) / b6["L_fold"]),
        })

    # Compute Spearman & Pearson correlation across the 14 contexts between target_to_source_rms_ratio and rebat_cal_slope / L advantage vs B12
    ratios = np.asarray([r["target_to_source_rms_ratio"] for r in scale_rows])
    cals = np.asarray([r["rebat_cal_slope"] for r in scale_rows])
    adv12 = np.asarray([r["rebat_vs_b12_L_imp_pct"] for r in scale_rows])
    from scipy.stats import pearsonr, spearmanr
    corr_summary = {
        "n_contexts": len(scale_rows),
        "rms_ratio_vs_rebat_cal_slope_pearson_r": float(pearsonr(ratios, cals).statistic),
        "rms_ratio_vs_rebat_cal_slope_pearson_p": float(pearsonr(ratios, cals).pvalue),
        "rms_ratio_vs_rebat_cal_slope_spearman_rho": float(spearmanr(ratios, cals).statistic),
        "rms_ratio_vs_rebat_cal_slope_spearman_p": float(spearmanr(ratios, cals).pvalue),
        "rms_ratio_vs_rebat_L_gain_over_b12_pearson_r": float(pearsonr(ratios, adv12).statistic),
        "rms_ratio_vs_rebat_L_gain_over_b12_pearson_p": float(pearsonr(ratios, adv12).pvalue),
        "rms_ratio_vs_rebat_L_gain_over_b12_spearman_rho": float(spearmanr(ratios, adv12).statistic),
        "rms_ratio_vs_rebat_L_gain_over_b12_spearman_p": float(spearmanr(ratios, adv12).pvalue),
    }

    # Detailed case studies on 5 representative locked folds
    case_fids = ["jurkat_all4_trans", "sciplex3_A549", "sciplex3_MCF7", "op3_T_cells", "op3_B_cells"]
    cases = {fid: _analyze_fold(fid, cm["folds"][fid], rep["folds"][fid]) for fid in case_fids}

    out = {
        "schema_version": "exploratory_case_studies_v1.10",
        "exploratory_disclaimer": "Post-unlock exploratory analyses strictly outside the 55-hypothesis confirmatory suite.",
        "scale_attenuation_cross_context": {
            "correlations": corr_summary,
            "contexts": scale_rows,
        },
        "case_studies": cases,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[CaseStudies] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
