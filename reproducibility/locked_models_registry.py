#!/usr/bin/env python3
"""Immutable Model, Baseline, Ablation, and Factorial-G4 Registry for Locked Evaluation (v1.1).

Executed ONLY inside single-fold isolated subprocess workers receiving one temporary input .npz.
Contains:
  - Frozen ReBaT v1.1 (loaded & SHA-256 verified directly from autoresearch_repo/train.py)
  - 14 matched-input baselines B0..B13 (including renamed B6_bipert_inspired_lowrank,
    B12_zo1_basal_ratio, and B13_calibrated_lowrank per Astra DC-3 P0-08)
  - Complete matched ablation variants & 6-arm factorial Gate G4 controls (P1-07, P1-09).
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
from typing import Any, Dict, Tuple

import numpy as np

PAIRED_SEED = 20261224


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rebat_module(train_path: pathlib.Path, expected_sha256: str | None = None):
    actual = sha256_file(train_path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise RuntimeError(f"ReBaT train.py SHA-256 mismatch: {actual} != {expected_sha256}")
    spec = importlib.util.spec_from_file_location("frozen_rebat_v1_1", train_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, actual


def _masked_decompose(fold: Dict[str, Any]):
    valid_raw = np.asarray(fold["source_valid_mask"])
    vb = valid_raw.astype(bool) if valid_raw.dtype == bool else (valid_raw > 0.5)
    valid = vb.astype(np.float64)
    vb3 = vb[:, :, None]
    vm3 = valid[:, :, None]
    Y = np.where(vb3, np.asarray(fold["source_Y"], dtype=np.float64), 0.0)
    m = (Y * vm3).sum(axis=1, keepdims=True) / np.maximum(vm3.sum(axis=1, keepdims=True), 1.0)
    R = np.where(vb3, Y - m, 0.0)
    return Y, m, R, valid, vb


def _b0_zero(fold):
    return np.zeros(fold["source_Y"].shape[1:], dtype=np.float32)


def _b1_source_wide_mean(fold):
    _, m, _, _, _ = _masked_decompose(fold)
    return np.broadcast_to(m.mean(axis=0), fold["source_Y"].shape[1:]).astype(np.float32).copy()


def _b2_source_pert_mean(fold):
    Y, _, _, valid, _ = _masked_decompose(fold)
    vm3 = valid[:, :, None]
    return ((Y * vm3).sum(axis=0) / np.maximum(vm3.sum(axis=0), 1.0)).astype(np.float32)


def _b3_nearest_basal(fold):
    Y, _, _, valid, _ = _masked_decompose(fold)
    sb = np.asarray(fold["source_basal"], dtype=np.float64)
    tb = np.asarray(fold["target_basal"], dtype=np.float64)
    order = np.argsort(np.sum((sb - tb[None, :]) ** 2, axis=1))
    out = np.zeros(Y.shape[1:], dtype=np.float64)
    filled = np.zeros(Y.shape[1], dtype=bool)
    for s in order:
        use = (valid[s] > 0.5) & (~filled)
        out[use] = Y[s, use]
        filled |= use
    return out.astype(np.float32)


def _b4_precision_weighted_vcell(fold):
    _, m, R, valid, vb = _masked_decompose(fold)
    V = np.where(vb[:, :, None], np.maximum(np.asarray(fold["source_V_cell"], dtype=np.float64), 1e-6), 1.0)
    vm3 = valid[:, :, None]
    w = vm3 / V
    R_hat = (w * R).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-12)
    return (m.mean(axis=0) + R_hat).astype(np.float32)


def _b5_source_ridge(fold):
    _, m, R, valid, _ = _masked_decompose(fold)
    S, _, G = R.shape
    num = np.zeros(G, dtype=np.float64)
    den = np.zeros(G, dtype=np.float64)
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        R_o = (R[:, ok, :] * om[:, ok, None]).sum(axis=0) / cnt_o[ok, None]
        num += np.sum(R_o * R[i, ok], axis=0)
        den += np.sum(R_o * R_o, axis=0)
    global_a = float(np.clip(num.sum() / max(den.sum(), 1e-12), 0.0, 2.0))
    lam = float(np.median(den)) * 2.0 + 1e-8
    a_g = np.clip((num + lam * global_a) / (den + lam), 0.0, 2.0)
    R_bar = (R * valid[:, :, None]).sum(axis=0) / np.maximum(valid.sum(axis=0)[:, None], 1.0)
    return (m.mean(axis=0) + a_g[None, :] * R_bar).astype(np.float32)


def _b6_bipert_inspired_lowrank(fold):
    _, m, R, valid, _ = _masked_decompose(fold)
    S = R.shape[0]
    R_bar = (R * valid[:, :, None]).sum(axis=0) / np.maximum(valid.sum(axis=0)[:, None], 1.0)
    _, s, Vt = np.linalg.svd(R_bar, full_matrices=False)
    r = min(50, len(s))
    Vt_r = Vt[:r, :]
    num = np.zeros(r, dtype=np.float64)
    den = np.zeros(r, dtype=np.float64)
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        R_o = (R[:, ok, :] * om[:, ok, None]).sum(axis=0) / cnt_o[ok, None]
        Z_o = R_o @ Vt_r.T
        Z_i = R[i, ok] @ Vt_r.T
        num += np.sum(Z_o * Z_i, axis=0)
        den += np.sum(Z_o * Z_o, axis=0)
    alpha = np.clip(num / np.maximum(den, 1e-12), 0.0, 1.5)
    R_hat = ((R_bar @ Vt_r.T) * alpha[None, :]) @ Vt_r
    return (m.mean(axis=0) + R_hat).astype(np.float32)


def _b7_basal_gated_linear(fold):
    _, m, R, valid, _ = _masked_decompose(fold)
    sb = np.maximum(np.asarray(fold["source_basal"], dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(fold["target_basal"], dtype=np.float64), 0.0)
    S = R.shape[0]
    g00 = g01 = g11 = r0 = r1 = 0.0
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = om[:, ok, None]
        R_o = (R[:, ok, :] * om3).sum(axis=0) / cnt_o[ok, None]
        b_o = (sb[:, None, :] * om3).sum(axis=0) / cnt_o[ok, None]
        rel_b = np.clip((sb[i][None, :] - b_o) / (b_o + 0.5), -2.0, 2.0)
        f0 = R_o
        f1 = R_o * rel_b
        g00 += float(np.sum(f0 * f0))
        g01 += float(np.sum(f0 * f1))
        g11 += float(np.sum(f1 * f1))
        r0 += float(np.sum(f0 * R[i, ok]))
        r1 += float(np.sum(f1 * R[i, ok]))
    reg = 1e-4 * max(g00, 1e-8)
    coef = np.linalg.solve(np.array([[g00 + reg, g01], [g01, g11 + reg]]), np.array([r0, r1]))
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)[:, None]
    R_bar = (R * vm3).sum(axis=0) / cnt_p
    b_bar = (sb[:, None, :] * vm3).sum(axis=0) / cnt_p
    rel_t = np.clip((tb[None, :] - b_bar) / (b_bar + 0.5), -2.0, 2.0)
    gate = np.clip(coef[0] + coef[1] * rel_t, 0.0, 2.0)
    return (m.mean(axis=0) + gate * R_bar).astype(np.float32)


def _b8_matched_mlp(fold):
    import torch
    import torch.nn as nn
    torch.manual_seed(PAIRED_SEED)
    np.random.seed(PAIRED_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, m, R, valid, _ = _masked_decompose(fold)
    sb = np.maximum(np.asarray(fold["source_basal"], dtype=np.float32), 0.0)
    tb = np.maximum(np.asarray(fold["target_basal"], dtype=np.float32), 0.0)
    R32 = R.astype(np.float32)
    S, P, G = R.shape
    X_tr, y_tr = [], []
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = om[:, ok, None]
        R_o = ((R32[:, ok, :] * om3).sum(axis=0) / cnt_o[ok, None]).astype(np.float32)
        b_o = ((sb[:, None, :] * om3).sum(axis=0) / cnt_o[ok, None]).astype(np.float32)
        b_i = np.broadcast_to(sb[i][None, :], R_o.shape)
        feats = np.stack([R_o, b_o, b_i, b_i - b_o], axis=-1).reshape(-1, 4)
        X_tr.append(feats)
        y_tr.append(R32[i, ok].reshape(-1))
    X_tr_t = torch.from_numpy(np.vstack(X_tr)).to(device)
    y_tr_t = torch.from_numpy(np.concatenate(y_tr)).to(device)
    model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    N = X_tr_t.shape[0]
    bs = 65536
    for _ in range(4):
        perm = torch.randperm(N, device=device)
        for j in range(0, N, bs):
            idx = perm[j:j + bs]
            loss = ((model(X_tr_t[idx]).squeeze(-1) - y_tr_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)[:, None]
    R_bar = ((R32 * vm3).sum(axis=0) / cnt_p).astype(np.float32)
    b_bar = ((sb[:, None, :] * vm3).sum(axis=0) / cnt_p).astype(np.float32)
    tb_b = np.broadcast_to(tb[None, :], (P, G))
    X_te = np.stack([R_bar, b_bar, tb_b, tb_b - b_bar], axis=-1).reshape(-1, 4)
    with torch.no_grad():
        R_hat = model(torch.from_numpy(X_te).to(device)).squeeze(-1).cpu().numpy().reshape(P, G)
    return (m.mean(axis=0) + R_hat).astype(np.float32)


def _b9_reduced_rank_regression(fold):
    _, m, R, valid, _ = _masked_decompose(fold)
    S, P, _ = R.shape
    R_bar = (R * valid[:, :, None]).sum(axis=0) / np.maximum(valid.sum(axis=0)[:, None], 1.0)
    _, s, Vt = np.linalg.svd(R_bar, full_matrices=False)
    r = min(32, len(s), max(P // 4, 2))
    Vt_r = Vt[:r, :]
    XX = np.zeros((r, r), dtype=np.float64)
    XY = np.zeros((r, r), dtype=np.float64)
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        R_o = (R[:, ok, :] * om[:, ok, None]).sum(axis=0) / cnt_o[ok, None]
        Z_o = R_o @ Vt_r.T
        Z_i = R[i, ok] @ Vt_r.T
        XX += Z_o.T @ Z_o
        XY += Z_o.T @ Z_i
    lam = float(np.trace(XX) / max(r, 1)) * 0.25 + 1e-8
    B = np.linalg.solve(XX + lam * np.eye(r), XY)
    R_hat = ((R_bar @ Vt_r.T) @ B) @ Vt_r
    return (m.mean(axis=0) + R_hat).astype(np.float32)


def _b10_cpa_style_ae(fold):
    import torch
    import torch.nn as nn
    torch.manual_seed(PAIRED_SEED)
    np.random.seed(PAIRED_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, m, R, valid, _ = _masked_decompose(fold)
    sb = np.maximum(np.asarray(fold["source_basal"], dtype=np.float32), 0.0)
    tb = np.maximum(np.asarray(fold["target_basal"], dtype=np.float32), 0.0)
    R32 = R.astype(np.float32)
    S, _, G = R.shape
    X_p, X_b, Y_t = [], [], []
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = om[:, ok, None]
        R_o = ((R32[:, ok, :] * om3).sum(axis=0) / cnt_o[ok, None]).astype(np.float32)
        b_o = ((sb[:, None, :] * om3).sum(axis=0) / cnt_o[ok, None]).astype(np.float32)
        X_p.append(R_o)
        X_b.append((sb[i][None, :] - b_o).astype(np.float32))
        Y_t.append(R32[i, ok])
    Xp_t = torch.from_numpy(np.vstack(X_p)).to(device)
    Xb_t = torch.from_numpy(np.vstack(X_b)).to(device)
    Yt_t = torch.from_numpy(np.vstack(Y_t)).to(device)

    class _CPALatent(nn.Module):
        def __init__(self, g_dim: int, z_dim: int = 64):
            super().__init__()
            self.enc_p = nn.Sequential(nn.Linear(g_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, z_dim))
            self.enc_c = nn.Sequential(nn.Linear(g_dim, 64), nn.GELU(), nn.Linear(64, z_dim))
            self.dec = nn.Sequential(nn.Linear(z_dim, 128), nn.GELU(), nn.Linear(128, g_dim))

        def forward(self, rp, db):
            return self.dec(self.enc_p(rp) * (1.0 + 0.2 * torch.tanh(self.enc_c(db))))

    model = _CPALatent(G, 64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    N = Xp_t.shape[0]
    bs = min(128, max(N // 4, 16))
    for _ in range(30):
        perm = torch.randperm(N, device=device)
        for j in range(0, N, bs):
            idx = perm[j:j + bs]
            loss = ((model(Xp_t[idx], Xb_t[idx]) - Yt_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)[:, None]
    R_bar = ((R32 * vm3).sum(axis=0) / cnt_p).astype(np.float32)
    b_bar = ((sb[:, None, :] * vm3).sum(axis=0) / cnt_p).astype(np.float32)
    db_te = (tb[None, :] - b_bar).astype(np.float32)
    with torch.no_grad():
        R_hat = model(torch.from_numpy(R_bar).to(device), torch.from_numpy(db_te).to(device)).cpu().numpy()
    return (m.mean(axis=0) + R_hat).astype(np.float32)


def _b11_linear_basal_shift(fold):
    _, m, R, valid, _ = _masked_decompose(fold)
    sb = np.maximum(np.asarray(fold["source_basal"], dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(fold["target_basal"], dtype=np.float64), 0.0)
    S = R.shape[0]
    num = den = 0.0
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = om[:, ok, None]
        R_o = (R[:, ok, :] * om3).sum(axis=0) / cnt_o[ok, None]
        b_o = (sb[:, None, :] * om3).sum(axis=0) / cnt_o[ok, None]
        ratio = np.clip((sb[i][None, :] + 0.2) / (b_o + 0.2), 0.0, 2.0)
        tr = R_o * ratio
        num += float(np.sum(tr * R[i, ok]))
        den += float(np.sum(tr * tr))
    alpha = float(np.clip(num / max(den, 1e-12), 0.0, 1.5))
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)[:, None]
    R_bar = (R * vm3).sum(axis=0) / cnt_p
    b_bar = (sb[:, None, :] * vm3).sum(axis=0) / cnt_p
    ratio_t = np.clip((tb[None, :] + 0.2) / (b_bar + 0.2), 0.0, 2.0)
    return (m.mean(axis=0) + alpha * ratio_t * R_bar).astype(np.float32)


def _b12_zo1_basal_ratio(fold):
    """B12: Zo-1-style (arXiv:2612.04139v2, eq. 11) gene-wise basal power-ratio transfer."""
    _, m, R, valid, _ = _masked_decompose(fold)
    sb = np.maximum(np.asarray(fold["source_basal"], dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(fold["target_basal"], dtype=np.float64), 0.0)
    S = R.shape[0]
    loo_pairs = []
    for i in range(S):
        om = valid.copy()
        om[i] = 0.0
        cnt_o = om.sum(axis=0)
        ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = om[:, ok, None]
        R_o = (R[:, ok, :] * om3).sum(axis=0) / cnt_o[ok, None]
        b_o = (sb[:, None, :] * om3).sum(axis=0) / cnt_o[ok, None]
        loo_pairs.append((R_o, R[i, ok], b_o, sb[i][None, :]))
    best_sse = np.inf
    best_cfg = (1.0, 0.0, 0.1)
    for eps in (0.01, 0.05, 0.15, 0.50):
        for gamma in (0.0, 0.25, 0.50, 0.75, 1.0, 1.25):
            num = den = yy = 0.0
            for R_o, R_i, b_o, b_i in loo_pairs:
                rg = np.clip(((b_i + eps) / (b_o + eps)) ** gamma, 0.0, 2.0)
                pred_o = R_o * rg
                num += float(np.sum(pred_o * R_i))
                den += float(np.sum(pred_o * pred_o))
                yy += float(np.sum(R_i * R_i))
            alpha = float(np.clip(num / max(den, 1e-12), 0.0, 2.0))
            sse = yy - 2.0 * alpha * num + (alpha * alpha) * den
            if sse < best_sse:
                best_sse = sse
                best_cfg = (alpha, gamma, eps)
    alpha, gamma, eps = best_cfg
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)[:, None]
    R_bar = (R * vm3).sum(axis=0) / cnt_p
    b_bar = (sb[:, None, :] * vm3).sum(axis=0) / cnt_p
    rg_t = np.clip(((tb[None, :] + eps) / (b_bar + eps)) ** gamma, 0.0, 2.0)
    return (m.mean(axis=0) + alpha * rg_t * R_bar).astype(np.float32)


def _run_rebat_variant(
    rebat_mod,
    fold: Dict[str, Any],
    *,
    transport_mode: str = "nonlinear",
    compat_enabled: bool = True,
    variance_mode: str = "full",
    spectral_mode: str = "bgn_cL2cR2",
    floor_enabled: bool = True,
    transport_basal: str = "true",
    compat_basal: str = "true",
    floor_basal: str = "true",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    # Exact fast path for unaltered ReBaT v1.1
    if (
        transport_mode == "nonlinear"
        and compat_enabled
        and variance_mode == "full"
        and spectral_mode == "bgn_cL2cR2"
        and floor_enabled
        and transport_basal == "true"
        and compat_basal == "true"
        and floor_basal == "true"
    ):
        return rebat_mod.predict_context_with_diagnostics(fold)

    Y, V_blk, V_cell, n_eff, valid_bool, vbv, sb, tb_true = rebat_mod._validate_and_sanitize_inputs(fold)
    S, P, G = Y.shape
    valid = valid_bool.astype(np.float64)
    vm3 = valid[:, :, None]
    vb3 = valid_bool[:, :, None]
    tb_sub = sb.mean(axis=0)
    tb_tr = tb_true if transport_basal == "true" else tb_sub
    tb_cp = tb_true if compat_basal == "true" else tb_sub
    tb_fl = tb_true if floor_basal == "true" else tb_sub

    m_s = (Y * vm3).sum(axis=1, keepdims=True) / np.maximum(vm3.sum(axis=1, keepdims=True), 1.0)
    R = np.where(vb3, Y - m_s, 0.0)

    if variance_mode == "equal":
        V_eff = np.full_like(V_cell, 1e-8)
    elif variance_mode == "cell_only":
        V_eff = np.where(vb3, np.maximum(V_cell, 1e-8), 1.0)
    elif variance_mode == "no_two_block":
        # Strict P0-10C fix: disable variance inflation strictly for true 2-block observations
        # (source_n_blocks <= 2), preserving K >= 3 blocks even when n_eff < 2.5!
        if "source_n_blocks" not in fold:
            raise ValueError("no_two_block ablation requires source_n_blocks in fold")
        n_blk = np.asarray(fold["source_n_blocks"], dtype=np.float64)
        if n_blk.shape != (S, P) or not np.all(np.isfinite(n_blk[valid_bool])):
            raise ValueError("Invalid source_n_blocks in fold")
        df_blk = np.maximum(n_eff - 1.0, 0.0) * vbv * (n_blk >= 3.0).astype(np.float64)
        ratio_sp = np.sum(V_blk, axis=2) / np.maximum(np.sum(V_cell, axis=2), 1e-12)
        phi_sp = 1.0 + (df_blk / (4.0 + df_blk)) * np.maximum(ratio_sp - 1.0, 0.0)
        V_eff = np.where(vb3, np.maximum(V_cell * phi_sp[:, :, None], 1e-8), 1.0)
    else:
        df_blk = np.maximum(n_eff - 1.0, 0.0) * vbv
        ratio_sp = np.sum(V_blk, axis=2) / np.maximum(np.sum(V_cell, axis=2), 1e-12)
        phi_sp = 1.0 + (df_blk / (4.0 + df_blk)) * np.maximum(ratio_sp - 1.0, 0.0)
        V_eff = np.where(vb3, np.maximum(V_cell * phi_sp[:, :, None], 1e-8), 1.0)

    if transport_mode == "none":
        R_tr = R
        V_tr = V_eff
    elif transport_mode == "first_order":
        def _fo(Rs, bs_in, bt_in, d):
            num = 1.0 - (1.0 - d) * np.exp(-np.maximum(bt_in, 0.0))
            den = np.maximum(1.0 - (1.0 - d) * np.exp(-np.maximum(bs_in, 0.0)), 1e-8)
            return np.clip(num / den, 0.0, 2.0) * Rs
        # Fit first-order transport strictly via masked LOO
        loo_items = []
        for i in range(S):
            om = valid.copy(); om[i] = 0.0; cnt_o = om.sum(axis=0)
            ok = (valid[i] > 0.5) & (cnt_o >= 1.0)
            if int(ok.sum()) < 2:
                continue
            om3 = om[:, ok, None]; cnt_ok = cnt_o[ok, None]; R_ok = R[:, ok, :]
            loo_items.append((R_ok, om3, cnt_ok, (R_ok * om3).sum(axis=0) / cnt_ok, R[i, ok, :], sb[i]))
        best_sse, theta, delta = np.inf, 0.0, 0.12
        for d in (0.01, 0.04, 0.12, 0.30, 0.70):
            g00 = g01 = g11 = r0 = r1 = yy = 0.0
            for R_ok, om3, cnt_ok, R_o, R_i, b_i in loo_items:
                f0 = R_o
                f1 = (_fo(R_ok, sb[:, None, :], b_i[None, None, :], d) * om3).sum(axis=0) / cnt_ok
                g00 += float(np.sum(f0 * f0)); g01 += float(np.sum(f0 * f1)); g11 += float(np.sum(f1 * f1))
                r0 += float(np.sum(f0 * R_i)); r1 += float(np.sum(f1 * R_i)); yy += float(np.sum(R_i * R_i))
            if g00 < 1e-12:
                continue
            reg = 1e-4 * g00
            c0, c1 = np.linalg.solve(np.array([[g00 + reg, g01], [g01, g11 + reg]]), np.array([r0, r1]))
            if c0 < 0.0: c0, c1 = 0.0, max(r1 / max(g11 + reg, 1e-12), 0.0)
            elif c1 < 0.0: c1, c0 = 0.0, max(r0 / max(g00 + reg, 1e-12), 0.0)
            sse = yy - 2.0 * (c0 * r0 + c1 * r1) + (c0 * c0 * g00 + 2.0 * c0 * c1 * g01 + c1 * c1 * g11)
            if sse < best_sse:
                best_sse, theta, delta = sse, float(c1 / max(c0 + c1, 1e-6)), float(d)
        R_mult = _fo(R, sb[:, None, :], tb_tr[None, None, :], delta)
        R_tr = np.where(vb3, (1.0 - theta) * R + theta * R_mult, 0.0)
        eff_gain = np.where(np.abs(R) > 1e-6, np.clip(np.abs(R_tr / np.where(np.abs(R) > 1e-6, R, 1.0)), 0.0, 2.0), 1.0)
        V_tr = V_eff if variance_mode == "equal" else np.where(vb3, np.maximum(V_eff * (eff_gain ** 2), 1e-8), 1.0)
    else:
        theta, delta = rebat_mod._fit_shifted_log1p_params(R, valid, sb)
        R_mult = rebat_mod._shifted_log1p_transport(R, sb[:, None, :], tb_tr[None, None, :], delta)
        R_tr = np.where(vb3, (1.0 - theta) * R + theta * R_mult, 0.0)
        eff_gain = np.where(np.abs(R) > 1e-6, np.clip(np.abs(R_tr / np.where(np.abs(R) > 1e-6, R, 1.0)), 0.0, 2.0), 1.0)
        V_tr = V_eff if variance_mode == "equal" else np.where(vb3, np.maximum(V_eff * (eff_gain ** 2), 1e-8), 1.0)

    cnt_p = np.maximum(valid.sum(axis=0), 1.0)
    R_eq = (R_tr * vm3).sum(axis=0) / cnt_p[:, None]
    var_tr = (((R_tr - R_eq[None, :, :]) ** 2) * vm3).sum(axis=0) / np.maximum(cnt_p - 1.0, 1.0)[:, None]
    mean_V_tr = (V_tr * vm3).sum(axis=0) / cnt_p[:, None]
    tau2_g = np.maximum((var_tr - mean_V_tr).mean(axis=0), 1e-8)

    w_init = vm3 / (V_tr + tau2_g[None, None, :])
    R_init = (R_tr * w_init).sum(axis=0) / np.maximum(w_init.sum(axis=0), 1e-12)

    b_scale = np.maximum(np.var(sb, axis=0) + 0.1, 0.1)
    d_gene = ((sb - tb_cp[None, :]) ** 2) / b_scale[None, :]
    q_pg = R_init ** 2
    q_pg = q_pg / np.maximum(q_pg.sum(axis=1, keepdims=True), 1e-12)
    w_pert_compat = np.exp(-0.5 * np.minimum(np.einsum("pg,sg->sp", q_pg, d_gene), 6.0))

    if spectral_mode == "gene_eb_no_svd":
        compat_g = w_pert_compat[:, :, None] if compat_enabled else np.ones((S, P, G), dtype=np.float64)
        R_hat = rebat_mod._eb_1d_mode_random_effects_compat(R_tr, V_tr, valid, compat_g, np.ones(G, dtype=np.float64))
    else:
        _, s_vals, Vt = np.linalg.svd(R_init, full_matrices=False)
        w_bgn, _, _ = rebat_mod._bgn_subspace_overlap_sq(s_vals, P, G)
        if spectral_mode == "bgn_cL2cR2":
            r = max(min(int(np.sum(w_bgn > 1e-4)), len(s_vals)), 1)
            w_r = w_bgn[:r]
        elif spectral_mode == "mp_rank_only":
            r = max(min(int(np.sum(w_bgn > 1e-4)), len(s_vals)), 1)
            w_r = np.ones(r, dtype=np.float64)
        elif spectral_mode == "fixed_r64":
            r = min(64, len(s_vals))
            w_r = np.ones(r, dtype=np.float64)
        else:
            raise ValueError(spectral_mode)
        V_r = Vt[:r, :]
        V_r2 = V_r ** 2
        if compat_enabled:
            w_prog_compat = np.exp(-0.5 * np.minimum(np.einsum("rg,sg->sr", V_r2, d_gene), 6.0))[:, None, :] * w_pert_compat[:, :, None]
        else:
            w_prog_compat = np.ones((S, P, r), dtype=np.float64)
        Z = np.einsum("spg,rg->spr", R_tr, V_r)
        VZ = np.einsum("spg,rg->spr", V_tr, V_r2)
        Z_hat = rebat_mod._eb_1d_mode_random_effects_compat(Z, VZ, valid, w_prog_compat, w_r)
        R_hat = Z_hat @ V_r

    m_hat = m_s.mean(axis=0)
    Y_hat = m_hat + R_hat
    if floor_enabled:
        Y_hat = np.maximum(Y_hat, -tb_fl[None, :])
    return Y_hat.astype(np.float32), {}


# Canonical arm specifications
ARM_REGISTRY = {
    # Primary & 14 comparators
    "ReBaT": ("rebat_variant", {}),
    "B0_zero": ("baseline", _b0_zero),
    "B1_source_wide_mean": ("baseline", _b1_source_wide_mean),
    "B2_source_pert_mean": ("baseline", _b2_source_pert_mean),
    "B3_nearest_basal": ("baseline", _b3_nearest_basal),
    "B4_precision_weighted_vcell": ("baseline", _b4_precision_weighted_vcell),
    "B5_source_ridge": ("baseline", _b5_source_ridge),
    "B6_bipert_inspired_lowrank": ("baseline", _b6_bipert_inspired_lowrank),
    "B7_basal_gated_linear": ("baseline", _b7_basal_gated_linear),
    "B8_matched_mlp": ("baseline", _b8_matched_mlp),
    "B9_reduced_rank_regression": ("baseline", _b9_reduced_rank_regression),
    "B10_cpa_style_ae": ("baseline", _b10_cpa_style_ae),
    "B11_linear_basal_shift": ("baseline", _b11_linear_basal_shift),
    "B12_zo1_basal_ratio": ("baseline", _b12_zo1_basal_ratio),
    "B13_calibrated_lowrank": (
        "rebat_variant",
        dict(transport_mode="none", compat_enabled=False, variance_mode="equal", spectral_mode="bgn_cL2cR2", floor_enabled=False),
    ),
    # 6-arm Factorial Gate G4 controls (G4_1_Full == ReBaT)
    "G4_2_Substitution": (
        "rebat_variant",
        dict(transport_basal="sub", compat_basal="sub", floor_basal="sub"),
    ),
    "G4_3_FloorControlledSub": (
        "rebat_variant",
        dict(transport_basal="sub", compat_basal="sub", floor_basal="true"),
    ),
    "G4_4_CompatOnly": (
        "rebat_variant",
        dict(transport_mode="none", compat_enabled=True, floor_enabled=True),
    ),
    "G4_5_TransportOnly": (
        "rebat_variant",
        dict(transport_mode="nonlinear", compat_enabled=False, floor_enabled=True),
    ),
    "G4_6_FloorOnly": (
        "rebat_variant",
        dict(transport_mode="none", compat_enabled=False, floor_enabled=True),
    ),
    # Matched component ablations
    "Abl_FirstOrderTransport": ("rebat_variant", dict(transport_mode="first_order")),
    "Abl_NoVarReliability_EqualV": ("rebat_variant", dict(variance_mode="equal")),
    "Abl_CellVarOnly_NoBlock": ("rebat_variant", dict(variance_mode="cell_only")),
    "Abl_NoTwoBlockInflation": ("rebat_variant", dict(variance_mode="no_two_block")),
    "Abl_AdaptiveRank_NoOverlap": ("rebat_variant", dict(spectral_mode="mp_rank_only")),
    "Abl_FixedRank64": ("rebat_variant", dict(spectral_mode="fixed_r64")),
    "Abl_NoProgramSpace_GeneEB": ("rebat_variant", dict(spectral_mode="gene_eb_no_svd")),
    "Abl_NoFinalFloor": ("rebat_variant", dict(floor_enabled=False)),
}


def run_arm(
    arm_name: str,
    fold: Dict[str, Any],
    train_path: pathlib.Path,
    expected_sha256: str | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if arm_name.endswith("__basal_sub"):
        base_name = arm_name[: -len("__basal_sub")]
        sub = {k: v.copy() for k, v in fold.items()}
        S = sub["source_basal"].shape[0]
        sub["target_basal"] = sub["source_basal"].mean(axis=0).astype(np.float32)
        if "source_basal_detect" in sub:
            sub["target_basal_detect"] = sub["source_basal_detect"].mean(axis=0).astype(np.float32)
        if "source_basal_se" in sub:
            sub["target_basal_se"] = (
                np.sqrt(np.sum(sub["source_basal_se"].astype(np.float64) ** 2, axis=0)) / float(S)
            ).astype(np.float32)
        return run_arm(base_name, sub, train_path, expected_sha256)

    kind, spec = ARM_REGISTRY[arm_name]
    if kind == "baseline":
        return np.asarray(spec(fold), dtype=np.float32), {}
    rebat_mod, _ = load_rebat_module(train_path, expected_sha256)
    return _run_rebat_variant(rebat_mod, fold, **spec)
