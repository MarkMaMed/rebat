#!/usr/bin/env python3
"""ReBaT v1.1 (`train.py`) — Reliability- and Basal-Aware Transfer Estimator.

DC-3 Phase B mathematically repaired and hardened confirmatory estimator (`rebat-v1.1-frozen`):
  - P0-01: Exact Benaych-Georges-Nadakuditi (2012) / Gavish-Donoho (2017, eqs. 15-16)
    rank-1 empirical-subspace squared Frobenius cosine overlap w_k = c_{L,k}^2 * c_{R,k}^2,
    symmetric under P <-> G transpose and well-defined for all aspect ratios including P == G.
  - P0-02: Endpoint-stable trigonometric midpoint quadrature for the Marchenko-Pastur median
    with exact bin-edge interpolation (< 5e-7 error across all aspect ratios including beta = 1).
  - P0-03: Exact per-source-before-averaging masked source-LOO fitting for basal-conditioned
    nonlinear response transport (zero missing-source basal mismatch; matches prediction order).
  - P0-04: Qualified as a basal-conditioned nonlinear response transformation on the
    log-expression scale (exact identity on the feasible domain R >= -b_s), with moderated
    perturbation-level variance inflation (nu0 = 4) and approximate secant variance propagation.
  - P0-05: Strict input schema validation and IEEE NaN-safe mask sanitization before arithmetic.
"""
from __future__ import annotations

import functools
from typing import Any, Dict, Tuple

import numpy as np


@functools.lru_cache(maxsize=128)
def _mp_median(beta: float, n_grid: int = 8192) -> float:
    """Exact Marchenko-Pastur distribution median via smooth trigonometric quadrature.

    Uses lambda(theta) = 1 + beta - 2*sqrt(beta)*cos(theta) on theta in (0, pi) with
    probability density (2*sin^2(theta)) / (pi * lambda(theta)), which remains strictly
    bounded at theta = 0 even for exact square matrices (beta = 1 -> 0.652776).
    """
    beta_c = float(np.clip(beta, 1e-6, 1.0))
    edges = np.linspace(0.0, np.pi, n_grid + 1, dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    dtheta = np.pi / float(n_grid)
    lam_mid = 1.0 + beta_c - 2.0 * np.sqrt(beta_c) * np.cos(mids)
    w = (2.0 * (np.sin(mids) ** 2)) / (np.pi * np.maximum(lam_mid, 1e-15)) * dtheta
    cdf = np.empty(n_grid + 1, dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(w, out=cdf[1:])
    cdf /= cdf[-1]
    idx = int(np.searchsorted(cdf, 0.5))
    idx = max(1, min(idx, n_grid))
    c0, c1 = cdf[idx - 1], cdf[idx]
    frac = (0.5 - c0) / max(c1 - c0, 1e-15)
    theta_med = edges[idx - 1] + frac * (edges[idx] - edges[idx - 1])
    return float(1.0 + beta_c - 2.0 * np.sqrt(beta_c) * np.cos(theta_med))


def _bgn_subspace_overlap_sq(s_vals: np.ndarray, P: int, G: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact BGN (2012) / Gavish-Donoho (2017, eqs. 15-16) singular-vector squared overlaps.

    Returns (w_subspace, cL2, cR2), where w_subspace = cL2 * cR2 is the asymptotic squared
    Frobenius cosine similarity <u_hat v_hat^T, u v^T>_F^2 between empirical and population
    rank-1 spikes above the Marchenko-Pastur bulk edge y_edge = 1 + sqrt(beta).
    """
    m_min = min(P, G)
    m_max = max(P, G)
    beta = float(m_min) / float(m_max)
    mu_med = _mp_median(beta)
    sigma_mp = float(np.median(s_vals)) / np.sqrt(max(mu_med, 1e-12))
    y = s_vals / max(sigma_mp, 1e-12)
    y_edge = 1.0 + np.sqrt(beta)
    above = y > y_edge

    cL2 = np.zeros_like(y, dtype=np.float64)
    cR2 = np.zeros_like(y, dtype=np.float64)
    if np.any(above):
        y2 = y[above] ** 2
        z = y2 - 1.0 - beta
        disc = np.maximum(z * z - 4.0 * beta, 0.0)
        t = 0.5 * (z + np.sqrt(disc))
        a_L = float(P) / float(m_max)
        a_R = float(G) / float(m_max)
        cL2[above] = np.clip((t * t - beta) / np.maximum(t * t + a_L * t, 1e-12), 0.0, 1.0)
        cR2[above] = np.clip((t * t - beta) / np.maximum(t * t + a_R * t, 1e-12), 0.0, 1.0)
    return np.clip(cL2 * cR2, 0.0, 1.0), cL2, cR2


def _eb_1d_mode_random_effects_compat(
    X: np.ndarray,
    V: np.ndarray,
    valid: np.ndarray,
    compat_w: np.ndarray,
    mode_overlap_w: np.ndarray,
) -> np.ndarray:
    """BGN-attenuated 1D random-effects empirical-Bayes mode shrinkage with compatibility weights."""
    vm3 = valid[:, :, None]
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)
    n_pairs = np.maximum(cnt_p * (cnt_p - 1.0), 1.0)[:, None]

    sum_X = (X * vm3).sum(axis=0)
    sum_X2 = ((X ** 2) * vm3).sum(axis=0)
    cross_prod = (sum_X ** 2 - sum_X2) / n_pairs

    X_eq = sum_X / cnt_p[:, None]
    var_s = (((X - X_eq[None, :, :]) ** 2) * vm3).sum(axis=0) / np.maximum(cnt_p - 1.0, 1.0)[:, None]
    mean_V = (V * vm3).sum(axis=0) / cnt_p[:, None]
    het_raw = var_s - mean_V

    sig2_raw = np.maximum(cross_prod.mean(axis=0), 0.0)[None, :]
    tau2_d = np.maximum(het_raw.mean(axis=0), 1e-8)[None, :]

    prec_raw = vm3 / (V + tau2_d[None, :, :])
    w_comb = prec_raw * compat_w
    sum_w = np.maximum(w_comb.sum(axis=0), 1e-12)
    w_norm = w_comb / sum_w[None, :, :]

    X_re = (w_norm * X).sum(axis=0)
    W_pd = ((w_norm ** 2) * (V + tau2_d[None, :, :]) * vm3).sum(axis=0)

    shrink = (mode_overlap_w[None, :] * sig2_raw) / np.maximum(sig2_raw + W_pd, 1e-12)
    return shrink * X_re


def _shifted_log1p_transport(
    R_src: np.ndarray,
    b_src: np.ndarray,
    b_tgt: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Basal-conditioned nonlinear response transformation on the log-expression scale.

    Satisfies exact identity T(R; b, b) = R on the feasible domain R >= -b_s, smoothly
    enforces repression floor at b_t = 0, and bounds magnification by 2|R_src|.
    """
    bs = np.maximum(b_src, 0.0)
    bt = np.maximum(b_tgt, 0.0)
    mu_s = np.expm1(bs)
    mu_t = np.expm1(bt)
    mu_sp = np.expm1(np.maximum(bs + R_src, 0.0))
    scale = (mu_t + delta) / (mu_s + delta)
    mu_tp = np.maximum(mu_t + (mu_sp - mu_s) * scale, 0.0)
    R_mult = np.log1p(mu_tp) - bt
    cap = 2.0 * np.abs(R_src)
    return np.clip(R_mult, -cap, cap)


def _fit_shifted_log1p_params(
    R: np.ndarray,
    valid: np.ndarray,
    sb: np.ndarray,
) -> Tuple[float, float]:
    """Fit transport parameters (theta, delta) strictly via masked source-context LOO.

    Each available source s != i is transported from its own basal profile sb[s] to the
    pseudo-target basal sb[i] BEFORE masked averaging, matching prediction-time operator
    order and guaranteeing exact source-membership alignment under missingness (P0-03).
    """
    S, _, _ = R.shape
    loo_items = []
    for i in range(S):
        vi = valid[i] > 0.5
        others_mask = valid.copy()
        others_mask[i] = 0.0
        cnt_o = others_mask.sum(axis=0)
        ok = vi & (cnt_o >= 1.0)
        if int(ok.sum()) < 2:
            continue
        om3 = others_mask[:, ok, None]
        cnt_ok = cnt_o[ok, None]
        R_ok = R[:, ok, :]
        R_o = (R_ok * om3).sum(axis=0) / cnt_ok
        R_i = R[i, ok, :]
        loo_items.append((R_ok, om3, cnt_ok, R_o, R_i, sb[i]))

    if not loo_items:
        return 0.0, 0.12

    delta_grid = (0.01, 0.04, 0.12, 0.30, 0.70)
    best_sse = np.inf
    best_params = (0.0, 0.12)
    for delta in delta_grid:
        g00 = g01 = g11 = r0 = r1 = yy = 0.0
        for R_ok, om3, cnt_ok, R_o, R_i, b_i in loo_items:
            f0 = R_o
            R_tr_s = _shifted_log1p_transport(R_ok, sb[:, None, :], b_i[None, None, :], delta)
            f1 = (R_tr_s * om3).sum(axis=0) / cnt_ok
            g00 += float(np.sum(f0 * f0))
            g01 += float(np.sum(f0 * f1))
            g11 += float(np.sum(f1 * f1))
            r0 += float(np.sum(f0 * R_i))
            r1 += float(np.sum(f1 * R_i))
            yy += float(np.sum(R_i * R_i))
        if g00 < 1e-12:
            continue
        reg = 1e-4 * g00
        mat = np.array([[g00 + reg, g01], [g01, g11 + reg]], dtype=np.float64)
        rhs = np.array([r0, r1], dtype=np.float64)
        c0, c1 = np.linalg.solve(mat, rhs)
        if c0 < 0.0:
            c0 = 0.0
            c1 = max(r1 / max(g11 + reg, 1e-12), 0.0)
        elif c1 < 0.0:
            c1 = 0.0
            c0 = max(r0 / max(g00 + reg, 1e-12), 0.0)
        sse = yy - 2.0 * (c0 * r0 + c1 * r1) + (c0 * c0 * g00 + 2.0 * c0 * c1 * g01 + c1 * c1 * g11)
        if sse < best_sse:
            best_sse = sse
            theta = float(c1 / max(c0 + c1, 1e-6))
            best_params = (theta, float(delta))

    return best_params


def _validate_and_sanitize_inputs(fold: Dict[str, Any]) -> Tuple[np.ndarray, ...]:
    """Validate shapes, mask integrity, coverage, and finiteness; sanitize masked-out slots."""
    required = (
        "source_Y",
        "source_V_block",
        "source_V_cell",
        "source_n_eff_blocks",
        "source_valid_mask",
        "source_v_block_valid",
        "source_basal",
        "target_basal",
    )
    missing = [k for k in required if k not in fold]
    if missing:
        raise ValueError(f"Missing required fold keys: {missing}")

    Y_raw = np.asarray(fold["source_Y"], dtype=np.float64)
    if Y_raw.ndim != 3:
        raise ValueError(f"source_Y must be 3D (S, P, G), got shape {Y_raw.shape}")
    S, P, G = Y_raw.shape
    if S < 2 or P < 2 or G < 1:
        raise ValueError(f"Require S>=2, P>=2, G>=1; got (S={S}, P={P}, G={G})")

    V_blk_raw = np.asarray(fold["source_V_block"], dtype=np.float64)
    V_cell_raw = np.asarray(fold["source_V_cell"], dtype=np.float64)
    n_eff_raw = np.asarray(fold["source_n_eff_blocks"], dtype=np.float64)
    valid_raw = np.asarray(fold["source_valid_mask"])
    vbv_raw = np.asarray(fold["source_v_block_valid"])
    sb_raw = np.asarray(fold["source_basal"], dtype=np.float64)
    tb_raw = np.asarray(fold["target_basal"], dtype=np.float64)

    if V_blk_raw.shape != (S, P, G) or V_cell_raw.shape != (S, P, G):
        raise ValueError("source_V_block and source_V_cell must match source_Y shape (S, P, G)")
    if n_eff_raw.shape != (S, P) or valid_raw.shape != (S, P) or vbv_raw.shape != (S, P):
        raise ValueError("source_n_eff_blocks, source_valid_mask, source_v_block_valid must have shape (S, P)")
    if sb_raw.shape != (S, G) or tb_raw.shape != (G,):
        raise ValueError(f"Expected source_basal ({S}, {G}) and target_basal ({G},), got {sb_raw.shape}, {tb_raw.shape}")

    if valid_raw.dtype == bool:
        valid_bool = valid_raw.copy()
    else:
        valid_f = np.asarray(valid_raw, dtype=np.float64)
        if not np.all(np.isfinite(valid_f)) or not np.all((valid_f == 0.0) | (valid_f == 1.0)):
            raise ValueError("source_valid_mask must be strictly binary (bool or 0/1)")
        valid_bool = valid_f > 0.5

    if vbv_raw.dtype == bool:
        vbv_bool = vbv_raw.copy()
    else:
        vbv_f = np.asarray(vbv_raw, dtype=np.float64)
        if not np.all(np.isfinite(vbv_f)) or not np.all((vbv_f == 0.0) | (vbv_f == 1.0)):
            raise ValueError("source_v_block_valid must be strictly binary (bool or 0/1)")
        vbv_bool = vbv_f > 0.5

    if int(valid_bool.sum(axis=0).min()) < 2:
        raise ValueError("Every perturbation must have at least 2 valid source contexts")
    if int(valid_bool.sum(axis=1).min()) < 1:
        raise ValueError("Every source context must have at least 1 valid perturbation")

    if not (np.all(np.isfinite(sb_raw)) and np.all(np.isfinite(tb_raw))):
        raise ValueError("Non-finite values in source_basal or target_basal")
    if float(sb_raw.min()) < -1e-6 or float(tb_raw.min()) < -1e-6:
        raise ValueError("Negative basal expression values (< -1e-6) are invalid for log1p scale")

    vb3 = valid_bool[:, :, None]
    if not (np.all(np.isfinite(Y_raw[valid_bool])) and np.all(np.isfinite(V_cell_raw[valid_bool])) and np.all(np.isfinite(V_blk_raw[valid_bool]))):
        raise ValueError("Non-finite values in valid entries of source_Y / source_V_cell / source_V_block")
    if not np.all(np.isfinite(n_eff_raw[valid_bool])):
        raise ValueError("Non-finite values in valid entries of source_n_eff_blocks")
    if float(V_cell_raw[valid_bool].min()) < 0.0 or float(V_blk_raw[valid_bool].min()) < 0.0:
        raise ValueError("Negative variance estimates in valid source entries")

    # Sanitize masked-out slots with np.where BEFORE any arithmetic (prevents IEEE NaN * 0 == NaN)
    Y = np.where(vb3, Y_raw, 0.0)
    V_blk = np.where(vb3, np.maximum(V_blk_raw, 1e-8), 1.0)
    V_cell = np.where(vb3, np.maximum(V_cell_raw, 1e-8), 1.0)
    n_eff = np.where(valid_bool, np.maximum(n_eff_raw, 1.0), 1.0)
    vbv = np.where(valid_bool, vbv_bool.astype(np.float64), 0.0)
    sb = np.maximum(sb_raw, 0.0)
    tb = np.maximum(tb_raw, 0.0)
    return Y, V_blk, V_cell, n_eff, valid_bool, vbv, sb, tb


def predict_context_with_diagnostics(fold: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run ReBaT v1.1 and return (Y_hat, internal_diagnostics) for transparent reporting (P1-06)."""
    Y, V_blk, V_cell, n_eff, valid_bool, vbv, sb, tb = _validate_and_sanitize_inputs(fold)
    S, P, G = Y.shape
    valid = valid_bool.astype(np.float64)
    vm3 = valid[:, :, None]
    vb3 = valid_bool[:, :, None]

    # 1. Decompose into shared perturbation shift m_s and perturbation-specific residual R
    m_s = (Y * vm3).sum(axis=1, keepdims=True) / np.maximum(vm3.sum(axis=1, keepdims=True), 1.0)
    R = np.where(vb3, Y - m_s, 0.0)

    # 2. Moderated perturbation-level variance inflation V_eff (nu0 = 4.0)
    df_blk = np.maximum(n_eff - 1.0, 0.0) * vbv
    nu0 = 4.0
    ratio_sp = np.sum(V_blk, axis=2) / np.maximum(np.sum(V_cell, axis=2), 1e-12)
    phi_sp = 1.0 + (df_blk / (nu0 + df_blk)) * np.maximum(ratio_sp - 1.0, 0.0)
    V_eff = np.where(vb3, np.maximum(V_cell * phi_sp[:, :, None], 1e-8), 1.0)

    # 3. Basal-conditioned nonlinear response transformation + approximate secant variance scaling
    theta, delta = _fit_shifted_log1p_params(R, valid, sb)
    bs_3 = sb[:, None, :]
    bt_3 = tb[None, None, :]
    mu_s = np.expm1(bs_3)
    mu_t = np.expm1(bt_3)
    src_floor_mask = (bs_3 + R < 0.0) & vb3
    mu_sp = np.expm1(np.maximum(bs_3 + R, 0.0))
    mu_tp_raw = mu_t + (mu_sp - mu_s) * ((mu_t + delta) / (mu_s + delta))
    tgt_floor_mask = (mu_tp_raw < 0.0) & vb3
    R_mult_raw = np.log1p(np.maximum(mu_tp_raw, 0.0)) - bt_3
    cap = 2.0 * np.abs(R)
    cap_mask = (np.abs(R_mult_raw) > cap) & vb3
    R_mult = np.clip(R_mult_raw, -cap, cap)

    R_tr = np.where(vb3, (1.0 - theta) * R + theta * R_mult, 0.0)
    eff_gain = np.where(
        np.abs(R) > 1e-6,
        np.clip(np.abs(R_tr / np.where(np.abs(R) > 1e-6, R, 1.0)), 0.0, 2.0),
        1.0,
    )
    V_tr = np.where(vb3, np.maximum(V_eff * (eff_gain ** 2), 1e-8), 1.0)

    # 4. Precision-weighted consensus & exact BGN / Marchenko-Pastur spectral program basis
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)
    R_eq = (R_tr * vm3).sum(axis=0) / cnt_p[:, None]
    var_tr = (((R_tr - R_eq[None, :, :]) ** 2) * vm3).sum(axis=0) / np.maximum(cnt_p - 1.0, 1.0)[:, None]
    mean_V_tr = (V_tr * vm3).sum(axis=0) / cnt_p[:, None]
    tau2_g = np.maximum((var_tr - mean_V_tr).mean(axis=0), 1e-8)

    w_init = vm3 / (V_tr + tau2_g[None, None, :])
    R_init = (R_tr * w_init).sum(axis=0) / np.maximum(w_init.sum(axis=0), 1e-12)

    _, s_vals, Vt = np.linalg.svd(R_init, full_matrices=False)
    w_all, _, _ = _bgn_subspace_overlap_sq(s_vals, P, G)
    n_super = int(np.sum(w_all > 1e-4))
    fallback_rank1 = n_super == 0
    r = max(min(n_super, len(s_vals)), 1)
    V_r = Vt[:r, :]
    V_r2 = V_r ** 2
    w_r = w_all[:r]

    # 5. Perturbation- and program-level basal compatibility + BGN-attenuated mode EB
    b_scale = np.maximum(np.var(sb, axis=0) + 0.1, 0.1)
    d_gene = ((sb - tb[None, :]) ** 2) / b_scale[None, :]
    q_pg = R_init ** 2
    q_pg = q_pg / np.maximum(q_pg.sum(axis=1, keepdims=True), 1e-12)
    w_pert_compat = np.exp(-0.5 * np.minimum(np.einsum("pg,sg->sp", q_pg, d_gene), 6.0))
    w_prog_compat = (
        np.exp(-0.5 * np.minimum(np.einsum("rg,sg->sr", V_r2, d_gene), 6.0))[:, None, :]
        * w_pert_compat[:, :, None]
    )

    Z = np.einsum("spg,rg->spr", R_tr, V_r)
    VZ = np.einsum("spg,rg->spr", V_tr, V_r2)
    Z_hat = _eb_1d_mode_random_effects_compat(Z, VZ, valid, w_prog_compat, w_r)
    R_hat = Z_hat @ V_r

    # 6. Recombine shared shift and enforce physical non-negativity floor b_t + Y_hat >= 0
    m_hat = m_s.mean(axis=0)
    Y_pre_floor = m_hat + R_hat
    final_floor_frac = float(np.mean(Y_pre_floor < -tb[None, :]))
    Y_hat = np.maximum(Y_pre_floor, -tb[None, :])

    n_valid_entries = float(max(int(valid_bool.sum()) * G, 1))
    phi_valid = phi_sp[valid_bool]
    ratio_valid = ratio_sp[valid_bool]
    neff_valid = n_eff[valid_bool]
    diag = {
        "theta": float(theta),
        "delta": float(delta),
        "rank_retained": int(r),
        "n_supercritical_modes": int(n_super),
        "fallback_rank1": bool(fallback_rank1),
        "phi_sp_median": float(np.median(phi_valid)),
        "phi_sp_p90": float(np.quantile(phi_valid, 0.90)),
        "phi_sp_max": float(np.max(phi_valid)),
        "ratio_sp_median": float(np.median(ratio_valid)),
        "ratio_sp_p90": float(np.quantile(ratio_valid, 0.90)),
        "n_eff_median": float(np.median(neff_valid)),
        "vbv_frac": float(np.mean(vbv[valid_bool])),
        "src_floor_frac": float(src_floor_mask.sum() / n_valid_entries),
        "tgt_floor_frac": float(tgt_floor_mask.sum() / n_valid_entries),
        "cap_2R_frac": float(cap_mask.sum() / n_valid_entries),
        "final_floor_frac": final_floor_frac,
    }
    return Y_hat.astype(np.float32), diag


def predict_context(fold: Dict[str, Any]) -> np.ndarray:
    pred, _ = predict_context_with_diagnostics(fold)
    return pred


if __name__ == "__main__":
    import pathlib
    from prepare import run_trusted_evaluation

    raise SystemExit(run_trusted_evaluation(pathlib.Path(__file__)))
