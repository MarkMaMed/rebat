"""Core ReBaT v1.1 estimator for zero-shot cross-context perturbation response transfer.

ReBaT integrates four closed-form statistical and biophysical principles:
1. Moderated perturbation-level variance inflation (V_eff) combining matched-block
   independent-cell variance with replicate/donor/guide-block variance (nu0 = 4).
2. Basal-conditioned nonlinear response transformation on the log-expression scale
   (exact identity on the feasible domain R >= -b_s) with approximate secant variance
   propagation, fitted strictly via per-source-before-averaging masked source-context LOO.
3. Endpoint-stable trigonometric Marchenko-Pastur median and exact Benaych-Georges-
   Nadakuditi (2012) / Gavish-Donoho (2017, eqs. 15-16) rank-1 empirical-subspace
   squared Frobenius cosine overlap w_k = c_{L,k}^2 * c_{R,k}^2.
4. Perturbation- and program-level target-basal compatibility weighting inside a
   BGN-attenuated 1D random-effects empirical-Bayes program estimator, followed by
   physical non-negativity projection b_t + Y_hat >= 0.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import Any, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class ReBaTResult:
    """Structured prediction and diagnostic summary returned by `rebat_transfer`."""

    Y_hat: np.ndarray
    theta: float
    delta: float
    effective_rank: int
    mean_subspace_overlap_sq: float
    mean_phi_overdispersion: float
    diagnostics: Dict[str, Any]


@functools.lru_cache(maxsize=128)
def mp_median(beta: float, n_grid: int = 8192) -> float:
    """Exact Marchenko-Pastur median via endpoint-stable trigonometric midpoint quadrature."""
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


def bgn_subspace_overlap_sq(s_vals: np.ndarray, n_perts: int, n_genes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact BGN (2012) / Gavish-Donoho (2017, eqs. 15-16) squared singular-vector overlaps.

    Returns `(w_subspace, cL2, cR2)` where `w_subspace = cL2 * cR2` is symmetric under
    matrix transposition (`n_perts <-> n_genes`).
    """
    m_min = min(n_perts, n_genes)
    m_max = max(n_perts, n_genes)
    beta = float(m_min) / float(m_max)
    mu_med = mp_median(beta)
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
        a_L = float(n_perts) / float(m_max)
        a_R = float(n_genes) / float(m_max)
        cL2[above] = np.clip((t * t - beta) / np.maximum(t * t + a_L * t, 1e-12), 0.0, 1.0)
        cR2[above] = np.clip((t * t - beta) / np.maximum(t * t + a_R * t, 1e-12), 0.0, 1.0)
    return np.clip(cL2 * cR2, 0.0, 1.0), cL2, cR2


def bgn_right_cosine_sq(s_vals: np.ndarray, n_perts: int, n_genes: int) -> np.ndarray:
    """Exact Benaych-Georges-Nadakuditi (2012) right singular-vector squared overlap c_R^2."""
    _, _, cR2 = bgn_subspace_overlap_sq(s_vals, n_perts, n_genes)
    return cR2


def shifted_log1p_transport(
    R_src: np.ndarray,
    b_src: np.ndarray,
    b_tgt: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Basal-conditioned nonlinear response transformation on the log-expression scale."""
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


def fit_shifted_log1p_params(
    R: np.ndarray,
    valid: np.ndarray,
    sb: np.ndarray,
    delta_grid: Tuple[float, ...] = (0.01, 0.04, 0.12, 0.30, 0.70),
) -> Tuple[float, float]:
    """Fit transport parameters (theta, delta) via per-source-before-averaging masked source-LOO."""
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

    best_sse = np.inf
    best_params = (0.0, 0.12)
    for delta in delta_grid:
        g00 = g01 = g11 = r0 = r1 = yy = 0.0
        for R_ok, om3, cnt_ok, R_o, R_i, b_i in loo_items:
            f0 = R_o
            R_tr_s = shifted_log1p_transport(R_ok, sb[:, None, :], b_i[None, None, :], delta)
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


def _eb_1d_mode_random_effects_compat(
    X: np.ndarray,
    V: np.ndarray,
    valid: np.ndarray,
    compat_w: np.ndarray,
    mode_overlap_w: np.ndarray,
) -> np.ndarray:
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


def rebat_transfer(
    source_Y: np.ndarray,
    source_basal: np.ndarray,
    target_basal: np.ndarray,
    source_V_cell: np.ndarray,
    source_V_block: np.ndarray | None = None,
    source_n_eff_blocks: np.ndarray | None = None,
    source_valid_mask: np.ndarray | None = None,
    source_v_block_valid: np.ndarray | None = None,
    nu0: float = 4.0,
) -> ReBaTResult:
    """Predict target-context mean transcriptional perturbation responses using ReBaT v1.1."""
    Y_raw = np.asarray(source_Y, dtype=np.float64)
    if Y_raw.ndim != 3:
        raise ValueError(f"source_Y must be 3D (S, P, G), got {Y_raw.shape}")
    S, P, G = Y_raw.shape
    if S < 2 or P < 2 or G < 1:
        raise ValueError(f"Require S>=2, P>=2, G>=1; got {(S, P, G)}")

    sb_raw = np.asarray(source_basal, dtype=np.float64)
    tb_raw = np.asarray(target_basal, dtype=np.float64)
    V_cell_raw = np.asarray(source_V_cell, dtype=np.float64)
    if sb_raw.shape != (S, G) or tb_raw.shape != (G,) or V_cell_raw.shape != (S, P, G):
        raise ValueError("Input array shape mismatch")

    if source_valid_mask is None:
        valid_bool = np.ones((S, P), dtype=bool)
    else:
        vr = np.asarray(source_valid_mask)
        if vr.shape != (S, P):
            raise ValueError(f"source_valid_mask shape must be {(S, P)}, got {vr.shape}")
        if vr.dtype == bool:
            valid_bool = vr.copy()
        else:
            vf = np.asarray(vr, dtype=np.float64)
            if not np.all(np.isfinite(vf)) or not np.all((vf == 0.0) | (vf == 1.0)):
                raise ValueError("source_valid_mask must be strictly binary")
            valid_bool = vf > 0.5

    if int(valid_bool.sum(axis=0).min()) < 2:
        raise ValueError("Every perturbation must have >= 2 valid source contexts")
    if int(valid_bool.sum(axis=1).min()) < 1:
        raise ValueError("Every source context must have >= 1 valid perturbation")
    if not (np.all(np.isfinite(sb_raw)) and np.all(np.isfinite(tb_raw))):
        raise ValueError("Non-finite basal expression values")
    if float(sb_raw.min()) < -1e-6 or float(tb_raw.min()) < -1e-6:
        raise ValueError("Negative basal expression values (< -1e-6) are invalid")
    if not (np.all(np.isfinite(Y_raw[valid_bool])) and np.all(np.isfinite(V_cell_raw[valid_bool]))):
        raise ValueError("Non-finite valid entries in source_Y or source_V_cell")
    if float(V_cell_raw[valid_bool].min()) < 0.0:
        raise ValueError("Negative variance in source_V_cell")

    vb3 = valid_bool[:, :, None]
    valid = valid_bool.astype(np.float64)
    vm3 = valid[:, :, None]

    # NaN-safe mask sanitization BEFORE any arithmetic
    Y = np.where(vb3, Y_raw, 0.0)
    V_cell = np.where(vb3, np.maximum(V_cell_raw, 1e-8), 1.0)
    sb = np.maximum(sb_raw, 0.0)
    tb = np.maximum(tb_raw, 0.0)

    # 1. Shared shift vs perturbation-specific residual decomposition
    m_s = (Y * vm3).sum(axis=1, keepdims=True) / np.maximum(vm3.sum(axis=1, keepdims=True), 1.0)
    R = np.where(vb3, Y - m_s, 0.0)

    # 2. Moderated perturbation-level variance inflation
    if (source_V_block is None) != (source_n_eff_blocks is None):
        raise ValueError("source_V_block and source_n_eff_blocks must either both be provided or both be None")
    if source_v_block_valid is not None and source_V_block is None:
        raise ValueError("source_v_block_valid requires both source_V_block and source_n_eff_blocks")
    if source_V_block is not None and source_n_eff_blocks is not None:
        V_blk_raw = np.asarray(source_V_block, dtype=np.float64)
        n_eff_raw = np.asarray(source_n_eff_blocks, dtype=np.float64)
        if V_blk_raw.shape != (S, P, G) or n_eff_raw.shape != (S, P):
            raise ValueError("source_V_block or source_n_eff_blocks shape mismatch")
        if not (np.all(np.isfinite(V_blk_raw[valid_bool])) and np.all(np.isfinite(n_eff_raw[valid_bool]))):
            raise ValueError("Non-finite valid entries in source_V_block or source_n_eff_blocks")
        if float(V_blk_raw[valid_bool].min()) < 0.0:
            raise ValueError("Negative variance in source_V_block")
        V_blk = np.where(vb3, np.maximum(V_blk_raw, 1e-8), 1.0)
        n_eff = np.where(valid_bool, np.maximum(n_eff_raw, 1.0), 1.0)
        if source_v_block_valid is None:
            vbv = valid.copy()
        else:
            vbv_r = np.asarray(source_v_block_valid)
            if vbv_r.shape != (S, P):
                raise ValueError(f"source_v_block_valid shape must be {(S, P)}, got {vbv_r.shape}")
            if vbv_r.dtype == bool:
                vbv_b = vbv_r.copy()
            else:
                vbv_f = np.asarray(vbv_r, dtype=np.float64)
                if not np.all(np.isfinite(vbv_f)) or not np.all((vbv_f == 0.0) | (vbv_f == 1.0)):
                    raise ValueError("source_v_block_valid must be strictly binary (bool or 0/1)")
                vbv_b = vbv_f > 0.5
            vbv = np.where(valid_bool, vbv_b.astype(np.float64), 0.0)
        df_blk = np.maximum(n_eff - 1.0, 0.0) * vbv
        ratio_sp = np.sum(V_blk, axis=2) / np.maximum(np.sum(V_cell, axis=2), 1e-12)
        phi_sp = 1.0 + (df_blk / (nu0 + df_blk)) * np.maximum(ratio_sp - 1.0, 0.0)
    else:
        ratio_sp = np.ones((S, P), dtype=np.float64)
        phi_sp = np.ones((S, P), dtype=np.float64)
    V_eff = np.where(vb3, np.maximum(V_cell * phi_sp[:, :, None], 1e-8), 1.0)

    # 3. Basal-conditioned nonlinear response transformation + approximate secant variance scaling
    theta, delta = fit_shifted_log1p_params(R, valid, sb)
    R_mult = shifted_log1p_transport(R, sb[:, None, :], tb[None, None, :], delta)
    R_tr = np.where(vb3, (1.0 - theta) * R + theta * R_mult, 0.0)
    eff_gain = np.where(
        np.abs(R) > 1e-6,
        np.clip(np.abs(R_tr / np.where(np.abs(R) > 1e-6, R, 1.0)), 0.0, 2.0),
        1.0,
    )
    V_tr = np.where(vb3, np.maximum(V_eff * (eff_gain ** 2), 1e-8), 1.0)

    # 4. Data-driven precision-weighted consensus & exact Marchenko-Pastur / BGN program basis
    cnt_p = np.maximum(valid.sum(axis=0), 1.0)
    R_eq = (R_tr * vm3).sum(axis=0) / cnt_p[:, None]
    var_tr = (((R_tr - R_eq[None, :, :]) ** 2) * vm3).sum(axis=0) / np.maximum(cnt_p - 1.0, 1.0)[:, None]
    mean_V_tr = (V_tr * vm3).sum(axis=0) / cnt_p[:, None]
    tau2_g = np.maximum((var_tr - mean_V_tr).mean(axis=0), 1e-8)

    w_init = vm3 / (V_tr + tau2_g[None, None, :])
    R_init = (R_tr * w_init).sum(axis=0) / np.maximum(w_init.sum(axis=0), 1e-12)

    _, s_vals, Vt = np.linalg.svd(R_init, full_matrices=False)
    w_all, _, _ = bgn_subspace_overlap_sq(s_vals, P, G)
    r = max(min(int(np.sum(w_all > 1e-4)), len(s_vals)), 1)
    V_r = Vt[:r, :]
    V_r2 = V_r ** 2
    w_r = w_all[:r]

    # 5. Perturbation- and program-level basal compatibility weighting + BGN random-effects EB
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

    # 6. Recombine shared shift and project onto physical expression non-negativity cone
    m_hat = m_s.mean(axis=0)
    Y_hat = np.maximum(m_hat + R_hat, -tb[None, :]).astype(np.float32)

    return ReBaTResult(
        Y_hat=Y_hat,
        theta=float(theta),
        delta=float(delta),
        effective_rank=int(r),
        mean_subspace_overlap_sq=float(np.mean(w_r)),
        mean_phi_overdispersion=float(np.mean(phi_sp[valid_bool])),
        diagnostics={
            "phi_sp_median": float(np.median(phi_sp[valid_bool])),
            "phi_sp_p90": float(np.quantile(phi_sp[valid_bool], 0.90)),
            "ratio_sp_median": float(np.median(ratio_sp[valid_bool])),
            "fallback_rank1": bool(int(np.sum(w_all > 1e-4)) == 0),
        },
    )


def predict_context(fold: Dict[str, Any]) -> np.ndarray:
    """Dictionary-interface wrapper compatible with standard ReBaT `.npz` fold caches."""
    res = rebat_transfer(
        source_Y=fold["source_Y"],
        source_basal=fold["source_basal"],
        target_basal=fold["target_basal"],
        source_V_cell=fold["source_V_cell"],
        source_V_block=fold.get("source_V_block"),
        source_n_eff_blocks=fold.get("source_n_eff_blocks"),
        source_valid_mask=fold.get("source_valid_mask"),
        source_v_block_valid=fold.get("source_v_block_valid"),
    )
    return res.Y_hat
