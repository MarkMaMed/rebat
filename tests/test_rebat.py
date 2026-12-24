"""Unit and adversarial tests verifying mathematical invariants and edge cases of ReBaT v1.1."""
from __future__ import annotations

import numpy as np

from rebat.estimator import (
    bgn_right_cosine_sq,
    bgn_subspace_overlap_sq,
    fit_shifted_log1p_params,
    mp_median,
    predict_context,
    rebat_transfer,
    shifted_log1p_transport,
)


def test_mp_median_exact_reference_table():
    ref = [
        (135 / 2000, 0.977454),
        (184 / 2000, 0.969248),
        (222 / 2000, 0.962875),
        (1264 / 2000, 0.784539),
        (1945 / 2000, 0.662854),
        (1.0, 0.652776),
    ]
    for beta, expected in ref:
        got = mp_median(beta)
        assert abs(got - expected) < 1e-5, f"beta={beta}: got {got} != {expected}"


def test_bgn_exact_overlap_and_transpose_symmetry():
    for P, G, exp_cR2 in [(135, 2000, 0.796625), (1264, 2000, 0.768400), (2000, 135, 0.979256), (300, 300, 0.750000)]:
        beta = min(P, G) / max(P, G)
        t = 4.0  # population spike x = 2
        y_spike = np.sqrt((t + 1.0) * (t + beta) / t)
        mu_med = mp_median(beta)
        # Construct singular values with median = sqrt(mu_med) so sigma_mp == 1.0
        n_sv = min(P, G)
        bulk = np.full(n_sv - 1, np.sqrt(mu_med), dtype=np.float64)
        s_vals = np.concatenate([[y_spike], bulk])
        w_sub, cL2, cR2 = bgn_subspace_overlap_sq(s_vals, P, G)
        assert abs(cR2[0] - exp_cR2) < 1e-4, f"{P}x{G}: cR2={cR2[0]} vs {exp_cR2}"
        assert abs(w_sub[0] - cL2[0] * cR2[0]) < 1e-12
        # Transpose symmetry of w_sub = cL2 * cR2
        w_sub_T, cL2_T, cR2_T = bgn_subspace_overlap_sq(s_vals, G, P)
        assert np.allclose(w_sub, w_sub_T, atol=1e-12)
        assert np.allclose(cL2, cR2_T, atol=1e-12)
        assert np.allclose(cR2, cL2_T, atol=1e-12)


def test_shifted_log1p_identity_on_feasible_domain_and_nonnegativity():
    rng = np.random.default_rng(42)
    b = rng.uniform(0.0, 3.0, size=(10, 50))
    R = np.maximum(rng.normal(0.0, 0.4, size=(10, 50)), -b)
    for delta in (0.01, 0.12, 0.70):
        assert np.allclose(shifted_log1p_transport(R, b, b, delta), R, atol=1e-10)
        assert np.allclose(shifted_log1p_transport(-np.abs(R), b, np.zeros_like(b), delta), 0.0, atol=1e-12)
        b_t = rng.uniform(0.0, 3.0, size=(10, 50))
        out_gen = shifted_log1p_transport(R, b, b_t, delta)
        assert np.all(b_t + out_gen >= -1e-12)


def test_missing_source_basal_alignment_invariant_to_missing_source_basal():
    """Verify P0-03 fix: changing basal of an unmeasured source cannot alter LOO fit for masked perts."""
    rng = np.random.default_rng(11)
    S, P, G = 3, 20, 40
    R = rng.normal(0.0, 0.2, size=(S, P, G))
    valid = np.ones((S, P), dtype=np.float64)
    valid[2, :] = 0.0  # Source 2 missing everywhere -> only sources 0 and 1 active
    sb1 = rng.uniform(0.1, 2.0, size=(S, G))
    sb2 = sb1.copy()
    sb2[2, :] = 9.0  # Dramatically alter missing source 2 basal
    t1, d1 = fit_shifted_log1p_params(R, valid, sb1)
    t2, d2 = fit_shifted_log1p_params(R, valid, sb2)
    assert abs(t1 - t2) < 1e-12 and abs(d1 - d2) < 1e-12


def test_adversarial_nan_in_masked_slot_and_square_matrix():
    """Verify P0-02 and P0-05 fixes: NaNs in masked-out slots and exact square P==G succeed cleanly."""
    rng = np.random.default_rng(19)
    for S, P, G in [(2, 80, 120), (3, 100, 100), (3, 150, 100)]:
        sb = rng.uniform(0.0, 2.0, size=(S, G))
        tb = rng.uniform(0.0, 2.0, size=(G,))
        U = rng.normal(0.0, 0.3, size=(P, 5))
        V = rng.normal(0.0, 0.3, size=(5, G))
        latent = U @ V
        Y = np.stack([latent * (1.0 - np.exp(-sb[s]))[None, :] + rng.normal(0.0, 0.05, size=(P, G)) for s in range(S)], axis=0)
        V_cell = np.full((S, P, G), 0.0025)
        V_blk = V_cell * rng.uniform(0.8, 2.0, size=(S, P, G))
        n_eff = np.full((S, P), 4.0)
        valid = np.ones((S, P), dtype=bool)
        if S == 3:
            valid[0, :15] = False
            Y_clean = Y.copy()
            Y_clean[0, :15] = 0.0
            Y_nan = Y.copy()
            Y_nan[0, :15] = np.nan
            V_blk_nan = V_blk.copy()
            V_blk_nan[0, :15] = np.nan
            V_cell_nan = V_cell.copy()
            V_cell_nan[0, :15] = np.nan
            res_clean = rebat_transfer(Y_clean, sb, tb, V_cell, V_blk, n_eff, valid, np.ones((S, P), dtype=bool))
            res_nan = rebat_transfer(Y_nan, sb, tb, V_cell_nan, V_blk_nan, n_eff, valid, np.ones((S, P), dtype=bool))
            assert np.all(np.isfinite(res_nan.Y_hat))
            assert np.allclose(res_clean.Y_hat, res_nan.Y_hat, atol=1e-7)
        else:
            res = rebat_transfer(Y, sb, tb, V_cell, V_blk, n_eff, valid, np.ones((S, P), dtype=bool))
            assert res.Y_hat.shape == (P, G)
            assert np.all(np.isfinite(res.Y_hat))
            assert np.all(res.Y_hat + tb[None, :] >= -1e-5)

    # Reject perturbation with < 2 valid sources
    try:
        bad_valid = np.ones((2, 10), dtype=bool)
        bad_valid[0, 0] = False
        rebat_transfer(np.zeros((2, 10, 20)), np.zeros((2, 20)), np.zeros(20), np.ones((2, 10, 20)), source_valid_mask=bad_valid)
        raise AssertionError("Expected ValueError for perturbation with < 2 valid sources")
    except ValueError:
        pass

    # Reject malformed non-binary / NaN source_v_block_valid (P0-05 parity with frozen train.py)
    for bad_vbv in [np.full((2, 10), 2.0), np.full((2, 10), np.nan), np.full((2, 10), -1.0)]:
        try:
            rebat_transfer(
                np.zeros((2, 10, 20)), np.zeros((2, 20)), np.zeros(20), np.ones((2, 10, 20)),
                source_V_block=np.ones((2, 10, 20)), source_n_eff_blocks=np.full((2, 10), 3.0),
                source_v_block_valid=bad_vbv,
            )
            raise AssertionError("Expected ValueError for malformed source_v_block_valid")
        except ValueError:
            pass


def test_incomplete_optional_block_variance_inputs_rejected():
    """Verify incomplete optional block-variance arguments fail explicitly instead of silently falling back."""
    S, P, G = 2, 10, 20
    Y = np.zeros((S, P, G))
    sb = np.ones((S, G))
    tb = np.ones((G,))
    vc = np.ones((S, P, G)) * 0.01

    # Only source_V_block without source_n_eff_blocks
    try:
        rebat_transfer(Y, sb, tb, vc, source_V_block=vc)
        raise AssertionError("Expected ValueError when source_V_block is passed without source_n_eff_blocks")
    except ValueError:
        pass

    # Only source_n_eff_blocks without source_V_block
    try:
        rebat_transfer(Y, sb, tb, vc, source_n_eff_blocks=np.full((S, P), 3.0))
        raise AssertionError("Expected ValueError when source_n_eff_blocks is passed without source_V_block")
    except ValueError:
        pass

    # source_v_block_valid without block variances
    try:
        rebat_transfer(Y, sb, tb, vc, source_v_block_valid=np.ones((S, P), dtype=bool))
        raise AssertionError("Expected ValueError when source_v_block_valid is passed without block variances")
    except ValueError:
        pass


def test_cli_end_to_end_with_and_without_meta_json(tmp_path):
    """End-to-end CLI regression test covering both --meta-json and default modes."""
    import json
    import subprocess
    import sys

    rng = np.random.default_rng(123)
    S, P, G = 3, 40, 60
    sb = rng.uniform(0.0, 2.5, size=(S, G))
    tb = rng.uniform(0.0, 2.5, size=(G,))
    U = rng.normal(0.0, 0.3, size=(P, 4))
    V = rng.normal(0.0, 0.3, size=(4, G))
    Y = np.stack([U @ V + rng.normal(0.0, 0.05, size=(P, G)) for _ in range(S)], axis=0)
    vc = np.full((S, P, G), 0.002)
    vb = vc * 1.4
    ne = np.full((S, P), 4.0)
    vm = np.ones((S, P), dtype=bool)
    vbv = np.ones((S, P), dtype=bool)

    inp = tmp_path / "fold.npz"
    np.savez(
        inp,
        source_Y=Y,
        source_basal=sb,
        target_basal=tb,
        source_V_cell=vc,
        source_V_block=vb,
        source_n_eff_blocks=ne,
        source_valid_mask=vm,
        source_v_block_valid=vbv,
    )

    ref = rebat_transfer(Y, sb, tb, vc, vb, ne, vm, vbv)

    # Mode 1: with --meta-json
    out1 = tmp_path / "pred1.npy"
    meta1 = tmp_path / "meta1.json"
    proc1 = subprocess.run(
        [sys.executable, "-m", "rebat.cli", "--input", str(inp), "--output", str(out1), "--meta-json", str(meta1)],
        capture_output=True,
        text=True,
        check=True,
    )
    pred1 = np.load(out1)
    assert np.array_equal(pred1, ref.Y_hat)
    m1 = json.loads(meta1.read_text(encoding="utf-8"))
    assert m1["shape"] == [P, G]
    assert abs(m1["mean_subspace_overlap_sq"] - ref.mean_subspace_overlap_sq) < 1e-12
    assert json.loads(proc1.stdout)["mean_subspace_overlap_sq"] == m1["mean_subspace_overlap_sq"]

    # Mode 2: without --meta-json
    out2 = tmp_path / "pred2.npy"
    proc2 = subprocess.run(
        [sys.executable, "-m", "rebat.cli", "--input", str(inp), "--output", str(out2)],
        capture_output=True,
        text=True,
        check=True,
    )
    pred2 = np.load(out2)
    assert np.array_equal(pred2, ref.Y_hat)
    m2 = json.loads(proc2.stdout)
    assert abs(m2["mean_subspace_overlap_sq"] - ref.mean_subspace_overlap_sq) < 1e-12
