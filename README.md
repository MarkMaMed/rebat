# ReBaT: Reliability- and Basal-Aware Transfer of Transcriptional Perturbation Responses

`rebat` (package `v1.0.0`, implementing frozen estimator `rebat-v1.1`, SHA-256 `028707b8...`, audited under SAP/evaluator `v1.10`) is a lightweight, closed-form, CPU-only Python package for zero-shot transfer of perturbation-specific mean transcriptional responses across unseen cellular contexts (cell lines, primary human immune cell types, and immune microenvironments), requiring only source perturbation mean/variance summaries and the target context's unperturbed basal expression profile.

## Method Summary

Given source-context $\log(1+\mathrm{CP10k})$ perturbation response profiles $Y_{spg}$, matched-block cell variances $V^{\text{cell}}_{spg}$, optional replicate/donor/guide-block variances $V^{\text{block}}_{spg}$ and effective block counts $n^{\text{eff}}_{sp}$, source basal profiles $b_{sg}$, and an unseen target context's unperturbed basal profile $b_{tg}$:

1. **Shared-shift decomposition**: Separates each source into its context-wide perturbation shift $m_{sg}$ and perturbation-specific centered residual $R_{spg} = Y_{spg} - m_{sg}$.
2. **Moderated block overdispersion variance**: Estimates perturbation-level replicate/donor/guide overdispersion $\phi_{sp} \ge 1$ ($\nu_0 = 4$) via empirical-Bayes shrinkage toward the independent-cell floor $V^{\text{eff}}_{spg} = \max(\phi_{sp} V^{\text{cell}}_{spg}, 10^{-8})$.
3. **Shifted log-domain basal transport**: Transports each source response to target basal expression $b_{tg}$ via exact identity-preserving shifted-count fold-change $\mu^+_{tpg} = \max(\mu_{tg} + (\mu^+_{spg} - \mu_{sg})(\mu_{tg} + \delta)/(\mu_{sg} + \delta), 0)$ (capped at $\pm 2|R_{spg}|$), blending additive and multiplicative regimes with $(\theta, \delta)$ fitted strictly via per-source-before-averaging masked source leave-one-out regression and propagating variance via the approximate secant gain $g_{spg} = \operatorname{clip}(|R^{\text{tr}}_{spg}/R_{spg}|, 0, 2)$ (or $1$ when $|R_{spg}| \le 10^{-6}$), $V^{\text{tr}}_{spg} = \max(V^{\text{eff}}_{spg} g_{spg}^2, 10^{-8})$.
4. **Marchenko–Pastur / BGN spectral program basis**: Extracts shared biological programs via SVD of the precision-weighted transported consensus, selects supercritical modes above the Marchenko–Pastur bulk edge $y_+ = 1 + \sqrt{\beta}$ (with rank-1 fallback if no mode exceeds the threshold), and applies exact Benaych-Georges–Nadakuditi (2012) / Gavish–Donoho (2017) rank-1 squared subspace overlap weighting $w_k = c_{L,k}^2 c_{R,k}^2$.
5. **Basal-compatibility random-effects empirical Bayes**: Aggregates transported source program scores with precision and perturbation/program basal compatibility weights, applies BGN-attenuated 1D random-effects shrinkage, and projects the reconstructed response onto the physical non-negativity floor $b_{tg} + \widehat{Y}_{tpg} \ge 0$.

## Installation

```bash
pip install -e .
```

## Quick Start (Python API)

```python
import numpy as np
from rebat import rebat_transfer

result = rebat_transfer(
    source_Y=source_Y,             # (S, P, G) log1p-CP10k mean perturbation deltas
    source_basal=source_basal,     # (S, G) unperturbed control basal means
    target_basal=target_basal,     # (G,) unseen target unperturbed basal means
    source_V_cell=source_V_cell,   # (S, P, G) matched-block independent-cell variances
    source_V_block=source_V_block, # (S, P, G) optional replicate/donor/guide block variances
    source_n_eff_blocks=n_eff,     # (S, P) optional effective block counts (paired with source_V_block)
)
Y_hat = result.Y_hat               # (P, G) predicted target mean responses
```

## Command-Line Usage & Bundled Synthetic Test Archive

A small self-contained synthetic test fold (`examples/synthetic_fold_demo.npz`) is bundled for end-to-end verification:

```bash
rebat-predict --input examples/synthetic_fold_demo.npz --output pred.npy --meta-json meta.json
```

## Testing

```bash
pytest -q
```

## Versioning & Reproducibility

- **Package version**: `rebat 1.0.0` (MIT license)
- **Frozen estimator**: `rebat-v1.1` (`train_rebat_v1_1.py`, SHA-256 `028707b8...`; bitwise identical to `rebat.estimator.rebat_transfer`)
- **Locked evaluation harness & SAP**: `v1.10` (`evaluate_locked_v1_10.py`, `SAP_v1.10.md`)
