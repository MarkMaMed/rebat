"""Command-line interface for ReBaT cross-context perturbation transfer."""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from .estimator import rebat_transfer


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="rebat-predict",
        description="Predict target-context mean transcriptional perturbation responses from a ReBaT .npz input file.",
    )
    parser.add_argument("--input", required=True, type=pathlib.Path, help="Input .npz file with source_Y, source_basal, target_basal, source_V_cell, etc.")
    parser.add_argument("--output", required=True, type=pathlib.Path, help="Output .npy path for predicted (P, G) response matrix.")
    parser.add_argument("--meta-json", type=pathlib.Path, default=None, help="Optional JSON file for diagnostics (theta, delta, rank, runtime).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    z = np.load(args.input, allow_pickle=False)
    fold = {k: z[k] for k in z.files}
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
    dt = time.perf_counter() - t0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, res.Y_hat)
    meta = {
        "shape": list(res.Y_hat.shape),
        "theta": res.theta,
        "delta": res.delta,
        "effective_rank": res.effective_rank,
        "mean_subspace_overlap_sq": res.mean_subspace_overlap_sq,
        "mean_phi_overdispersion": res.mean_phi_overdispersion,
        "runtime_seconds": dt,
    }
    if args.meta_json is not None:
        args.meta_json.parent.mkdir(parents=True, exist_ok=True)
        args.meta_json.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
