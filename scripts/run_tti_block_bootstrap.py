"""Paired bootstrap over the held-out blocks, on the frozen per-block errors. No models are run.

The block is the resampling unit and a block's horizons stay together. The statistic is the paired
per-block difference, so the large between-block variance cancels and what remains is how stable a
ranking is to which blocks were drawn.

With eleven blocks drawn from four capture dates this is a descriptive sensitivity analysis, not a
population-level confidence interval: blocks from the same date are not independent. The date-level
aggregation in reports/tti_final_test_results.md is the more conservative reading.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 15)
PAIRS = [("ESN", "ridge_k10"), ("LSM", "ridge_k10"), ("LSM", "ESN"),
         ("LSM", "LSM_rec0"), ("LSTM", "ridge_k10")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--perblock", default=Path("reports/tti_final_test_perblock.csv"), type=Path)
    p.add_argument("--reps", default=10000, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--out", default=Path("reports/tti_block_bootstrap.csv"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.perblock)
    # seed-mean per (model, block, h)
    bm = df.groupby(["model", "block", "h"]).rmse.mean().reset_index()
    blocks = sorted(bm.block.unique())
    nb = len(blocks)
    models = set(bm.model)
    # e_macro[model][block] and e_h[model][block, h]
    emac, eh = {}, {}
    for m in models:
        sub = bm[bm.model == m]
        piv = sub.pivot(index="block", columns="h", values="rmse").reindex(blocks)
        eh[m] = piv
        emac[m] = piv.mean(axis=1).to_numpy()          # mean over horizons, per block

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, nb, size=(args.reps, nb))     # bootstrap block indices (paired across models)

    rows = []
    print(f"paired block bootstrap: {nb} test blocks, {args.reps} reps\n", flush=True)
    print(f"{'comparison':22} {'ΔR_macro':>11} {'95% CI':>26} {'P(A<B)':>8}")
    for A, B in PAIRS:
        if A not in models or B not in models:
            continue
        d = emac[A] - emac[B]                           # per-block paired difference (macro)
        point = float(d.mean())
        boot = d[idx].mean(axis=1)                       # reps
        lo, hi = np.percentile(boot, [2.5, 97.5])
        pbetter = float((boot < 0).mean())
        rows.append({"comparison": f"{A}-{B}", "horizon": "macro", "point": point,
                     "ci_lo": lo, "ci_hi": hi, "p_A_lower": pbetter})
        print(f"{A+' - '+B:22} {point:+.6e}  [{lo:+.6e}, {hi:+.6e}]  {pbetter:6.3f}")

    # per-horizon detail for the recurrence ablation (the horizon-increasing signature)
    print(f"\n--- LSM - LSM_rec0, per horizon ---")
    if "LSM" in models and "LSM_rec0" in models:
        for h in HORIZONS:
            d = (eh["LSM"][h] - eh["LSM_rec0"][h]).to_numpy()
            point = float(d.mean()); boot = d[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5]); pb = float((boot < 0).mean())
            rows.append({"comparison": "LSM-LSM_rec0", "horizon": h, "point": point,
                         "ci_lo": lo, "ci_hi": hi, "p_A_lower": pb})
            print(f"  h={h:2}: Δ {point:+.6e}  95% CI [{lo:+.6e}, {hi:+.6e}]  P(rec<rec0) {pb:.3f}")

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwritten {args.out}")
    print("\nReading: CI excluding 0 => the gap is stable to which blocks were drawn; CI spanning 0 =>"
          "\nthe two models are one cluster at test-block resolution (11 blocks). P(A<B) ~ one-sided.")


if __name__ == "__main__":
    main()
