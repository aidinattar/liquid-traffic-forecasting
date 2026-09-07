"""Matched recurrence ablation of the selected LSM, on the development folds.

Not a search, and not a hunt for the best feedforward model: the same configuration, stripped only of
its recurrence. Each reservoir seed is scored in both arms on the same out-of-fold objective, so the
paired difference isolates what the recurrent weights contribute. The selected configuration already
has a weak recurrent scale, so the effect is expected to be small; the question is its size and
whether its sign is stable across seeds, horizons and load regimes.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("lsm_opt", str(Path(__file__).with_name("run_tti_lsm_optuna.py")))
lsm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lsm)
LOADS, HORIZONS = lsm.LOADS, lsm.HORIZONS

# Optuna trial #15 (frozen candidate); recurrent_scale is overridden per arm below
P15 = {"reservoir_size": 300, "excitatory_fraction": 0.80, "tau_mem_ms": 15.8061822026324,
       "tau_syn_ms": 61.48279645474029, "recurrent_scale": 0.0538734574736552,
       "input_scale": 13.292406624923984, "threshold": 1.418680412203937,
       "connectivity": 0.0542446806423479}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seeds", nargs="+", default=list(range(10)), type=int)
    p.add_argument("--out", default=Path("reports/tti_lsm_rec_ablation.csv"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dev, blocks = lsm.load(args.dir, args.manifest, args.T)
    r_star = P15["recurrent_scale"]
    print(f"matched recurrence ablation of #15 (r*={r_star:.4f} vs 0) on 3-fold OOF, "
          f"{len(args.seeds)} seeds\n", flush=True)

    rows = []
    for seed in args.seeds:
        Jr, ar, Er, hr = lsm.evaluate({**P15, "recurrent_scale": r_star}, seed, dev, blocks, args.T, stage=2, val_fold=2)
        J0, a0, E0, h0 = lsm.evaluate({**P15, "recurrent_scale": 0.0}, seed, dev, blocks, args.T, stage=2, val_fold=2)
        row = {"seed": seed, "J_rec": Jr, "J_rec0": J0, "dJ": Jr - J0,
               "reject_rec": hr["reject"], "reject_rec0": h0["reject"],
               "spike_rec": hr["spike_prob"], "spike_rec0": h0["spike_prob"],
               "alpha_rec": ar, "alpha_rec0": a0}
        for r in LOADS:
            for h in HORIZONS:
                row[f"d_{r}_{h}"] = Er[(r, h)] - E0[(r, h)]
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"  seed {seed}: J_rec {Jr:.6f}  J_rec0 {J0:.6f}  dJ {Jr - J0:+.6f} "
              f"({'rec helps' if Jr < J0 else 'rec0 better/equal'})", flush=True)

    out = pd.DataFrame(rows)
    d = out.dJ
    print(f"\n=== dJ = J_rec - J_rec0 (negative = recurrence helps), {len(out)} seeds ===")
    print(f"  mean {d.mean():+.6f}  std {d.std():.6f}  rec helps {int((d < 0).sum())}/{len(d)}")
    print(f"  per-seed dJ: {[round(x, 6) for x in d.tolist()]}")
    print("\n=== mean d_(load,h) over seeds (negative = recurrence helps that cell) ===")
    grid = pd.DataFrame({h: [out[f"d_{r}_{h}"].mean() for r in LOADS] for h in HORIZONS}, index=list(LOADS))
    print(grid.round(6).to_string())
    print(f"\n  rejects: rec {int(out.reject_rec.sum())}  rec0 {int(out.reject_rec0.sum())} (must be 0)")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
