"""Stage 2: re-rank the Stage-1 top-K LSM configs (+ the baseline) on the FULL 3-fold OOF objective.

Stage 1 scored on fold 2 only, to generate candidates cheaply. The winner is decided here on the
official J (out-of-fold over all 3 development folds), so the ranking is on the frozen objective, not
the proxy. Reuses run_tti_lsm_optuna.evaluate (stage=2) unchanged, so scaler/leakage/health/current_gain
discipline is identical. No test data touched.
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

PARAM_KEYS = ["reservoir_size", "excitatory_fraction", "tau_mem_ms", "tau_syn_ms",
              "recurrent_scale", "input_scale", "threshold", "connectivity"]
LOADS, HORIZONS = lsm.LOADS, lsm.HORIZONS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--stage1", default=Path("reports/tti_lsm_optuna_stage1.csv"), type=Path)
    p.add_argument("--topk", default=8, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--out", default=Path("reports/tti_lsm_rerank_3fold.csv"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    s1 = pd.read_csv(args.stage1)
    valid = s1[s1.reject == False].sort_values("J")
    # baseline (trial 0) always included, then the best distinct top-K valid trials
    chosen = pd.concat([s1[s1.trial == 0], valid]).drop_duplicates("trial")
    chosen = pd.concat([s1[s1.trial == 0], valid.head(args.topk)]).drop_duplicates("trial").reset_index(drop=True)

    dev, blocks = lsm.load(args.dir, args.manifest, args.T)
    print(f"re-ranking {len(chosen)} configs (incl. baseline trial 0) on FULL 3-fold OOF\n", flush=True)

    rows = []
    for r in chosen.itertuples():
        params = {k: (int(getattr(r, k)) if k == "reservoir_size" else float(getattr(r, k))) for k in PARAM_KEYS}
        J, alpha, E, health = lsm.evaluate(params, args.seed, dev, blocks, args.T, stage=2, val_fold=2)
        rows.append({"stage1_trial": int(r.trial), "J_3fold": J, "ridge_alpha": alpha,
                     "reject": health["reject"], **params,
                     **{f"E_{ld}_{h}": E[(ld, h)] for ld in LOADS for h in HORIZONS}})
        pd.DataFrame(rows).to_csv(args.out, index=False)
        tag = "BASELINE" if r.trial == 0 else f"s1#{int(r.trial)}"
        print(f"  {tag:9}  J_3fold {J:.5f}  N{params['reservoir_size']} fE{params['excitatory_fraction']} "
              f"tm{params['tau_mem_ms']:.0f} ts{params['tau_syn_ms']:.0f} rec{params['recurrent_scale']:.2f} "
              f"is{params['input_scale']:.2f} a*{alpha:.2g}", flush=True)

    out = pd.DataFrame(rows).sort_values("J_3fold").reset_index(drop=True)
    out.to_csv(args.out, index=False)
    base = out[out.stage1_trial == 0].J_3fold.iloc[0]
    print(f"\n=== Stage-2 3-fold ranking (baseline J_3fold={base:.5f}) ===")
    print(out[["stage1_trial", "J_3fold", "reservoir_size", "excitatory_fraction", "tau_mem_ms",
               "tau_syn_ms", "recurrent_scale", "input_scale", "ridge_alpha"]].round(4).to_string(index=False))
    win = out.iloc[0]
    print(f"\nwinner: stage1 trial {int(win.stage1_trial)}  J_3fold {win.J_3fold:.5f} "
          f"({'beats' if win.J_3fold < base else 'ties/loses to'} baseline {base:.5f})")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
