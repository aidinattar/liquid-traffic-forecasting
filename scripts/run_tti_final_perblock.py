"""Per-block test errors of the frozen models, needed by the block bootstrap.

The final-test run recorded only aggregates, which cannot be resampled by block. This repeats the same
deterministic computation and keeps every block's error instead. Re-aggregating the result must
reproduce the frozen numbers exactly, which doubles as an integrity check. Nothing is re-tuned.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("ft", str(Path(__file__).with_name("run_tti_final_test.py")))
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)
HORIZONS, LOADS = ft.HORIZONS, ft.LOADS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seeds", nargs="+", default=[0, 1, 2, 3, 4], type=int)
    p.add_argument("--with-lstm", action="store_true")
    p.add_argument("--ablation", default=Path("reports/tti_lsm_rec_ablation.csv"), type=Path)
    p.add_argument("--frozen", default=Path("reports/tti_final_test.csv"), type=Path)
    p.add_argument("--out", default=Path("reports/tti_final_test_perblock.csv"), type=Path)
    return p.parse_args()


def add_err(rows, model, seed, err):
    for (b, h), v in err.items():
        rows.append({"model": model, "seed": seed, "block": b, "h": h, "rmse": v})


def main() -> None:
    args = parse_args()
    dev = ft.load_blocks(args.dir, args.manifest, args.T, "development")
    test = ft.load_blocks(args.dir, args.manifest, args.T, "final_test")
    all_blocks = {**dev, **test}
    dev_ids, test_ids = list(dev), list(test)
    scaler = ft.scaler_of([dev[b] for b in dev_ids])
    x_lo, x_rng, y_lo, y_rng = scaler
    abl = pd.read_csv(args.ablation).set_index("seed")
    print(f"per-block extraction: {len(dev_ids)} dev -> {len(test_ids)} test blocks "
          f"(loads { {r: sum(test[b]['load']==r for b in test_ids) for r in LOADS} })\n", flush=True)

    rows = []
    # persistence (deterministic)
    errp = {}
    for h in HORIZONS:
        for b in test_ids:
            d = test[b]; a = d["anchors"]
            pred = (d["y"][a] - y_lo) / y_rng; true = (d["y"][a + h] - y_lo) / y_rng
            errp[(b, h)] = float(np.sqrt(((pred - true) ** 2).mean()))
    add_err(rows, "persistence", -1, errp)
    # Ridge K=10 (deterministic; dev-OOF alpha)
    ra = ft.ridge_window_alpha_oof(dev_ids, dev)
    add_err(rows, "ridge_k10", -1, ft.ridge_window_eval(dev_ids, test_ids, all_blocks, ra))
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("persistence + ridge_k10 done", flush=True)

    for seed in args.seeds:
        errE, _ = ft.reservoir_eval(ft.make_esn_statefn(seed), dev_ids, test_ids, all_blocks, ft.ESN_ALPHA)
        add_err(rows, "ESN", seed, errE)
        for model_name, rec, acol in (("LSM", ft.P15["recurrent_scale"], "alpha_rec"),
                                      ("LSM_rec0", 0.0, "alpha_rec0")):
            errL, _ = ft.reservoir_eval(ft.make_lsm_statefn({**ft.P15, "recurrent_scale": rec}, seed, args.T),
                                        dev_ids, test_ids, all_blocks, float(abl.loc[seed, acol]))
            add_err(rows, model_name, seed, errL)
        if args.with_lstm:
            errT, _ = ft.lstm_eval(dev_ids, test_ids, all_blocks, seed, scaler)
            add_err(rows, "LSTM", seed, errT)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"  seed {seed} done", flush=True)

    # ---- integrity: seed-mean per-block -> R_macro must match the frozen aggregate ----
    df = pd.DataFrame(rows)
    frozen = pd.read_csv(args.frozen)
    print("\n=== integrity check: reconstructed R_macro vs frozen ===")
    for m in df.model.unique():
        sub = df[df.model == m]
        # per (block,h) seed-mean, then R_h = mean over blocks, R_macro = mean over h
        bm = sub.groupby(["block", "h"]).rmse.mean().reset_index()
        Rh = bm.groupby("h").rmse.mean()
        Rmacro = float(Rh.mean())
        fz = frozen[frozen.model == m].R_macro.mean()
        ok = "OK" if abs(Rmacro - fz) < 1e-6 else f"MISMATCH ({Rmacro-fz:+.2e})"
        print(f"  {m:12} reconstructed {Rmacro:.6f}  frozen {fz:.6f}  {ok}")
    print(f"\nwritten {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
