"""Optuna search for the ESN on the frozen multi-block benchmark. The cheap reservoir goes first and
sets up the machinery the LSM search reuses.

The objective is computed out-of-fold over the three development folds: per-block RMSE in the MinMax
space of the target, averaged within each load regime and then across regimes and the horizons
{1, 5, 15}. Lower is better.

Input and target scalers are fit on the training-fold blocks only and applied unchanged. Per-block
standardisation is deliberately avoided: it would use a validation block's own whole-hour statistics,
which include observations later than the forecast being made. The price is that reservoir states
become fold-specific, so the reservoir is simulated once per fold.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge

from liquid_traffic.models.esn import EchoStateNetwork, EsnConfig

FEAT_ST = ["tbs_dl", "tbs_ul", "rb_dl", "rb_ul", "n_msg_dl", "n_msg_ul", "n_rnti"]
TARGET = "tbs_dl"
HORIZONS = (1, 5, 15)
H = 15
STRIDE = 10
WASHOUT = 100
LOADS = ("low", "medium", "high")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--trials", default=8, type=int)
    p.add_argument("--out", default=Path("reports/tti_esn_optuna.csv"), type=Path)
    return p.parse_args()


def load(dirp, manifest, T):
    man = pd.read_csv(manifest)
    dev = man[man.role == "development"][["block_id", "fold", "load"]]
    blocks = {}
    for b in dev.block_id:
        df = pd.read_parquet(dirp / f"block{int(b):02d}_T{T}.parquet")
        x = df[FEAT_ST].to_numpy(np.float64)              # RAW inputs; scaled per fold below
        y = df[TARGET].to_numpy(np.float64)
        anchors = np.arange(WASHOUT, len(y) - H, STRIDE)
        blocks[int(b)] = {"x": x, "y": y, "anchors": anchors,
                          "fold": int(dev[dev.block_id == b].fold.iloc[0]),
                          "load": dev[dev.block_id == b].load.iloc[0]}
    return dev, blocks


ALPHA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def evaluate(params, seed, dev, blocks, verify=False):
    """Reservoir simulated once per fold-context (expensive); the readout alpha is then swept over a
    cheap internal grid on the SAME states and the best-on-OOF-development alpha is returned -- so
    Optuna never spends a costly reservoir sim just to try a different alpha."""
    esn = EchoStateNetwork(EsnConfig(
        input_dim=len(FEAT_ST), reservoir_size=params["reservoir_size"],
        spectral_radius=params["spectral_radius"], leak_rate=params["leak_rate"],
        sparsity=params["sparsity"], input_scale=params["input_scale"], seed=seed))
    folds = sorted(dev.fold.unique())
    per = {a: {} for a in ALPHA_GRID}   # alpha -> {(load,h): [block RMSE]}
    for vf in folds:
        tr_ids = [b for b in blocks if blocks[b]["fold"] != vf]
        va_ids = [b for b in blocks if blocks[b]["fold"] == vf]
        # MinMax fit on the training-fold blocks only, inputs and target, applied unchanged and unclipped
        xs = np.concatenate([blocks[b]["x"] for b in tr_ids])
        x_lo, x_hi = xs.min(0), xs.max(0); x_rng = np.where(x_hi - x_lo < 1e-9, 1.0, x_hi - x_lo)
        ytr_all = np.concatenate([blocks[b]["y"] for b in tr_ids])
        y_lo = float(ytr_all.min()); y_rng = float(max(ytr_all.max() - ytr_all.min(), 1e-9))
        if verify:
            print(f"    [verify] fold {vf}: scaler fit on {len(tr_ids)} TRAIN blocks {sorted(tr_ids)}; "
                  f"scoring {len(va_ids)} VAL blocks {sorted(va_ids)}; val ids in scaler fit: "
                  f"{sorted(set(va_ids) & set(tr_ids))} (must be empty)", flush=True)
        S = {b: esn.run((blocks[b]["x"] - x_lo) / x_rng)[blocks[b]["anchors"]].astype(np.float32)
             for b in tr_ids + va_ids}
        Xtr = np.concatenate([S[b] for b in tr_ids])
        for h in HORIZONS:
            ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in tr_ids])
            for a in ALPHA_GRID:
                w = Ridge(alpha=a).fit(Xtr, ytr)
                for b in va_ids:
                    d = blocks[b]
                    true = (d["y"][d["anchors"] + h] - y_lo) / y_rng
                    e = float(np.sqrt(((w.predict(S[b]) - true) ** 2).mean()))
                    per[a].setdefault((d["load"], h), []).append(e)
        del S, Xtr; gc.collect()
    # pick the alpha minimizing the official J on development
    best = None
    for a in ALPHA_GRID:
        E = {(r, h): float(np.mean(per[a][(r, h)])) for r in LOADS for h in HORIZONS}
        J = float(np.mean([np.mean([E[(r, h)] for h in HORIZONS]) for r in LOADS]))
        if best is None or J < best[0]:
            best = (J, a, E)
    return best  # (J, alpha, E)


def main() -> None:
    args = parse_args()
    dev, blocks = load(args.dir, args.manifest, args.T)
    print(f"{len(blocks)} dev blocks | folds {sorted(dev.fold.unique())} | "
          f"anchors/block ~{len(next(iter(blocks.values()))['anchors']):,}", flush=True)

    rows = []

    def objective(trial):
        params = {
            "reservoir_size": trial.suggest_categorical("reservoir_size", [200, 300, 500]),
            "spectral_radius": trial.suggest_float("spectral_radius", 0.1, 1.5),
            "leak_rate": trial.suggest_float("leak_rate", 0.05, 1.0),
            "sparsity": trial.suggest_float("sparsity", 0.02, 0.3),
            "input_scale": trial.suggest_float("input_scale", 0.1, 2.0, log=True),
        }
        J, alpha, E = evaluate(params, args.seed, dev, blocks, verify=(trial.number == 0))
        row = {"trial": trial.number, "J": J, "ridge_alpha": alpha, **params,
               **{f"E_{r}_{h}": E[(r, h)] for r in LOADS for h in HORIZONS}}
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"  trial {trial.number:3}  J {J:.5f}  size {params['reservoir_size']} "
              f"sr {params['spectral_radius']:.2f} leak {params['leak_rate']:.2f} "
              f"is {params['input_scale']:.2f} a* {alpha:.2g}", flush=True)
        return J

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.trials)

    out = pd.DataFrame(rows).sort_values("J").reset_index(drop=True)
    out.to_csv(args.out, index=False)
    print(f"\n=== best trial: J {study.best_value:.5f} ===")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")
    print("\n=== top 5 ===")
    print(out.head(5)[["trial", "J", "reservoir_size", "spectral_radius", "leak_rate",
                       "sparsity", "input_scale", "ridge_alpha"]].round(4).to_string(index=False))
    print("\n=== best trial per-load/horizon E_(r,h) ===")
    b = out.iloc[0]
    print(pd.DataFrame({h: [b[f"E_{r}_{h}"] for r in LOADS] for h in HORIZONS},
                       index=list(LOADS)).round(5).to_string())
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
