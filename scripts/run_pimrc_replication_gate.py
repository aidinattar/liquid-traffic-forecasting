"""Minimal one-step gate for the PIMRC-2018 LSTM reconstruction: does K=10 beat K=1?

The published figures show that more past observations help. If no candidate reproduces even that
qualitative ordering, the reconstruction is still wrong and there is no point spending compute on the
full ladder.

Both checkpoints are recorded and never mixed: the paper's own protocol (fixed 100 epochs) and the
fair best-validation one. Errors are given both as NRMSE = RMSE/mean in original units and as RMSE in
the training MinMax space, so that no normaliser is chosen to make a figure agree. Development blocks
only. Needs the TensorFlow environment, not the torch one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liquid_traffic.models.lstm_keras import build_model, candidate  # noqa: E402

FEAT_ST = ["tbs_dl", "tbs_ul", "rb_dl", "rb_ul", "n_msg_dl", "n_msg_ul", "n_rnti"]
DL_IDX = FEAT_ST.index("tbs_dl")
KMAX = 10
HORIZON = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--seeds", nargs="+", default=None, type=int, help="multi-seed; overrides --seed")
    p.add_argument("--epochs", default=100, type=int)
    p.add_argument("--batch", default=128, type=int)
    p.add_argument("--val-fold", default=2, type=int)
    p.add_argument("--stride", default=10, type=int, help="anchor stride; 1 = full sliding window")
    p.add_argument("--candidates", nargs="+", default=["A", "B", "C"])
    p.add_argument("--lags", nargs="+", default=[1, 10], type=int)
    p.add_argument("--max-train", default=0, type=int, help="0 = all stride anchors; else subsample budget")
    p.add_argument("--out", default=Path("reports/pimrc_replication_gate.csv"), type=Path)
    p.add_argument("--curves", default=Path("reports/pimrc_replication_gate_curves.csv"), type=Path)
    return p.parse_args()


def load_blocks(dirp, manifest, T):
    man = pd.read_csv(manifest)
    dev = man[man.role == "development"][["block_id", "fold"]]
    blocks = {}
    for b in dev.block_id:
        df = pd.read_parquet(dirp / f"block{int(b):02d}_T{T}.parquet")
        blocks[int(b)] = {"x": df[FEAT_ST].to_numpy(np.float64),
                          "fold": int(dev[dev.block_id == b].fold.iloc[0])}
    return blocks


def windows(z, base, K):
    return np.stack([z[i - K + 1:i + 1] for i in base]).astype(np.float32)


def main() -> None:
    import tensorflow as tf
    args = parse_args()
    blocks = load_blocks(args.dir, args.manifest, args.T)
    tr_ids = [b for b in blocks if blocks[b]["fold"] != args.val_fold]
    va_ids = [b for b in blocks if blocks[b]["fold"] == args.val_fold]

    # MinMax fit on TRAIN blocks only (per-feature), no clipping
    xs = np.concatenate([blocks[b]["x"] for b in tr_ids])
    x_lo, x_hi = xs.min(0), xs.max(0)
    x_rng = np.where(x_hi - x_lo < 1e-9, 1.0, x_hi - x_lo)
    y_lo, y_rng = x_lo.copy(), x_rng.copy()          # targets are S(T) components, same scaler

    def scaled(b):
        return ((blocks[b]["x"] - x_lo) / x_rng).astype(np.float32)

    def anchors(n):
        # shared anchor set valid for K=KMAX (start at KMAX-1); reused for every K so K=1 and K=10
        # predict the SAME target timesteps base+HORIZON
        return np.arange(KMAX - 1, n - HORIZON, args.stride)

    seeds = args.seeds if args.seeds else [args.seed]
    rows, curves = [], []
    for name in args.candidates:
        for K in args.lags:
            # build windows/targets ONCE per (name,K); seed-independent (data is deterministic)
            Xtr, Ytr_vec, Xva, Yva_vec = [], [], [], []
            for b in tr_ids:
                z = scaled(b); base = anchors(len(z))
                Xtr.append(windows(z, base, K)); Ytr_vec.append(z[base + HORIZON])
            for b in va_ids:
                z = scaled(b); base = anchors(len(z))
                Xva.append(windows(z, base, K)); Yva_vec.append(z[base + HORIZON])
            Xtr = np.concatenate(Xtr); Ytr_vec = np.concatenate(Ytr_vec)
            Xva = np.concatenate(Xva); Yva_vec = np.concatenate(Yva_vec)
            vector = (name == "B")
            Ytr = Ytr_vec if vector else Ytr_vec[:, DL_IDX:DL_IDX + 1]
            Yva = Yva_vec if vector else Yva_vec[:, DL_IDX:DL_IDX + 1]

            def metrics(pred):
                pd_mm = pred[:, DL_IDX] if vector else pred[:, 0]
                td_mm = Yva_vec[:, DL_IDX]
                rmse_mm = float(np.sqrt(((pd_mm - td_mm) ** 2).mean()))
                pd_o = pd_mm * y_rng[DL_IDX] + y_lo[DL_IDX]
                td_o = td_mm * y_rng[DL_IDX] + y_lo[DL_IDX]
                rmse_mean = float(np.sqrt(((pd_o - td_o) ** 2).mean()) / abs(td_o.mean()))
                out = {"dl_rmse_minmax": rmse_mm, "dl_nrmse_eq2_mean": rmse_mean}
                if vector:
                    out["vec_rmse_minmax"] = float(np.sqrt(((pred - Yva_vec) ** 2).mean()))
                return out

            for seed in seeds:
                cfg = candidate(name, input_dim=len(FEAT_ST), seed=seed)
                cfg = type(cfg)(**{**cfg.__dict__, "timesteps": K})
                model = build_model(cfg)   # clear_session + set_random_seed(seed) inside
                best_mae = {"loss": np.inf, "w": None, "ep": 0}
                best_rmse = {"loss": np.inf, "w": None, "ep": 0}
                for ep in range(args.epochs):
                    model.fit(Xtr, Ytr, batch_size=args.batch, epochs=1, shuffle=True, verbose=0)
                    vpred = model.predict(Xva, verbose=0)
                    va_mae = float(np.abs(vpred - Yva).mean())
                    pdl = vpred[:, DL_IDX] if vector else vpred[:, 0]
                    va_rmse = float(np.sqrt(((pdl - Yva_vec[:, DL_IDX]) ** 2).mean()))  # DL RMSE-MinMax = gate metric
                    curves.append({"candidate": name, "K": K, "seed": seed, "epoch": ep + 1,
                                   "val_mae": va_mae, "val_rmse_dl": va_rmse})
                    if va_mae < best_mae["loss"]:
                        best_mae = {"loss": va_mae, "w": model.get_weights(), "ep": ep + 1}
                    if va_rmse < best_rmse["loss"]:
                        best_rmse = {"loss": va_rmse, "w": model.get_weights(), "ep": ep + 1}
                pred100 = model.predict(Xva, verbose=0)           # epoch-100 (diagnostic)
                model.set_weights(best_rmse["w"]); pred_br = model.predict(Xva, verbose=0)  # PRIMARY
                model.set_weights(best_mae["w"]); pred_bm = model.predict(Xva, verbose=0)   # diagnostic
                rows.append({"candidate": name, "K": K, "seed": seed, "n_train": len(Xtr),
                             "n_params": model.count_params(),
                             "best_rmse_epoch": best_rmse["ep"], "best_mae_epoch": best_mae["ep"],
                             **{f"bestrmse_{k}": v for k, v in metrics(pred_br).items()},
                             **{f"bestmae_{k}": v for k, v in metrics(pred_bm).items()},
                             **{f"epoch100_{k}": v for k, v in metrics(pred100).items()}})
                pd.DataFrame(rows).to_csv(args.out, index=False)
                pd.DataFrame(curves).to_csv(args.curves, index=False)
                r = rows[-1]
                print(f"  {name} K={K:2} seed {seed}: bestRMSE {r['bestrmse_dl_rmse_minmax']:.5f} "
                      f"(@ep{r['best_rmse_epoch']}) | bestMAE-ckpt {r['bestmae_dl_rmse_minmax']:.5f} "
                      f"(@ep{r['best_mae_epoch']}) | epoch100 {r['epoch100_dl_rmse_minmax']:.5f}", flush=True)

    out = pd.DataFrame(rows)
    print("\n=== GATE: per-seed Delta = RMSE(K10) - RMSE(K1) at BEST-VAL-RMSE (DL, MinMax) ===")
    for name in args.candidates:
        sub = out[out.candidate == name]
        piv = sub.pivot_table(index="seed", columns="K", values="bestrmse_dl_rmse_minmax")
        if {1, 10} <= set(piv.columns):
            d = (piv[10] - piv[1])
            print(f"  {name}: mean {d.mean():+.6f}  std {d.std():.6f}  K10<K1 {int((d<0).sum())}/{len(d)}")
            print(f"     per-seed Delta: {[round(x,6) for x in d.tolist()]}")
            print(f"     K1 bestRMSE: {[round(x,5) for x in piv[1].tolist()]}")
            print(f"     K10 bestRMSE: {[round(x,5) for x in piv[10].tolist()]}")
    print("\n=== diagnostics (NOT used for the gate decision) ===")
    for name in args.candidates:
        sub = out[out.candidate == name]
        for tag, col in (("bestMAE-ckpt", "bestmae_dl_rmse_minmax"), ("epoch100", "epoch100_dl_rmse_minmax")):
            piv = sub.pivot_table(index="seed", columns="K", values=col)
            if {1, 10} <= set(piv.columns):
                d = (piv[10] - piv[1])
                print(f"  {name} {tag:14}: mean Delta {d.mean():+.6f}  K10<K1 {int((d<0).sum())}/{len(d)}")
        be = sub.pivot_table(index="seed", columns="K", values="best_rmse_epoch")
        if {1, 10} <= set(be.columns):
            print(f"  {name} best_rmse_epoch: K1 {be[1].tolist()} | K10 {be[10].tolist()}")
    print(f"\nwritten {args.out} and {args.curves}")


if __name__ == "__main__":
    main()
