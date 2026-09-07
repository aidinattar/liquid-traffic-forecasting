"""LSTM health check on the frozen benchmark: does it behave sensibly now that training spans many days
and regimes rather than a single evening, and does K=10 beat K=1 at one step ahead?

Anchors sit on a deterministic stride-10 grid starting at K-1, so the same anchors serve both lag
settings and no window crosses a block boundary. Validation is tracked every epoch on the stride grid;
the best-MAE and best-RMSE checkpoints are then re-evaluated on the full validation set to confirm the
subset agrees with it. Fixed 100 epochs, no early stopping. Final test untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from liquid_traffic.models.lstm import LSTMConfig, LSTMForecaster

FEAT_ST = ["tbs_dl", "tbs_ul", "rb_dl", "rb_ul", "n_msg_dl", "n_msg_ul", "n_rnti"]
TARGET = "tbs_dl"
KMAX = 10
H = 15
STRIDE = 10
CONFIGS = [(10, 1), (10, 5), (10, 15), (1, 1)]   # (K, horizon)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--out", default=Path("reports/tti_lstm_fold_sanity.csv"), type=Path)
    p.add_argument("--curves", default=Path("reports/tti_lstm_fold_sanity_curves.csv"), type=Path)
    return p.parse_args()


def block_windows(z, anchors, K):
    """(len(anchors), K, feats) windows ending at each anchor (within one block)."""
    w = sliding_window_view(z, window_shape=K, axis=0)     # (n-K+1, feats, K)
    return np.ascontiguousarray(w[anchors - (K - 1)].transpose(0, 2, 1))


@torch.no_grad()
def predict(net, X, device, chunk=100000):
    net.eval()
    return np.concatenate([net(torch.from_numpy(X[i:i+chunk]).to(device)).cpu().numpy().ravel()
                           for i in range(0, len(X), chunk)]) if len(X) else np.zeros(0)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(args.manifest)
    dev = man[man.role == "development"][["block_id", "fold", "load"]]
    folds = sorted(dev.fold.unique())
    raw = {int(b): (lambda d: (d[FEAT_ST].to_numpy(np.float64), d[TARGET].to_numpy(np.float64)))(
        pd.read_parquet(args.dir / f"block{int(b):02d}_T{args.T}.parquet")) for b in dev.block_id}

    rows, curves = [], []
    for vfold in folds:
        val_ids = dev[dev.fold == vfold].block_id.tolist()
        tr_ids = dev[dev.fold != vfold].block_id.tolist()
        xs = np.concatenate([raw[b][0] for b in tr_ids]); ya = np.concatenate([raw[b][1] for b in tr_ids])
        x_lo, x_hi = xs.min(0), xs.max(0); x_rng = np.where(x_hi - x_lo < 1e-9, 1.0, x_hi - x_lo)
        y_lo = float(ya.min()); y_rng = float(max(ya.max() - ya.min(), 1e-9))
        scale = lambda b: (((raw[b][0] - x_lo) / x_rng).astype(np.float32),
                           ((raw[b][1] - y_lo) / y_rng).astype(np.float32))
        anc = lambda n, stride: np.arange(KMAX - 1, n - H, stride)   # shared anchors, valid for all K<=KMAX

        for K, h in CONFIGS:
            # training windows on the stride grid
            Xtr, ytr = [], []
            for b in tr_ids:
                z, ys = scale(b); a = anc(len(z), STRIDE)
                Xtr.append(block_windows(z, a, K)); ytr.append(ys[a + h])
            Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr).astype(np.float32)
            # stride val grid for per-epoch tracking
            Xvs, yvs = [], []
            for b in val_ids:
                z, ys = scale(b); a = anc(len(z), STRIDE)
                Xvs.append(block_windows(z, a, K)); yvs.append(ys[a + h])
            Xvs = np.concatenate(Xvs); yvs = np.concatenate(yvs).astype(np.float32)

            model = LSTMForecaster(LSTMConfig(input_dim=len(FEAT_ST), horizon=1, seed=args.seed), device=device)
            net = model.net
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr[:, None])),
                batch_size=128, shuffle=True)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            l1 = nn.L1Loss()
            xvs_t = torch.from_numpy(Xvs).to(device)
            best = {"mae": (1e9, None, 0), "rmse": (1e9, None, 0)}
            for ep in range(100):
                net.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(); l1(net(xb), yb).backward(); opt.step()
                vp = predict(net, Xvs, device)
                vmae = float(np.abs(vp - yvs).mean()); vrmse = float(np.sqrt(((vp - yvs) ** 2).mean()))
                curves.append({"fold": vfold, "K": K, "h": h, "epoch": ep + 1,
                               "val_mae": vmae, "val_rmse_minmax": vrmse})
                if vmae < best["mae"][0]:
                    best["mae"] = (vmae, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep + 1)
                if vrmse < best["rmse"][0]:
                    best["rmse"] = (vrmse, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep + 1)

            # full validation (stride=1), both checkpoints; per-block dispersion
            def full_eval(state):
                net.load_state_dict(state); errs, disps, preds, trues = [], [], [], []
                for b in val_ids:
                    z, ys = scale(b); a = np.arange(KMAX - 1, len(z) - H)
                    p = predict(net, block_windows(z, a, K), device); t = ys[a + h]
                    errs.append((b, float(np.sqrt(((p - t) ** 2).mean()))))
                    disps.append(float(p.std() / max(t.std(), 1e-9)))
                    preds.append(p); trues.append(t)
                P, Tt = np.concatenate(preds), np.concatenate(trues)
                rmse = float(np.sqrt(((P - Tt) ** 2).mean()))
                corr = float(np.corrcoef(P, Tt)[0, 1]) if P.std() > 1e-9 else float("nan")
                return rmse, float(np.mean(disps)), corr, float(np.std([e for _, e in errs]))

            r_mae = full_eval(best["mae"][1]); r_rmse = full_eval(best["rmse"][1])
            rows.append({"fold": vfold, "K": K, "h": h,
                         "best_mae_epoch": best["mae"][2], "best_rmse_epoch": best["rmse"][2],
                         "subset_best_mae": best["mae"][0], "subset_best_rmse": best["rmse"][0],
                         "fullval_rmse_at_bestmae": r_mae[0], "fullval_rmse_at_bestrmse": r_rmse[0],
                         "pred_disp": r_rmse[1], "pred_corr": r_rmse[2], "block_rmse_std": r_rmse[3],
                         "n_train": len(Xtr)})
            print(f"  fold {vfold} K={K} h={h:2}: bestMAE@{best['mae'][2]:>3} bestRMSE@{best['rmse'][2]:>3} "
                  f"| fullval RMSE {r_rmse[0]:.4f} disp {r_rmse[1]:.2f} corr {r_rmse[2]:.2f} "
                  f"| n_train {len(Xtr):,}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            pd.DataFrame(curves).to_csv(args.curves, index=False)

    out = pd.DataFrame(rows)
    print("\n=== K=10 sanity (per fold x h) ===")
    print(out[out.K == 10][["fold", "h", "best_rmse_epoch", "fullval_rmse_at_bestrmse",
                            "pred_disp", "pred_corr"]].to_string(index=False))
    print("\n=== K=1 vs K=10 at h=1 (fullval RMSE at best-RMSE checkpoint) ===")
    piv = out[out.h == 1].pivot_table(index="fold", columns="K", values="fullval_rmse_at_bestrmse")
    if set(piv.columns) >= {1, 10}:
        piv["K10 - K1"] = piv[10] - piv[1]
    print(piv.round(4).to_string())
    print(f"\nwritten {args.out} and {args.curves}")


if __name__ == "__main__":
    main()
