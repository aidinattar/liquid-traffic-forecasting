#!/usr/bin/env python
"""Forecast curves of the frozen models on a held-out block: measured downlink traffic against each
model's prediction, one and fifteen steps ahead.

The models are taken from run_tti_final_test unchanged, so the figure shows the evaluated models
rather than refitted ones. For a readable curve the fitted readout is applied at every bin instead of
only at the stride-10 anchors used for scoring. Predictions are cached, so redrawing a different zoom
or block is free; the LSTM is optional because its two-phase retraining is slow.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

_spec = importlib.util.spec_from_file_location("ft", str(Path(__file__).with_name("run_tti_final_test.py")))
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

ORDER = ["truth", "persistence", "ridge_k10", "ESN", "LSTM", "LSM_rec0", "LSM"]
COLORS = {"truth": "#52514e", "persistence": "#b0a9a0", "ridge_k10": "#eda100", "ESN": "#1baf7a",
          "LSTM": "#e34948", "LSM_rec0": "#9a6bd0", "LSM": "#2a78d6"}
LABELS = {"truth": "truth", "persistence": "persistence  y(t)", "ridge_k10": "ridge (K=10 window)",
          "ESN": "ESN", "LSTM": "LSTM (fair)", "LSM_rec0": "LSM  rec=0", "LSM": "LSM  (#15)"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--block", default=4, type=int, help="final_test block id to plot")
    p.add_argument("--start", default=180000, type=int, help="first bin of the plotted span")
    p.add_argument("--span", default=2000, type=int, help="bins shown (2000 = 20 s at T=10)")
    p.add_argument("--horizons", nargs="+", default=[1, 15], type=int)
    p.add_argument("--with-lstm", action="store_true")
    p.add_argument("--layout", choices=["overlay", "grid"], default="grid")
    p.add_argument("--refresh", action="store_true", help="recompute predictions even if a cache exists")
    p.add_argument("--ablation", default=Path("reports/tti_lsm_rec_ablation.csv"), type=Path)
    p.add_argument("--out", default=Path("reports/figures/tti_final_forecast.png"), type=Path)
    return p.parse_args()


def dense_reservoir_pred(statefn, dev_ids, blocks, scaler, blk, alpha, horizons):
    """Fit ridge on dev anchor-states per horizon, apply to EVERY bin of the plotted block."""
    x_lo, x_rng, y_lo, y_rng = scaler
    Xtr = np.concatenate([ft.states_at_anchors(statefn, blocks[b], x_lo, x_rng)[0] for b in dev_ids])
    st_all, _ = statefn((blk["x"] - x_lo) / x_rng)
    preds = {}
    for h in horizons:
        ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in dev_ids])
        w = Ridge(alpha=alpha).fit(Xtr, ytr)
        preds[h] = w.predict(st_all.astype(np.float32)) * y_rng + y_lo
    return preds


def dense_ridge_window_pred(dev_ids, blocks, scaler, blk, alpha, horizons, K=10):
    x_lo, x_rng, y_lo, y_rng = scaler
    def win_anch(b):
        z = ((blocks[b]["x"] - x_lo) / x_rng).astype(np.float32)
        a = blocks[b]["anchors"]
        return np.ascontiguousarray(sliding_window_view(z, K, axis=0)[a - (K - 1)].transpose(0, 2, 1)).reshape(len(a), -1)
    Xtr = np.concatenate([win_anch(b) for b in dev_ids])
    z = ((blk["x"] - x_lo) / x_rng).astype(np.float32)
    Wall = np.ascontiguousarray(sliding_window_view(z, K, axis=0).transpose(0, 2, 1)).reshape(-1, K * z.shape[1])
    off = K - 1                                        # Wall[i] ends at bin i+off
    preds = {}
    for h in horizons:
        ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in dev_ids])
        w = Ridge(alpha=alpha).fit(Xtr, ytr)
        full = np.full(len(blk["y"]), np.nan)
        full[off:] = w.predict(Wall) * y_rng + y_lo
        preds[h] = full
    return preds


def dense_lstm_pred(pool_ids, blocks, scaler, blk, seed, horizons, K=10, epochs=100, batch=128):
    import torch
    import torch.nn as nn
    from liquid_traffic.models.lstm import LSTMConfig, LSTMForecaster
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool_folds = sorted({blocks[b]["fold"] for b in pool_ids}); va_fold = pool_folds[-1]
    trA = [b for b in pool_ids if blocks[b]["fold"] != va_fold]
    vaA = [b for b in pool_ids if blocks[b]["fold"] == va_fold]
    scA = ft.scaler_of([blocks[b] for b in trA]); scB = scaler

    def anch_windows(ids, scaler):
        x_lo, x_rng, _, _ = scaler
        return {b: np.ascontiguousarray(sliding_window_view(((blocks[b]["x"] - x_lo) / x_rng).astype(np.float32), K, axis=0)
                [blocks[b]["anchors"] - (K - 1)].transpose(0, 2, 1)) for b in ids}

    def target(ids, h, scaler):
        _, _, y_lo, y_rng = scaler
        return np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in ids]).astype(np.float32)

    @torch.no_grad()
    def pred(net, X, chunk=100000):
        net.eval()
        return np.concatenate([net(torch.from_numpy(X[i:i + chunk]).to(device)).cpu().numpy().ravel()
                               for i in range(0, len(X), chunk)])

    WA = anch_windows(trA, scA); WVA = anch_windows(vaA, scA); WB = anch_windows(pool_ids, scB)
    XA = np.concatenate([WA[b] for b in trA]); XVA = np.concatenate([WVA[b] for b in vaA])
    XB = np.concatenate([WB[b] for b in pool_ids])
    x_lo, x_rng, y_lo, y_rng = scB
    zb = ((blk["x"] - x_lo) / x_rng).astype(np.float32)
    Wall = np.ascontiguousarray(sliding_window_view(zb, K, axis=0).transpose(0, 2, 1))
    off = K - 1
    preds = {}
    for h in horizons:
        yA = target(trA, h, scA); yVA = target(vaA, h, scA)
        torch.manual_seed(seed); np.random.seed(seed)
        net = LSTMForecaster(LSTMConfig(input_dim=blk["x"].shape[1], horizon=1, seed=seed), device=device).net
        ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(XA), torch.from_numpy(yA[:, None])),
                                         batch_size=batch, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); l1 = nn.L1Loss()
        steps = 0; best = (1e9, 1)
        for _ in range(epochs):
            net.train()
            for xb, yb in ld:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); l1(net(xb), yb).backward(); opt.step(); steps += 1
            vr = float(np.sqrt(((pred(net, XVA) - yVA) ** 2).mean()))
            if vr < best[0]:
                best = (vr, steps)
        nstar = best[1]
        yB = target(pool_ids, h, scB)
        torch.manual_seed(seed); np.random.seed(seed)
        net = LSTMForecaster(LSTMConfig(input_dim=blk["x"].shape[1], horizon=1, seed=seed), device=device).net
        ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(XB), torch.from_numpy(yB[:, None])),
                                         batch_size=batch, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); done = 0
        while done < nstar:
            net.train()
            for xb, yb in ld:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); l1(net(xb), yb).backward(); opt.step(); done += 1
                if done >= nstar:
                    break
        full = np.full(len(blk["y"]), np.nan)
        full[off:] = pred(net, Wall) * y_rng + y_lo
        preds[h] = full
        print(f"    LSTM h={h} nsteps*={nstar}", flush=True)
    return preds


def main() -> None:
    args = parse_args()
    dev = ft.load_blocks(args.dir, args.manifest, args.T, "development")
    test = ft.load_blocks(args.dir, args.manifest, args.T, "final_test")
    dev_ids = list(dev)
    if args.block not in test:
        raise SystemExit(f"block {args.block} not a final_test block; options {list(test)}")
    blk = test[args.block]
    scaler = ft.scaler_of([dev[b] for b in dev_ids])
    abl = pd.read_csv(args.ablation).set_index("seed")
    cache = args.out.parent / f"tti_final_forecast_preds_b{args.block}_s{args.seed}.npz"

    def cache_key(m, h):
        return f"{m}__{h}"

    models = {}
    if cache.exists() and not args.refresh:
        z = np.load(cache)
        for k in z.files:
            m, h = k.split("__"); models.setdefault(m, {})[int(h)] = z[k]
        print(f"loaded cached predictions {cache} (models {sorted(models)})", flush=True)

    need = [m for m in ["persistence", "ridge_k10", "ESN", "LSM", "LSM_rec0"] if m not in models]
    if args.with_lstm and "LSTM" not in models:
        need.append("LSTM")
    if need:
        if "persistence" in need:
            models["persistence"] = {h: np.concatenate([[np.nan] * h, blk["y"][:-h]]) for h in args.horizons}
        if "ridge_k10" in need:
            print("ridge_k10 ...", flush=True)
            ra = ft.ridge_window_alpha_oof(dev_ids, dev)
            models["ridge_k10"] = dense_ridge_window_pred(dev_ids, dev, scaler, blk, ra, args.horizons)
        if "ESN" in need:
            print("ESN ...", flush=True)
            models["ESN"] = dense_reservoir_pred(ft.make_esn_statefn(args.seed), dev_ids, dev, scaler, blk, ft.ESN_ALPHA, args.horizons)
        if "LSM" in need:
            print("LSM ...", flush=True)
            models["LSM"] = dense_reservoir_pred(ft.make_lsm_statefn({**ft.P15}, args.seed, args.T),
                                                 dev_ids, dev, scaler, blk, float(abl.loc[args.seed, "alpha_rec"]), args.horizons)
        if "LSM_rec0" in need:
            print("LSM_rec0 ...", flush=True)
            models["LSM_rec0"] = dense_reservoir_pred(ft.make_lsm_statefn({**ft.P15, "recurrent_scale": 0.0}, args.seed, args.T),
                                                      dev_ids, dev, scaler, blk, float(abl.loc[args.seed, "alpha_rec0"]), args.horizons)
        if "LSTM" in need:
            print("LSTM (two-phase) ...", flush=True)
            models["LSTM"] = dense_lstm_pred(dev_ids, dev, scaler, blk, args.seed, args.horizons)
        np.savez_compressed(cache, **{cache_key(m, h): np.asarray(v, np.float32)
                                      for m, hd in models.items() for h, v in hd.items()})
        print(f"cached predictions -> {cache}", flush=True)

    s0, s1 = args.start, args.start + args.span
    t = np.arange(s0, s1) * args.T / 1000.0            # seconds
    mods = [m for m in ORDER if m != "truth" and m in models]
    truth = blk["y"][s0:s1] / 1e6
    ymax = max(truth.max(), max(np.nanmax(np.asarray(models[m][h], float)[s0:s1]) for m in mods for h in args.horizons) / 1e6)

    if args.layout == "grid":
        # small multiples in an old B&W scientific-book style: greyscale, each model a distinct line
        # dash pattern, no colour, clean labels. Persistence and dev jargon are dropped.
        BOOK_LABEL = {"ridge_k10": "Ridge", "ESN": "ESN", "LSTM": "LSTM",
                      "LSM_rec0": "LSM (no recurrence)", "LSM": "LSM"}
        BOOK_DASH = {"ridge_k10": (0, (6, 2)), "ESN": (0, (1, 1.6)), "LSTM": (0, (5, 1.4, 1, 1.4)),
                     "LSM_rec0": (0, (3, 2)), "LSM": (0, ())}
        BOOK_ORDER = [m for m in ["ridge_k10", "ESN", "LSTM", "LSM_rec0", "LSM"] if m in models]
        book_rc = {"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
                   "mathtext.fontset": "dejavuserif", "axes.edgecolor": "black", "axes.linewidth": 0.8,
                   "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
                   "ytick.color": "black", "axes.grid": False}
        with plt.rc_context(book_rc):
            nr, nc = len(BOOK_ORDER), len(args.horizons)
            fig, axes = plt.subplots(nr, nc, figsize=(6.0 * nc, 1.55 * nr), sharex=True, sharey=True, squeeze=False)
            for i, m in enumerate(BOOK_ORDER):
                for j, h in enumerate(args.horizons):
                    ax = axes[i][j]
                    ax.plot(t, truth, color="0.6", lw=0.6, zorder=1)               # measured traffic (reference)
                    y = np.asarray(models[m][h], dtype=float)[s0:s1] / 1e6
                    ax.plot(t, y, color="black", lw=1.15, ls=BOOK_DASH[m], zorder=3)  # forecast
                    ax.set_ylim(-0.02 * ymax, 1.08 * ymax)
                    for sp in ax.spines.values():
                        sp.set_linewidth(0.8)
                    if i == 0:
                        ax.set_title(f"$h={h}$  ({h*args.T} ms ahead)", fontsize=11)
                    if j == 0:
                        ax.set_ylabel(BOOK_LABEL[m], fontsize=10)
            for j in range(nc):
                axes[-1][j].set_xlabel("time (s)")
            fig.suptitle("Downlink traffic (Mbit per 10 ms bin): measured in grey, forecast in black",
                         fontsize=12, y=0.998)
            fig.tight_layout(rect=(0, 0, 1, 0.985))
    else:
        fig, axes = plt.subplots(len(args.horizons), 1, figsize=(13, 3.4 * len(args.horizons)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, h in zip(axes, args.horizons):
            ax.plot(t, truth, color=COLORS["truth"], lw=2.0, label=LABELS["truth"], zorder=5)
            for m in mods:
                ax.plot(t, np.asarray(models[m][h], float)[s0:s1] / 1e6, color=COLORS[m], lw=1.1, alpha=0.9, label=LABELS[m])
            ax.set_title(f"downlink TBS forecast, horizon h={h}  ({h*args.T} ms ahead)  —  test block {args.block} ({blk['load']} load), seed {args.seed}", fontsize=10)
            ax.set_ylabel("TBS downlink  (10⁶ bits/bin)")
            ax.grid(alpha=0.25)
        axes[-1].set_xlabel("time (s)")
        axes[0].legend(ncol=len(mods) + 1, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False)
        fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()
