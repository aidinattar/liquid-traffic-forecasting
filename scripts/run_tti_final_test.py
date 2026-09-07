"""One-shot frozen-test evaluation for the final table (see reports/tti_final_freeze.md).

Roster: persistence / Ridge(K=10 window) / ESN(trial 32) / LSTM(fair 5x64) / LSM(#15) / LSM-rec0.

Protocol (identical for every model): per-feature MinMax fit on the 27 development blocks ONLY (input +
downlink target), applied to the 11 held-out final_test blocks; deterministic stride=10 anchors after a
per-block washout (arange(WASHOUT, n-H, STRIDE)); every model shares the same anchors and the same
all-dev MinMax scaler, so every error lives in one metric space. Reservoir/LSTM models use seeds {0..4},
reported mean+-std. NO model selection and NO seed selection are done on the test; every hyper-parameter
is frozen on development.

PRIMARY metric = per-block, per-horizon (NOT the load-macro, because the test has only 1 medium block):
    e_{b,h,s} = RMSE(block b, horizon h, seed s)          (dev-MinMax downlink space)
    R_{h,s}   = mean_b e_{b,h,s}   over the 11 test blocks, for h in {1,5,15}
    R_macro,s = mean_h R_{h,s}
Headline table = model x {h1, h5, h15, macro}; persistence/Ridge single value, the rest mean+-std over
seeds. SECONDARY diagnostics: the low/medium/high breakdown, persistence skill, and the paired
LSM - LSM-rec0 recurrence delta. The load-macro J is reported only as a diagnostic column.

Ridge alpha rule: LSM/LSM-rec0 reuse the per-seed alpha already selected by the dev 3-fold OOF
(reports/tti_lsm_rec_ablation.csv); the linear Ridge control selects it here by the same dev OOF; ESN is
pinned to 0.001 (the dev-OOF / Optuna trial-32 value, stable across seeds). Dev alpha selection uses the
load-balanced dev macro (dev folds are load-balanced), never the test.

LSTM two-phase (fair: final model trains on ALL dev, like every other model):
  Phase A (selection, dev-only): scaler fit on dev folds {0,1} ONLY; train on {0,1}, validate on fold 2,
    record the number of OPTIMIZER STEPS to the best val RMSE-MinMax checkpoint (steps, not epochs, so the
    budget transfers when the data quantity changes).
  Phase B (final): re-initialize with the same seed; scaler fit on ALL 27 dev; retrain on all 27 dev for
    exactly that many optimizer steps; then predict the test. No random split -- fold 2 is the dev
    validation group.

--eval devcv  : SELF-VALIDATION (does not select anything on the test) -- pseudo-test = hold out one dev
                fold, train on the other two (LSTM: A-val = the higher training fold), run the exact code
                path; R_macro should land ~0.003 with healthy spiking.
--eval test   : the real thing -- train on all 27 dev blocks, evaluate the 11 final_test blocks. Run ONCE.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

_spec = importlib.util.spec_from_file_location("lsm_opt", str(Path(__file__).with_name("run_tti_lsm_optuna.py")))
lsm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lsm)
FEAT_ST, TARGET = lsm.FEAT_ST, lsm.TARGET
HORIZONS, H, STRIDE, WASHOUT, LOADS, ALPHA_GRID = lsm.HORIZONS, lsm.H, lsm.STRIDE, lsm.WASHOUT, lsm.LOADS, lsm.ALPHA_GRID

P15 = {"reservoir_size": 300, "excitatory_fraction": 0.80, "tau_mem_ms": 15.8061822026324,
       "tau_syn_ms": 61.48279645474029, "recurrent_scale": 0.0538734574736552,
       "input_scale": 13.292406624923984, "threshold": 1.418680412203937,
       "connectivity": 0.0542446806423479}
ESN32 = {"reservoir_size": 300, "spectral_radius": 0.8496515382043563, "leak_rate": 0.3688603151147286,
         "sparsity": 0.1074319981585881, "input_scale": 0.2618177206486125}
ESN_ALPHA = 0.001


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seeds", nargs="+", default=[0, 1, 2, 3, 4], type=int)
    p.add_argument("--eval", choices=["devcv", "test"], default="devcv")
    p.add_argument("--folds", nargs="+", default=None, type=int, help="devcv only: restrict held-out folds")
    p.add_argument("--epochs", default=100, type=int)
    p.add_argument("--ablation", default=Path("reports/tti_lsm_rec_ablation.csv"), type=Path)
    p.add_argument("--out", default=Path("reports/tti_final_test.csv"), type=Path)
    return p.parse_args()


def load_blocks(dirp, manifest, T, role):
    man = pd.read_csv(manifest)
    sel = man[man.role == role][["block_id", "fold", "load"]]
    blocks = {}
    for b in sel.block_id:
        df = pd.read_parquet(dirp / f"block{int(b):02d}_T{T}.parquet")
        y = df[TARGET].to_numpy(np.float64)
        fold = sel[sel.block_id == b].fold.iloc[0]      # NaN for held-out final_test blocks
        blocks[int(b)] = {"x": df[FEAT_ST].to_numpy(np.float64), "y": y,
                          "anchors": np.arange(WASHOUT, len(y) - H, STRIDE),
                          "fold": int(fold) if pd.notna(fold) else -1,
                          "load": sel[sel.block_id == b].load.iloc[0]}
    return blocks


def scaler_of(train_blocks):
    xs = np.concatenate([b["x"] for b in train_blocks])
    x_lo, x_hi = xs.min(0), xs.max(0)
    x_rng = np.where(x_hi - x_lo < 1e-9, 1.0, x_hi - x_lo)
    ys = np.concatenate([b["y"] for b in train_blocks])
    y_lo = float(ys.min()); y_rng = float(max(ys.max() - ys.min(), 1e-9))
    return x_lo, x_rng, y_lo, y_rng


# ---- metric helpers. err = {(block_id, h): rmse} ----
def R_perblock(err, eval_ids):
    """Primary: R_h = mean over the eval blocks; R_macro = mean over horizons. Unweighted by load."""
    R = {h: float(np.mean([err[(b, h)] for b in eval_ids])) for h in HORIZONS}
    return R, float(np.mean([R[h] for h in HORIZONS]))


def load_macro_J(err, eval_ids, blocks):
    """Diagnostic (and the dev alpha-selection criterion): mean over load groups then horizons."""
    E = {(r, h): float(np.mean([err[(b, h)] for b in eval_ids if blocks[b]["load"] == r]))
         for r in LOADS for h in HORIZONS if any(blocks[b]["load"] == r for b in eval_ids)}
    present = sorted({r for (r, _) in E})
    J = float(np.mean([np.mean([E[(r, h)] for h in HORIZONS]) for r in present]))
    return E, J


# ---- state producers: block scaled-input z (n,7) -> states (n, D) ----
def make_lsm_statefn(params, seed, T):
    model, _ = lsm.build_reservoir(params, seed, T)
    N = params["reservoir_size"]
    def fn(z):
        seq = model.run_sequence(z)
        return seq.states[:, N:2 * N].astype(np.float32), seq.spikes
    return fn


def make_esn_statefn(seed):
    from liquid_traffic.models.esn import EchoStateNetwork, EsnConfig
    esn = EchoStateNetwork(EsnConfig(input_dim=len(FEAT_ST), seed=seed, **ESN32))
    return lambda z: (esn.run(z.astype(np.float32)).astype(np.float32), None)


def states_at_anchors(statefn, blk, x_lo, x_rng):
    st, sp = statefn((blk["x"] - x_lo) / x_rng)
    a = blk["anchors"]
    sprob = float(sp.sum() / sp.size) if sp is not None else np.nan
    return st[a].astype(np.float32), sprob


def reservoir_eval(statefn, train_ids, eval_ids, blocks, alpha):
    """Fit readout on ALL train blocks at a GIVEN alpha, evaluate eval blocks. Returns (err, spike_prob)."""
    x_lo, x_rng, y_lo, y_rng = scaler_of([blocks[b] for b in train_ids])
    Str, sp_tr = {}, []
    for b in train_ids:
        Str[b], p = states_at_anchors(statefn, blocks[b], x_lo, x_rng); sp_tr.append(p)
    Sev = {b: states_at_anchors(statefn, blocks[b], x_lo, x_rng)[0] for b in eval_ids}
    Xtr = np.concatenate([Str[b] for b in train_ids])
    err = {}
    for h in HORIZONS:
        ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in train_ids])
        w = Ridge(alpha=alpha).fit(Xtr, ytr)
        for b in eval_ids:
            d = blocks[b]; true = (d["y"][d["anchors"] + h] - y_lo) / y_rng
            err[(b, h)] = float(np.sqrt(((w.predict(Sev[b]) - true) ** 2).mean()))
    return err, float(np.nanmean(sp_tr))


def ridge_window_eval(train_ids, eval_ids, blocks, alpha, K=10):
    x_lo, x_rng, y_lo, y_rng = scaler_of([blocks[b] for b in train_ids])
    def win(b):
        z = ((blocks[b]["x"] - x_lo) / x_rng).astype(np.float32)
        a = blocks[b]["anchors"]
        return np.ascontiguousarray(sliding_window_view(z, K, axis=0)[a - (K - 1)].transpose(0, 2, 1)).reshape(len(a), -1)
    Wtr = {b: win(b) for b in train_ids}; Wev = {b: win(b) for b in eval_ids}
    Xtr = np.concatenate([Wtr[b] for b in train_ids])
    err = {}
    for h in HORIZONS:
        ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in train_ids])
        w = Ridge(alpha=alpha).fit(Xtr, ytr)
        for b in eval_ids:
            d = blocks[b]; true = (d["y"][d["anchors"] + h] - y_lo) / y_rng
            err[(b, h)] = float(np.sqrt(((w.predict(Wev[b]) - true) ** 2).mean()))
    return err


def ridge_window_alpha_oof(dev_ids, blocks, K=10):
    """dev 3-fold OOF, single alpha minimizing the load-balanced dev macro (dev folds are load-balanced)."""
    folds = sorted({blocks[b]["fold"] for b in dev_ids})
    scores = {a: [] for a in ALPHA_GRID}
    for vf in folds:
        tr = [b for b in dev_ids if blocks[b]["fold"] != vf]
        va = [b for b in dev_ids if blocks[b]["fold"] == vf]
        for a in ALPHA_GRID:
            _, J = load_macro_J(ridge_window_eval(tr, va, blocks, a, K), va, blocks)
            scores[a].append(J)
    return min(ALPHA_GRID, key=lambda a: np.mean(scores[a]))


def lstm_eval(pool_ids, eval_ids, blocks, seed, metric_scaler, K=10, epochs=100, batch=128):
    """Two-phase fair LSTM. pool_ids = dev blocks available for training (all 27 for the test; the two
    non-held folds for devcv). Phase A picks the optimizer-step budget on a dev-only split (A-val = the
    highest fold in the pool, scaler on the rest); Phase B retrains from the same seed on ALL pool blocks
    with the metric scaler for that many steps, then predicts eval_ids. Returns (err, nsteps_by_h)."""
    import torch
    import torch.nn as nn
    from liquid_traffic.models.lstm import LSTMConfig, LSTMForecaster
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool_folds = sorted({blocks[b]["fold"] for b in pool_ids})
    va_fold = pool_folds[-1]
    trA = [b for b in pool_ids if blocks[b]["fold"] != va_fold]
    vaA = [b for b in pool_ids if blocks[b]["fold"] == va_fold]
    scA = scaler_of([blocks[b] for b in trA])
    scB = metric_scaler

    def windows(ids, scaler):
        x_lo, x_rng, y_lo, y_rng = scaler
        X = {}
        for b in ids:
            z = ((blocks[b]["x"] - x_lo) / x_rng).astype(np.float32)
            a = blocks[b]["anchors"]
            X[b] = np.ascontiguousarray(sliding_window_view(z, K, axis=0)[a - (K - 1)].transpose(0, 2, 1))
        return X

    @torch.no_grad()
    def pred(net, X, chunk=100000):
        net.eval()
        return np.concatenate([net(torch.from_numpy(X[i:i + chunk]).to(device)).cpu().numpy().ravel()
                               for i in range(0, len(X), chunk)])

    def target(ids, h, scaler):
        y_lo, y_rng = scaler[2], scaler[3]
        return np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in ids]).astype(np.float32)

    WA_tr = windows(trA, scA); WA_va = windows(vaA, scA)
    WB_tr = windows(pool_ids, scB); WB_ev = windows(eval_ids, scB)
    XA = np.concatenate([WA_tr[b] for b in trA]); XVA = np.concatenate([WA_va[b] for b in vaA])
    XB = np.concatenate([WB_tr[b] for b in pool_ids])

    err, nsteps = {}, {}
    for h in HORIZONS:
        yA = target(trA, h, scA); yVA = target(vaA, h, scA)
        # ---- Phase A: pick optimizer-step budget on the dev-only split ----
        torch.manual_seed(seed); np.random.seed(seed)
        net = LSTMForecaster(LSTMConfig(input_dim=len(FEAT_ST), horizon=1, seed=seed), device=device).net
        loaderA = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(XA), torch.from_numpy(yA[:, None])),
            batch_size=batch, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); l1 = nn.L1Loss()
        steps = 0; best = (1e9, 0)
        for _ in range(epochs):
            net.train()
            for xb, yb in loaderA:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); l1(net(xb), yb).backward(); opt.step(); steps += 1
            vr = float(np.sqrt(((pred(net, XVA) - yVA) ** 2).mean()))
            if vr < best[0]:
                best = (vr, steps)
        nstar = max(best[1], 1); nsteps[h] = nstar
        # ---- Phase B: retrain from the same seed on ALL pool blocks for nstar optimizer steps ----
        yB = target(pool_ids, h, scB)
        torch.manual_seed(seed); np.random.seed(seed)
        net = LSTMForecaster(LSTMConfig(input_dim=len(FEAT_ST), horizon=1, seed=seed), device=device).net
        loaderB = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(XB), torch.from_numpy(yB[:, None])),
            batch_size=batch, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        done = 0
        while done < nstar:
            net.train()
            for xb, yb in loaderB:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); l1(net(xb), yb).backward(); opt.step(); done += 1
                if done >= nstar:
                    break
        for b in eval_ids:
            d = blocks[b]; y_lo, y_rng = scB[2], scB[3]
            true = (d["y"][d["anchors"] + h] - y_lo) / y_rng
            err[(b, h)] = float(np.sqrt(((pred(net, WB_ev[b]) - true) ** 2).mean()))
    return err, nsteps


def row_of(tag, model, seed, err, eval_ids, blocks, extra=None):
    R, Rm = R_perblock(err, eval_ids)
    E, Jl = load_macro_J(err, eval_ids, blocks)
    r = {"eval": tag, "model": model, "seed": seed,
         "R_1": R[1], "R_5": R[5], "R_15": R[15], "R_macro": Rm, "J_loadmacro_diag": Jl}
    for (rr, h), v in E.items():
        r[f"E_{rr}_{h}"] = v
    if extra:
        r.update(extra)
    return r, Rm


def main() -> None:
    args = parse_args()
    dev = load_blocks(args.dir, args.manifest, args.T, "development")
    dev_ids = list(dev)
    abl = pd.read_csv(args.ablation).set_index("seed")

    if args.eval == "test":
        test = load_blocks(args.dir, args.manifest, args.T, "final_test")
        all_blocks = {**dev, **test}
        eval_sets = [("test", dev_ids, list(test))]
        print(f"REAL TEST: train {len(dev_ids)} dev -> eval {len(test)} final_test blocks\n", flush=True)
    else:
        all_blocks = dev
        folds = args.folds if args.folds else sorted({dev[b]["fold"] for b in dev_ids})
        eval_sets = [(f"devcv_fold{vf}", [b for b in dev_ids if dev[b]["fold"] != vf],
                      [b for b in dev_ids if dev[b]["fold"] == vf]) for vf in folds]
        print(f"SELF-VALIDATION devcv: {len(folds)} pseudo-tests (hold out each dev fold)\n", flush=True)

    rows = []
    for tag, tr_ids, ev_ids in eval_sets:
        scaler = scaler_of([all_blocks[b] for b in tr_ids])
        x_lo, x_rng, y_lo, y_rng = scaler

        # persistence (deterministic): pred = y(t) in the dev-MinMax space
        errp = {}
        for h in HORIZONS:
            for b in ev_ids:
                d = all_blocks[b]; a = d["anchors"]
                pred = (d["y"][a] - y_lo) / y_rng; true = (d["y"][a + h] - y_lo) / y_rng
                errp[(b, h)] = float(np.sqrt(((pred - true) ** 2).mean()))
        rows.append(row_of(tag, "persistence", -1, errp, ev_ids, all_blocks)[0])

        # Ridge K=10 window (deterministic; alpha via dev OOF)
        ra = ridge_window_alpha_oof(dev_ids, dev)
        rows.append(row_of(tag, "ridge_k10", -1, ridge_window_eval(tr_ids, ev_ids, all_blocks, ra), ev_ids, all_blocks, {"alpha": ra})[0])

        for seed in args.seeds:
            errE, esp = reservoir_eval(make_esn_statefn(seed), tr_ids, ev_ids, all_blocks, ESN_ALPHA)
            rows.append(row_of(tag, "ESN", seed, errE, ev_ids, all_blocks, {"alpha": ESN_ALPHA, "spike_prob": esp})[0])

            Rm = {}
            for model_name, rec, acol in (("LSM", P15["recurrent_scale"], "alpha_rec"),
                                          ("LSM_rec0", 0.0, "alpha_rec0")):
                alpha = float(abl.loc[seed, acol])
                errL, sp = reservoir_eval(make_lsm_statefn({**P15, "recurrent_scale": rec}, seed, args.T),
                                          tr_ids, ev_ids, all_blocks, alpha)
                r, Rm[model_name] = row_of(tag, model_name, seed, errL, ev_ids, all_blocks, {"alpha": alpha, "spike_prob": sp})
                rows.append(r)

            errT, nsteps = lstm_eval(tr_ids, ev_ids, all_blocks, seed, scaler, epochs=args.epochs)
            r, Rm["LSTM"] = row_of(tag, "LSTM", seed, errT, ev_ids, all_blocks, {f"nsteps_{h}": nsteps[h] for h in HORIZONS})
            rows.append(r)

            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"  [{tag}] seed {seed}: ESN {row_of(tag,'ESN',seed,errE,ev_ids,all_blocks)[1]:.6f} | "
                  f"LSM {Rm['LSM']:.6f} | LSM_rec0 {Rm['LSM_rec0']:.6f} | LSTM {Rm['LSTM']:.6f} "
                  f"(R_macro)", flush=True)

    out = pd.DataFrame(rows)
    print("\n=== PRIMARY: R_h (mean over eval blocks) and R_macro; mean+-std over seeds ===")
    for tag in out["eval"].unique():
        sub = out[out["eval"] == tag]; print(f"[{tag}]")
        print(f"    {'model':12} {'h=1':>18} {'h=5':>18} {'h=15':>18} {'macro':>18}")
        for m in ["persistence", "ridge_k10", "ESN", "LSTM", "LSM", "LSM_rec0"]:
            s = sub[sub.model == m]
            if not len(s):
                continue
            def cell(col):
                return f"{s[col].mean():.6f}+-{s[col].std():.6f}" if len(s) > 1 else f"{s[col].iloc[0]:.6f}"
            print(f"    {m:12} {cell('R_1'):>18} {cell('R_5'):>18} {cell('R_15'):>18} {cell('R_macro'):>18}")
        a = sub[sub.model == "LSM"].set_index("seed").R_macro
        b = sub[sub.model == "LSM_rec0"].set_index("seed").R_macro
        d = (a - b).dropna()
        if len(d):
            print(f"    recurrence delta R_macro = LSM - LSM_rec0: mean {d.mean():+.6f}  helps {int((d < 0).sum())}/{len(d)} seeds")
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
