"""Optuna search for the LIF-reservoir LSM on the frozen multi-block benchmark.

Objective and leakage discipline are the ESN search's. What is specific to the LSM is the
parametrisation: time constants are given in physical ms and converted as tau_ts = tau_ms / T, and the
input gain (1-exp(-1/tau_mem_ts))/(1-exp(-1/tau_ref_ts)), with tau_ref = 10 ms, holds the membrane's
DC gain fixed so that tau_mem acts as a timescale rather than a hidden amplifier. The gain scales the
input and the recurrent weights alike and equals 1 at the baseline point, which is enqueued as trial 0.
Excitation and inhibition are row-balanced with fan-in repair; the health gates only reject
pathological configurations and never enter the objective.

Stage 1 scores candidates on fold 2 alone; stage 2 re-scores them out-of-fold over all three folds.
rec=0 is not searched here -- it is run separately as the winner's matched ablation.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge

from liquid_traffic.models.lsm import LSMConfig, LSMReservoir

FEAT_ST = ["tbs_dl", "tbs_ul", "rb_dl", "rb_ul", "n_msg_dl", "n_msg_ul", "n_rnti"]
TARGET = "tbs_dl"
HORIZONS = (1, 5, 15)
H = 15
STRIDE = 10
WASHOUT = 100
LOADS = ("low", "medium", "high")
ALPHA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
TAU_REF_MS = 10.0
PENALTY_J = 1.0

# frozen baseline (10-seed recurrence consolidation), expressed in the NEW parametrization
BASELINE = {"reservoir_size": 300, "excitatory_fraction": 0.80, "tau_mem_ms": 10.0, "tau_syn_ms": 50.0,
            "recurrent_scale": 0.20, "input_scale": 7.7767, "threshold": 1.0, "connectivity": 0.10}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--T", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--stage", default=1, type=int, choices=[1, 2])
    p.add_argument("--val-fold", default=2, type=int, help="Stage-1 validation fold")
    p.add_argument("--trials", default=30, type=int)
    p.add_argument("--out", default=Path("reports/tti_lsm_optuna_stage1.csv"), type=Path)
    return p.parse_args()


def load(dirp, manifest, T):
    man = pd.read_csv(manifest)
    dev = man[man.role == "development"][["block_id", "fold", "load"]]
    blocks = {}
    for b in dev.block_id:
        df = pd.read_parquet(dirp / f"block{int(b):02d}_T{T}.parquet")
        y = df[TARGET].to_numpy(np.float64)
        blocks[int(b)] = {"x": df[FEAT_ST].to_numpy(np.float64), "y": y,
                          "anchors": np.arange(WASHOUT, len(y) - H, STRIDE),
                          "fold": int(dev[dev.block_id == b].fold.iloc[0]),
                          "load": dev[dev.block_id == b].load.iloc[0]}
    return dev, blocks


def build_reservoir(params, seed, T):
    tau_mem_ts = params["tau_mem_ms"] / T
    tau_syn_ts = params["tau_syn_ms"] / T
    tau_ref_ts = TAU_REF_MS / T
    current_gain = (1 - np.exp(-1 / tau_mem_ts)) / (1 - np.exp(-1 / tau_ref_ts))
    cfg = LSMConfig(
        input_dim=len(FEAT_ST), reservoir_size=params["reservoir_size"],
        excitatory_fraction=params["excitatory_fraction"], ei_balance="row",
        connectivity=params["connectivity"], recurrent_scale=params["recurrent_scale"],
        tau_mem=tau_mem_ts, tau_syn=tau_syn_ts, threshold=params["threshold"],
        input_scale=params["input_scale"], current_gain=float(current_gain),
        reservoir_architecture="canonical_ei", input_encoding="current",
        state_mode="trace_membrane_synaptic", reset_mode="hard", seed=seed)
    return LSMReservoir(cfg), float(current_gain)


def evaluate(params, seed, dev, blocks, T, stage, val_fold, verify=False):
    model, current_gain = build_reservoir(params, seed, T)
    N = params["reservoir_size"]
    membrane = slice(N, 2 * N)
    folds = sorted(dev.fold.unique())
    fold_sets = [val_fold] if stage == 1 else folds

    per = {a: {} for a in ALPHA_GRID}
    spikes_sum = neuron_steps = 0
    ever = None
    nan_seen = False
    for vf in fold_sets:
        tr_ids = [b for b in blocks if blocks[b]["fold"] != vf]
        va_ids = [b for b in blocks if blocks[b]["fold"] == vf]
        xs = np.concatenate([blocks[b]["x"] for b in tr_ids])
        x_lo, x_hi = xs.min(0), xs.max(0); x_rng = np.where(x_hi - x_lo < 1e-9, 1.0, x_hi - x_lo)
        ytr_all = np.concatenate([blocks[b]["y"] for b in tr_ids])
        y_lo = float(ytr_all.min()); y_rng = float(max(ytr_all.max() - ytr_all.min(), 1e-9))
        if verify:
            print(f"    [verify] stage {stage} val fold {vf}: scaler on {len(tr_ids)} TRAIN blocks; "
                  f"score {len(va_ids)} VAL; val in scaler fit: "
                  f"{sorted(set(va_ids) & set(tr_ids))} (empty); current_gain {current_gain:.4f} "
                  f"rows_repaired {model.rows_repaired_} actual_conn {model.actual_connectivity_:.3f}",
                  flush=True)
        S = {}
        for b in tr_ids + va_ids:
            z = (blocks[b]["x"] - x_lo) / x_rng
            seq = model.run_sequence(z)
            st = seq.states[:, membrane]
            if not np.isfinite(st).all():
                nan_seen = True
            S[b] = st[blocks[b]["anchors"]].astype(np.float32)
            sp = seq.spikes
            spikes_sum += float(sp.sum()); neuron_steps += sp.size
            ever = (sp.sum(0) > 0) if ever is None else (ever | (sp.sum(0) > 0))
        Xtr = np.concatenate([S[b] for b in tr_ids])
        for h in HORIZONS:
            ytr = np.concatenate([(blocks[b]["y"][blocks[b]["anchors"] + h] - y_lo) / y_rng for b in tr_ids])
            for a in ALPHA_GRID:
                w = Ridge(alpha=a).fit(Xtr, ytr)
                for b in va_ids:
                    d = blocks[b]
                    true = (d["y"][d["anchors"] + h] - y_lo) / y_rng
                    per[a].setdefault((d["load"], h), []).append(
                        float(np.sqrt(((w.predict(S[b]) - true) ** 2).mean())))
        del S, Xtr; gc.collect()

    spike_prob = spikes_sum / max(neuron_steps, 1)
    frac_silent = float(1 - ever.mean()) if ever is not None else 1.0
    health = {"spike_prob": spike_prob, "frac_silent": frac_silent,
              "rows_repaired": int(model.rows_repaired_), "actual_connectivity": float(model.actual_connectivity_),
              "current_gain": current_gain}
    pathological = nan_seen or spike_prob < 1e-4 or spike_prob > 0.5 or frac_silent > 0.5
    if pathological:
        health["reject"] = True
        return PENALTY_J, float("nan"), {(r, h): float("nan") for r in LOADS for h in HORIZONS}, health
    health["reject"] = False
    best = None
    for a in ALPHA_GRID:
        E = {(r, h): float(np.mean(per[a][(r, h)])) for r in LOADS for h in HORIZONS}
        J = float(np.mean([np.mean([E[(r, h)] for h in HORIZONS]) for r in LOADS]))
        if best is None or J < best[0]:
            best = (J, a, E)
    return best[0], best[1], best[2], health


def suggest(trial):
    return {
        "reservoir_size": trial.suggest_categorical("reservoir_size", [200, 300, 500]),
        "excitatory_fraction": trial.suggest_categorical("excitatory_fraction", [0.70, 0.80, 0.90]),
        "tau_mem_ms": trial.suggest_float("tau_mem_ms", 10.0, 300.0, log=True),
        "tau_syn_ms": trial.suggest_float("tau_syn_ms", 10.0, 200.0, log=True),
        "recurrent_scale": trial.suggest_float("recurrent_scale", 0.05, 1.0),
        "input_scale": trial.suggest_float("input_scale", 0.5, 20.0, log=True),
        "threshold": trial.suggest_float("threshold", 0.5, 2.0),
        "connectivity": trial.suggest_float("connectivity", 0.05, 0.3),
    }


def main() -> None:
    args = parse_args()
    dev, blocks = load(args.dir, args.manifest, args.T)
    print(f"{len(blocks)} dev blocks | stage {args.stage} | val fold "
          f"{args.val_fold if args.stage == 1 else 'OOF'} | ~{len(next(iter(blocks.values()))['anchors']):,} anchors/block",
          flush=True)
    rows = []

    def objective(trial):
        params = suggest(trial)
        J, alpha, E, health = evaluate(params, args.seed, dev, blocks, args.T, args.stage,
                                       args.val_fold, verify=(trial.number == 0))
        row = {"trial": trial.number, "J": J, "ridge_alpha": alpha, **params, **health,
               **{f"E_{r}_{h}": E[(r, h)] for r in LOADS for h in HORIZONS}}
        rows.append(row); pd.DataFrame(rows).to_csv(args.out, index=False)
        tag = "REJECT" if health["reject"] else f"J {J:.5f}"
        print(f"  trial {trial.number:3}  {tag}  N{params['reservoir_size']} fE{params['excitatory_fraction']} "
              f"tm {params['tau_mem_ms']:.0f} ts {params['tau_syn_ms']:.0f} rec {params['recurrent_scale']:.2f} "
              f"is {params['input_scale']:.2f} | spk {health['spike_prob']:.3f} sil {health['frac_silent']:.2f} "
              f"rep {health['rows_repaired']}", flush=True)
        return J

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.enqueue_trial(BASELINE)        # deterministic trial 0 = the frozen baseline on the new benchmark
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.trials)

    out = pd.DataFrame(rows)
    valid = out[out.reject == False].sort_values("J")
    print(f"\n=== baseline (trial 0) J = {out.iloc[0].J:.5f} ===")
    print(f"=== valid {len(valid)}/{len(out)} trials; best J {valid.J.min():.5f} ===")
    print(valid.head(8)[["trial", "J", "reservoir_size", "excitatory_fraction", "tau_mem_ms",
                         "tau_syn_ms", "recurrent_scale", "input_scale", "threshold", "connectivity",
                         "ridge_alpha"]].round(4).to_string(index=False))
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
