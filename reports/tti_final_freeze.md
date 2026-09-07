# Final freeze — frozen-test roster, configs, seed-policy, protocol

**Purpose.** Lock EXACTLY what enters the final table and how it is evaluated, BEFORE the single
one-shot look at the held-out test. After this file is signed off, the test is run once, with **no
model selection and no seed selection** — the seed policy below is applied identically to the test.

**Frozen manifest.** `reports/tti_protocol_frozen.csv`, SHA256
`ab96e88d28ffbf73ad38288611c5577c8c053813d6f2f1da5310224442b6acdc`.
Roles: 27 development, 11 final_test, 7 legacy_18feb (excluded). Final-test run-start dates
{8 Feb, 10 Feb, 3 Mar, 5 Mar}. Test blocks by load: **high 7 / low 3 / medium 1**. Because the medium
stratum is a single block, the **load-macro must NOT be the headline metric** (that 1 block would carry
1/3 of the score); the primary test metric is per-block, per-horizon (see Test protocol §5), and the
load breakdown is reported only as a diagnostic.

## Seed policy (decided on dev, applied identically to test)
- Reservoir + LSTM models: **seeds {0, 1, 2, 3, 4}**, report **mean ± std** over the 5 seeds.
- Persistence and Ridge are deterministic → one value.
- No seed is chosen by test performance; the 5 seeds are pre-registered here.

## Model roster and frozen configs

| # | model | role in table | config provenance | seeds |
|---|---|---|---|---|
| 1 | Persistence | naive floor | ŷ(t+h)=y(t), the last observed target | — (det) |
| 2 | Ridge | linear control | ridge on the flattened K=10 window of S(T) (7 feats); alpha grid {1e-3..1e3} selected on dev 3-fold OOF | — (det) |
| 3 | ESN | reservoir control | Optuna winner **trial 32** (`reports/tti_esn_optuna.csv`): N=300, spectral_radius=0.8497, leak_rate=0.3689, sparsity=0.1074, input_scale=0.2618, ridge_alpha=0.001; dev J=0.002864 | 5 |
| 4 | LSTM | nonlinear temporal control | fair PyTorch `LSTMForecaster` (`src/liquid_traffic/models/lstm.py`): 5 LSTM×64 + dense 64, Adam 1e-3, MAE, batch 128, direct per-horizon; **two-phase step-budget** (select best-val-RMSE step count on fold 2, retrain on all 27 dev — see below) | 5 |
| 5 | LSM | model under test | Optuna **#15** (`reports/tti_lsm_optuna_stage1.csv`): N=300, f_E=0.80, tau_mem=15.806 ms, tau_syn=61.483 ms, recurrent_scale=0.053873, input_scale=13.292, threshold=1.4187, connectivity=0.054245; membrane readout; current_gain τ_ref=10 ms | 5 |
| 6 | LSM-rec0 | matched ablation (reported row) | identical to #5 with **recurrent_scale=0** — nothing else changed (same W_in/topology/scalers/tau/readout/alpha-rule). NOT "the best feedforward model". | 5 |

The Keras-PIMRC reconstruction (`lstm_keras.py`, candidates A/B/C) is the *replication* track and is
**already closed** (5-seed gate: no robust K-advantage); it is NOT re-run on the test and is not a row
here. The frozen-table LSTM control is the fair PyTorch one, per-horizon and homogeneous with the
reservoir readouts.

## Test protocol (built once, run once)
1. Read all 27 development blocks (train) and all 11 final_test blocks (evaluation) at T from the
   certified cache; legacy_18feb excluded.
2. Per-feature MinMax fit on the **development blocks only** (input + target), no clipping; test blocks
   are transformed with the dev scaler — no test statistic ever touches the fit.
3. Deterministic stride=10 anchors after per-block washout; no window/target crosses a block boundary;
   identical anchor construction for every model and horizon.
4. Readout / alpha rule (Ridge, ESN, LSM, LSM-rec0): the ridge alpha is selected **dev-only** — Ridge by
   the dev 3-fold OOF, LSM/LSM-rec0 reuse the per-seed alpha already selected by the dev OOF and recorded
   in `reports/tti_lsm_rec_ablation.csv`, ESN pinned to 0.001 (the dev-OOF / Optuna value). The readout is
   then refit on **all 27 dev blocks** at that alpha and applied to the test blocks. Dev alpha selection
   uses the load-balanced dev macro (dev folds are load-balanced), never the test. The LSTM follows the
   same "select on dev, final model on all dev" principle via its two-phase rule below.
5. **Primary metric = per-block, per-horizon** (the load-macro is a diagnostic only, since medium=1 block):
   e_{b,h,s} = RMSE(block b, horizon h, seed s) in the dev-MinMax downlink space;
   R_{h,s} = mean over the 11 test blocks of e_{b,h,s} for h∈{1,5,15}; R_macro,s = mean_h R_{h,s}.
   Headline table = model × {h1, h5, h15, macro}; persistence/Ridge one value, ESN/LSTM/LSM/LSM-rec0
   **mean ± std over seeds 0–4**. Diagnostics: low/medium/high breakdown, persistence skill, the paired
   LSM−LSM-rec0 delta, and the load-macro J column.
6. LSM recurrence is reported paired: Δ_test = R_macro(LSM) − R_macro(LSM-rec0), per seed. The dev result
   (ΔJ ≈ −2.1e-5, favouring recurrence on 10/10 seeds, dispersion ~1e-6) measures **stability across
   reservoir randomness**, not population significance — the 10 seeds are one dataset re-seeded, not 10
   datasets, so a paired t is a stability statistic, not a generalization claim. The test checks whether
   the small, horizon-increasing benefit survives on held-out data.

### Implementation freezes (decided while building `scripts/run_tti_final_test.py`, 2026-08-24)
- **ESN ridge alpha = 0.001**, pinned (not re-selected per seed): it is the dev-OOF winner AND the
  Optuna trial-32 value AND the devcv-validation selection — stable, so pinning avoids a 3× reservoir
  recompute with no change to the result.
- **LSTM two-phase (fair: final model trains on ALL dev, like every other model).**
  *Phase A (selection, dev-only):* scaler fit on dev folds {0,1} ONLY; train on {0,1}, validate on fold 2;
  record the number of **optimizer steps** to the best val RMSE-MinMax checkpoint (steps, not epochs — the
  budget must transfer when the training-set size changes between phases). *Phase B (final):* re-initialize
  with the same seed; scaler fit on **all 27 dev**; retrain on all 27 dev for exactly that many optimizer
  steps; then predict the test. No random validation split — fold 2 is the dev validation group. Same
  stride-10 anchors (`arange(WASHOUT,n−H,STRIDE)`, WASHOUT=100) and the same all-dev MinMax scaler as
  every other model, so every error lives in one metric space. This removes the earlier 2/3-dev asymmetry:
  fold 2 no longer leaks into the metric scaler, and the final LSTM sees all 27 dev blocks.
- **Harness validated on dev before any test-error was observed** (`--eval devcv`): pseudo-test = hold out
  one dev fold. Reservoir arm reproduced J≈0.0029 with healthy spiking (~0.085) and the recurrence sign+
  size (LSM 0.002920 < LSM-rec0 0.002945) through the independent train→predict path; ridge_k10 J=0.002915;
  the two-phase LSTM runs end-to-end and records a per-horizon step budget. The final dev-only smoke is run
  once more after this freeze; nothing is changed on the basis of any performance number.

## Test-access wording (for the paper)
The held-out test blocks' parquet files were *loaded* during harness development (to check block/load
counts), but **no model performance on the test was observed and no choice — model, hyper-parameter, seed,
metric — was made on the basis of a test error**. The correct phrasing is therefore "the held-out test set
was not used for model selection or hyper-parameter tuning", not "never accessed".

## Signature (artefacts frozen before the one-shot run, 2026-08-24)
`sha256sum`, code final after the per-block-metric + two-phase-LSTM corrections and the `.eval`-column fix:
- `reports/tti_protocol_frozen.csv`  : `ab96e88d28ffbf73ad38288611c5577c8c053813d6f2f1da5310224442b6acdc`
- `scripts/run_tti_final_test.py`     : `69f0deac9b15ba72f417cbaf62cc7faa715a4e7d7a1a75a60efe27bc70c09da9`
- `reports/tti_final_freeze.md`       : this document's integrity is the git commit that records it
  (self-hashing is circular); the two hashes above pin the exact protocol and code the run used.

Dev-only integration smoke (fold-2 pseudo-test, seed 0, 100 epochs, per-block metric), for the record —
NOT used to change anything: persistence 0.003692 / ridge_k10 0.003045 / ESN 0.003024 / LSM 0.003052 /
LSM-rec0 0.003076 / LSTM 0.003160 (R_macro); recurrence Δ −2.5e-5 (LSM < LSM-rec0), reproduced through
the integrated per-block path. The one-shot test is `--eval test --seeds 0 1 2 3 4`.

## Interpretation guardrails (do NOT overclaim from the test)
- The dev picture: Ridge is a very strong baseline; LSM #15 ≈ ESN ≈ Ridge on J (~0.0029); recurrence
  helps the LSM vs its own ablation, small but clean and horizon-increasing, without lifting the LSM
  above the linear controls. This is **compatible with** a limited-temporal/nonlinear-headroom regime —
  it is NOT a declared "Scenario 1". The frozen test is the independent check, not a foregone result.
- Whatever the test shows, we do not re-select anything after seeing it.
