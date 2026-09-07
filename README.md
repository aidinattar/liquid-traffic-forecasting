# Short-horizon LTE traffic forecasting with spiking and rate reservoirs

Does a spiking Liquid State Machine (LSM) earn its place against simpler controls when forecasting
downlink traffic on a real LTE cell? This repository contains the benchmark that answers that
question, the models it compares, and the frozen one-shot evaluation used to settle it.

The data are PDCCH control-channel records from the PobleSec cell (Barcelona, February-March 2018).
Every DCI message is placed on an absolute millisecond grid, aggregated into 10 ms bins, and the
downlink transport-block size is forecast 1, 5 and 15 bins ahead (10, 50 and 150 ms).

## What is compared

| model | description |
| --- | --- |
| persistence | the naive floor, `y(t+h) = y(t)` |
| ridge | ridge regression on the flattened 10-step window of the 7-feature input vector |
| ESN | echo state network, tuned reservoir, ridge readout |
| LSM | leaky integrate-and-fire reservoir (Dale-respecting E/I, row-balanced), membrane readout |
| LSM, recurrence off | the same LSM with `recurrent_scale = 0` — a matched ablation |
| LSTM | 5 stacked LSTM layers of 64 units, direct per-horizon, best-validation checkpoint |

## The protocol

The benchmark is deliberately rigid, because the effects being measured are small.

Traffic is cut into one-hour blocks, each labelled by its load tercile (low / medium / high) and
grouped by the start date of the parent capture run. Twelve group-dates form the development set
(27 blocks, three folds split by date), and four dates are held out as the final test (11 blocks:
7 high, 3 low, 1 medium). Blocks never straddle a run boundary, and no window or target crosses a
block edge.

Inputs and targets are MinMax-scaled with statistics taken from the training blocks only; anchors sit
on a deterministic stride-10 grid after a 100-bin washout, identical for every model and horizon.
Reservoir states are recomputed per fold, since the scaler differs per fold.

The primary metric is per-block and per-horizon. For block `b`, horizon `h` and seed `s`,

```text
e[b,h,s] = RMSE in the training-MinMax space of the downlink target
R[h,s]   = mean over the 11 test blocks of e[b,h,s]
R_macro  = mean over horizons of R[h,s]
```

Averaging over blocks rather than over load strata matters: the test set holds a single medium block,
which a load-macro would weight at one third. The load breakdown is kept, but as a diagnostic.

Everything that enters the final table — configurations, seed policy, metric — was frozen in
[`reports/tti_final_freeze.md`](reports/tti_final_freeze.md) before the test was read, and the
protocol, the freeze document and the evaluation harness are hashed in
[`reports/tti_final_freeze.sha256`](reports/tti_final_freeze.sha256):

```bash
sha256sum -c reports/tti_final_freeze.sha256
```

## Result

Held-out test, mean over reservoir seeds 0-4 (persistence and ridge are deterministic):

| model | h=1 | h=5 | h=15 | R_macro | gain over persistence |
| --- | --- | --- | --- | --- | --- |
| persistence | 0.002768 | 0.003787 | 0.004360 | 0.003638 | — |
| ESN | 0.002489 | 0.003126 | 0.003433 | 0.003016 | 17.1% |
| ridge | 0.002498 | 0.003147 | 0.003461 | 0.003035 | 16.6% |
| LSM | 0.002540 | 0.003142 | 0.003448 | 0.003043 | 16.4% |
| LSM, recurrence off | 0.002543 | 0.003171 | 0.003484 | 0.003066 | 15.7% |
| LSTM | 0.002619 | 0.003322 | 0.003747 | 0.003229 | 11.2% |

Three things come out of this.

**Ridge, ESN and LSM occupy one narrow performance band.** They sit within about 0.6% of each other,
all roughly 16-17% better than persistence. The ordering ESN < ridge < LSM is direction-consistent —
it holds on all four held-out dates and on 11 of 11 blocks — but the margins are small, and with only
four independent dates a 4/4 sign pattern is suggestive rather than significant. The honest statement
is that the ESN edges the ridge systematically on this held-out set by roughly half a percent, not
that it wins in general.

**The LSTM trails the band by about 6%**, a substantially larger gap. That result survived a long
sequence of checks, including a faithful Keras reconstruction of the reference architecture. Its
explicit receptive field, however, is only K=10, i.e. 100 ms.

**Removing recurrence from the LSM makes it consistently worse.** The matched ablation costs about
2.3e-5 in `R_macro`, on 5 of 5 seeds, 11 of 11 blocks and 4 of 4 dates, and the penalty grows with the
forecast horizon (about 4e-6 at h=1, 30e-6 at h=5, 36e-6 at h=15) — exactly where memory should matter.
The effect is small, roughly 0.75% relative, but it is the cleanest dynamical signature in the study,
and it reproduces on held-out data.

Two limits are worth stating plainly. The ablation is *matched*, not a perfectly isolated
intervention: each arm has its readout regularisation chosen separately on development data, so two
tuned systems differing in recurrence are compared. And the comparison is not input-controlled — ridge
and LSTM see an explicit 10-step window, while the reservoirs stream the whole block from a per-block
reset. A reservoir has fading memory, not unlimited memory (the tuned ESN has spectral radius 0.85 and
leak 0.37; the selected LSM has `recurrent_scale` 0.054), so the finding is that *these reservoir
configurations add little beyond a linear 10-step window* — not that the traffic lacks longer-range
structure.

The full reading, including the block bootstrap and its date-level correction, is in
[`reports/tti_final_test_results.md`](reports/tti_final_test_results.md).

![forecast curves](reports/figures/tti_final_forecast_grid.png)

At one step ahead every model tracks the trace. At 15 steps the picture separates: persistence simply
reproduces the signal displaced by 150 ms, while the learned models predict a smooth envelope of the
burst. The LSTM damps that envelope the most.

## Install

```bash
conda create -n liquid-traffic python=3.11 -y
conda activate liquid-traffic
pip install -e ".[dev,lstm,search]"
```

TensorFlow is only needed to rerun the Keras replication and conflicts with the torch install in
practice; keep it in a separate environment (`pip install -e ".[keras]"`).

## Reproducing the pipeline

```bash
# 1. scan the raw trace, recover the millisecond phase, find usable runs
python scripts/run_tti_scan.py --raw-dir data/raw/PobleSec_201802/SUPERCOM_PobleSec_201802

# 2. freeze the block manifest (blocks, folds, load terciles, held-out dates)
python scripts/run_tti_freeze_protocol.py

# 3. certify every block against the raw files and cache it at each timeslot
python scripts/run_tti_certify_aggregate.py

# 4. search the reservoirs on development data only
python scripts/run_tti_esn_optuna.py
python scripts/run_tti_lsm_optuna.py --stage 1
python scripts/run_tti_lsm_rerank.py

# 5. matched recurrence ablation, paired over 10 reservoir seeds
python scripts/run_tti_lsm_rec_ablation.py

# 6. the LSTM controls
python scripts/run_tti_lstm_fold_sanity.py
python scripts/run_pimrc_replication_gate.py --T 120 --seeds 0 1 2 3 4   # separate keras env

# 7. the one-shot frozen test, then the statistics on its per-block errors
python scripts/run_tti_final_test.py --eval devcv          # self-validation first
python scripts/run_tti_final_test.py --eval test --seeds 0 1 2 3 4
python scripts/run_tti_final_perblock.py
python scripts/run_tti_block_bootstrap.py

# 8. forecast figure
python scripts/plot_tti_final_forecast.py --block 4 --start 180430 --span 320 --layout grid
```

Step 7 is expensive (about ten hours for five seeds, dominated by the LSTM) and is meant to be run
once. `--eval devcv` runs the identical code path against a held-out development fold and is the
correct way to check changes without touching the test set.

## Layout

```text
src/liquid_traffic/     models (LSM, ESN, LSTM, Keras LSTM) and the timeline reconstruction
scripts/                one script per pipeline stage, in the order listed above
tests/                  unit tests; the timeline suite covers the millisecond phase logic
reports/                frozen manifest, freeze document and hashes, results, figures
```

Raw traces and the large intermediate scan products are not tracked; step 1 regenerates them.

## Notes on the models

The LSM is a current-driven LIF reservoir with a canonical excitatory/inhibitory split obeying Dale's
law. Inhibitory gains are set per postsynaptic row so that each row of the recurrent matrix sums to
zero, which removes a common-mode loop that otherwise destabilises the reservoir once the membrane is
made fast. Time constants are specified in milliseconds and converted to timesteps, and the input gain
is normalised so that the membrane's steady-state amplitude does not change when `tau_mem` is retuned.
The readout uses the membrane block of the state vector.

The reference LSTM follows the published architecture (five layers of 64 units, one feedforward hidden
layer, Adam at 1e-3, MAE loss, 100 epochs). Where the source is ambiguous, the choice made here and the
evidence for it are recorded in
[`reports/pimrc2018_lstm_replication_contract.md`](reports/pimrc2018_lstm_replication_contract.md).
For the final table it is trained in two phases so that it is not handicapped relative to the other
models: the optimiser-step budget is selected on a development split, then the network is retrained
from scratch on the full development set for that many steps.
