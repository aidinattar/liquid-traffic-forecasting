# Frozen multi-block benchmark protocol (PobleSec TTI)

**Frozen 2026-08-21. Do not change any split after seeing model performance.**

Manifest: `reports/tti_protocol_frozen.csv`
SHA256: `ab96e88d28ffbf73ad38288611c5577c8c053813d6f2f1da5310224442b6acdc`

Every experiment downstream of this protocol must record this hash. If the manifest changes, the hash
changes and the protocol is a different one.

## Splits

- **Block length:** 1 hour (3600 one-second files), grid-aligned (`phase_reference_second % 3 == 0`).
- **Grouping unit:** the parent run's START date (a run crossing midnight stays indivisible in one
  group; e.g. run 597644 spans 12 Feb 22:40 → 13 Feb 03:00 and is grouped under 12 Feb).
- **Development:** 27 blocks over 12 group-dates, load balance L9 / M9 / H9.
- **Final test (held out until the very end, one-shot):** dates {8 Feb, 10 Feb, 3 Mar, 5 Mar},
  11 blocks, load L3 / M1 / H7 (high-heavy by design — a multi-regime held-out benchmark with strong
  high-load presence, NOT a representative sample of the natural PobleSec distribution).
- **Legacy:** 18 Feb (7 blocks) kept as a separate cross-regime evaluation, already observed many
  times — NOT the untouched final test.

### Three fixed development folds (GroupKFold by run-start date)

| fold | group-dates | blocks | L/M/H |
| --- | --- | --- | --- |
| 0 | 7, 12, 16 Feb | 12 | 5/3/4 |
| 1 | 9, 11, 13 Feb | 8 | 2/4/2 |
| 2 | 6, 15, 19, 20, 21 Feb, 4 Mar | 7 | 2/2/3 |

Every fold has ≥2 blocks of each load. The 12 Feb group (8 blocks, indivisible midnight run) makes
fold 0 larger; acceptable.

## Load strata

Terciles of per-block 1 s-resolution `tbs_dl` mean, **fit on the development pool only** and then used
to label every block (dev and test). **Frozen edges:** low ≤ 2031869 < medium ≤ 2742212 < high.
These thresholds are never recomputed using the final test.

## Objective (Optuna, on development, out-of-fold)

Out-of-fold: each development block is predicted once, when its fold is the validation fold. Because
each fold fits its own MinMax scaler on its own training fold, per-fold normalized errors are NOT in a
common numeric scale, so predictions are NOT concatenated. Instead, per-block RMSE is macro-averaged:

    e_{b,h}   = RMSE_MinMax(block b, horizon h),  block b scored with ITS fold's train-fit scaler
    E_{r,h}   = (1/|B_r|) * sum_{b in B_r} e_{b,h}          for regime r in {low, medium, high}
    J         = (1/3) * sum_{r in {L,M,H}} (1/3) * sum_{h in {1,5,15}} E_{r,h}

This weights each load regime equally and prevents the large 12 Feb fold from dominating by sample
count. Lower J is better.

## Final-test metrics

- **Primary:** RMSE per horizon h ∈ {1,5,15} over all test blocks, plus a per-block macro-average (so
  no single block dominates by window count); model comparison persistence / Ridge / ESN / LSTM /
  LSM rec=0 / LSM.
- **Secondary / diagnostic:** per-load (L/M/H) breakdown and persistence skill per regime.
- The L/M/H macro-average is **NOT** a headline metric on the test (M has a single block; giving it a
  third of the final result would be meaningless). The load macro is a development objective only,
  where L/M/H = 9/9/9.

## Data / modelling constraints (frozen)

- No K-lag input window and no horizon-h target may cross a block boundary.
- LSM and ESN reservoirs are RESET at the start of every block; any washout is discarded per block.
- MinMax scalers are fit on the training-fold blocks only and applied to validation/test unchanged,
  with **no clipping** to [0,1].
- Load thresholds are determined from development and never recomputed on the final test.
