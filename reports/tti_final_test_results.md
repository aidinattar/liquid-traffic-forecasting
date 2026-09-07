# Frozen final-test — results and interpretation

Companion to the pre-registration `reports/tti_final_freeze.md` (hashed in
`reports/tti_final_freeze.sha256`). This file holds the OUTCOME and its reading; it is deliberately
separate so the frozen protocol/harness stay untouched. Raw numbers: `reports/tti_final_test.csv`
(aggregates), `reports/tti_final_test_perblock.csv` (per-block errors, for the bootstrap).

## Result (mean ± std over seeds 0–4, held-out 11 test blocks; primary metric per-block per-horizon R)

| model | h=1 | h=5 | h=15 | R_macro | skill vs persistence |
| --- | --- | --- | --- | --- | --- |
| persistence | 0.002768 | 0.003787 | 0.004360 | 0.003638 | — |
| ESN | 0.002489 | 0.003126 | 0.003433 | 0.003016 | +17.1% |
| Ridge (K=10 window) | 0.002498 | 0.003147 | 0.003461 | 0.003035 | +16.6% |
| LSM | 0.002540 | 0.003142 | 0.003448 | 0.003043 | +16.4% |
| LSM (no recurrence) | 0.002543 | 0.003171 | 0.003484 | 0.003066 | +15.7% |
| LSTM (K=10) | 0.002619 | 0.003322 | 0.003747 | 0.003229 | +11.2% |

The load-macro (medium = 1 block) is a diagnostic only, NOT the headline.

## What the data support

1. **All learned models clearly beat persistence** (~16–17%; the LSTM ~11%). The protocol generalizes
   out-of-sample — real, learnable structure, not overfit.
2. **Ridge, ESN and LSM are one performance cluster.** Gaps are tiny: ESN–Ridge ≈ 0.6%, LSM–Ridge ≈
   0.3%. ESN has the *descriptively lowest* error, but this is NOT yet shown to be robust — the seed std
   (~1e-6) only measures re-initialization stability on these 11 blocks, not between-block/between-day
   variability. **Whether ESN/Ridge/LSM are separable is decided by the paired block bootstrap below.**
3. **The LSTM (K=10) trails the cluster by a substantial ~6%** — not a bug (extensively checked; the
   Keras replication showed the same qualitatively). Its explicit receptive field is only K=10 = 100 ms.
4. **The matched recurrence ablation replicates on held-out data.** R_macro(LSM) − R_macro(rec0) ≈
   −2.3e-5, favouring recurrence on 5/5 seeds, and horizon-increasing (h1 −4e-6, h5 −30e-6, h15 −36e-6) —
   the same signature as development. A small but highly consistent benefit, concentrated where memory
   should matter.

## What the data do NOT support (guard against overclaiming)

- **NOT "ESN robustly wins".** Only "ESN has the lowest test error, within a cluster"; robustness is the
  bootstrap's job.
- **NOT "causal" in the strict sense.** The ablation is *matched*: rec and rec0 each get their readout
  ridge-alpha selected separately on dev, so it compares two optimized systems differing in recurrence,
  not a single-parameter manipulation with everything else literally identical. Valid ablation, but say
  "matched", not "isolated causal".
- **NOT "PobleSec has no long-range temporal structure".** An ESN has *fading* memory (sr≈0.85, leak≈
  0.37 → effective memory ~tens of steps, not the hour); LSM #15 has recurrent_scale≈0.054 (deliberately
  weak). And the comparison is not perfectly input-controlled: Ridge/LSTM see an explicit K=10 window
  while ESN/LSM stream the whole block from a per-block reset. The honest claim is "these reservoir
  configurations add little BEYOND a linear K=10 window", which is about THESE models, not about the
  data's intrinsic long-range dependence.

## Honest one-paragraph summary

On the multi-regime held-out protocol, Ridge, ESN and LSM reach very similar performance and beat
persistence by ~16–17%, while the K=10 LSTM stays behind. The LSM's recurrence provides a small but
highly consistent benefit that grows with the forecast horizon and replicates on the held-out test;
however, it is not enough to make the LSM superior to the strong Ridge/ESN controls. A real dynamical
signature was found and quantitatively bounded — not a "spiking wins" result, but not a null either.

## Paired block bootstrap (block = resampling unit, horizons kept together, 10 000 reps)

`scripts/run_tti_block_bootstrap.py` (10 000 reps) on `reports/tti_final_test_perblock.csv` (which
reproduces the frozen aggregates exactly — integrity check passed for all models). 95% percentile CIs on
ΔR_macro, plus the per-block sign count (more interpretable at n=11).

| comparison | ΔR_macro | 95% CI | A-better blocks | reading |
| --- | --- | --- | --- | --- |
| ESN − Ridge | −1.9e-5 | [−2.35e-5, −1.44e-5] | 11/11 | ESN below Ridge on every block, CI excludes 0 |
| LSM − Ridge | +7.8e-6 | [+0.42e-5, +1.16e-5] | 1/11 | LSM above Ridge on 10/11, CI excludes 0 |
| LSM − ESN | +2.7e-5 | [+2.15e-5, +3.23e-5] | 0/11 | LSM never beats ESN, CI excludes 0 |
| LSM − LSM(no rec) | −2.3e-5 | [−3.02e-5, −1.62e-5] | 11/11 | recurrence helps on every block, CI excludes 0 |
| LSTM − Ridge | _pending (needs LSTM per-block extraction, ~7h)_ | | | obviously separated (~6%) |

Per-horizon recurrence (LSM − rec0), all CIs exclude 0 and grow with horizon:
h=1 −3.6e-6 [−4.7e-6, −2.3e-6] · h=5 −29.5e-6 [−40.4e-6, −18.2e-6] · h=15 −36.4e-6 [−46.7e-6, −27.1e-6].

**Refined reading.** The gaps are TINY in magnitude (~0.3–0.6%) but **sign-consistent across all 11
blocks and all three load regimes**: the ordering **ESN < Ridge < LSM < LSM(no recurrence)** holds
block-by-block, so it is systematic, not seed- or block-noise. The block-bootstrap CIs exclude 0 because
pairing cancels the large between-block variance, leaving a small but consistent per-block difference.
So the earlier "one indistinguishable cluster" is too weak: in ABSOLUTE terms the four sit in a ~0.6%
band, but the ORDERING within that band is consistent. **Caveat (important):** the 11 blocks come from
only 4 run-dates; the bootstrap/sign-count measure stability across these held-out blocks, NOT
population significance — blocks within a day may be correlated (effective N closer to the number of
days than 11). The cross-regime agreement (high/low/medium all concur) strengthens it, but this is not
a claim that ESN beats Ridge on all of PobleSec. Report as "ESN systematically edges Ridge on the
held-out set by ~0.6%", and "LSM recurrence gives a small, consistent, horizon-increasing improvement
(11/11 blocks)".

## Date-level aggregation (the honest inferential view; the block bootstrap is only descriptive)

The 11 test blocks come from **only 4 run-start dates** (08 Feb: 4 high; 10 Feb: 1 low/1 high/1 medium;
03 Mar: 2 high; 05 Mar: 2 low), so the block bootstrap treats correlated observations as independent and
its CIs are over-optimistic. Aggregating the paired per-block differences to the 4 dates (equal weight
per date):

| comparison | 08 Feb | 10 Feb | 03 Mar | 05 Mar | mean of 4 dates | dates favouring A | (blocks) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ESN − Ridge | −2.48 | −1.28 | −1.65 | −2.00 | −1.85e-5 | 4/4 | 11/11 |
| LSM − Ridge | +0.37 | +1.29 | +0.98 | +0.65 | +0.82e-5 | 0/4 | 1/11 |
| LSM − ESN | +2.84 | +2.57 | +2.62 | +2.65 | +2.67e-5 | 0/4 | 0/11 |
| LSM − LSM(no rec) | −1.88 | −1.61 | −4.14 | −2.43 | −2.52e-5 | 4/4 | 11/11 |

(units ×10⁻⁵.) Recurrence by horizon, date-aggregated: h1 −3.5e-6, h5 −32.9e-6, h15 −39.1e-6 — 4/4 dates
at every horizon, growing. The ordering ESN < Ridge < LSM and the recurrence benefit hold on all four
dates, INCLUDING an all-high date (08 Feb) and an all-low date (05 Mar), so it is not a single-regime
artefact. **But with n=4 dates there is no strong significance**: a 4/4 sign test gives p ≈ 0.0625
(one-sided). This is a direction-consistent signal, not a population-significant one; the block bootstrap
above stays a descriptive sensitivity analysis, not the primary inferential CI. Paper wording: *"Across
the four held-out run-dates, ESN consistently edges Ridge and the LSM's recurrence consistently reduces
error (4/4 dates, ~0.6–0.8%), a direction-consistent effect whose population significance is limited by
the small number of independent dates."*

## Legitimate post-hoc follow-ups (development-only, do NOT reopen this table)

- LSTM context length K ∈ {10, 50, 200}: the K=10 receptive field (100 ms) is the one lever that could
  move the LSTM; must be declared post-hoc and dev-only. (many-to-many is an output/objective change, not
  a memory change — not the right test for "using dynamics".)
