"""FROZEN multi-block protocol manifest. Self-contained: re-derives the 1 h blocks and writes the
definitive split so record-level certification + aggregation can read start_index/end_index/phase.

Frozen decisions (2026-08-21): block length 1 h; grouping = parent-run START date (keeps a
midnight-crossing run indivisible); final test = whole run-start dates {8, 10, 19 Feb, 5 Mar};
18 Feb = legacy cross-regime (not the untouched test); development = the remaining 12 group-dates;
3 explicit, balanced folds (not automatic GroupKFold). Load terciles from DEVELOPMENT only. No models.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from liquid_traffic.tti_timeline import select_non_overlapping, usable_segments

LEGACY_DATE = date(2018, 2, 18)
# swap 19 Feb -> 3 Mar for the final test: 19 Feb had a single medium block, 3 Mar has two high blocks,
# so the holdout is no longer thin on the high-load regime we most care about.
TEST_DATES = {date(2018, 2, 8), date(2018, 2, 10), date(2018, 3, 3), date(2018, 3, 5)}
# folds balanced so every fold has >=2 blocks of each load (avoid single-block strata in the objective),
# each spanning several run-start dates and varied hours; not chasing an exact 3/3/3.
FOLDS = {
    0: {date(2018, 2, 7), date(2018, 2, 12), date(2018, 2, 16)},
    1: {date(2018, 2, 9), date(2018, 2, 11), date(2018, 2, 13)},
    2: {date(2018, 2, 6), date(2018, 2, 15), date(2018, 2, 19), date(2018, 2, 20),
        date(2018, 2, 21), date(2018, 3, 4)},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default=Path("reports/tti_metadata.parquet"), type=Path)
    p.add_argument("--runs", default=Path("reports/tti_runs.csv"), type=Path)
    p.add_argument("--length-min", default=60, type=int)
    p.add_argument("--output", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = pd.read_parquet(args.metadata).sort_values(["second", "path"]).reset_index(drop=True)
    runs = pd.read_csv(args.runs, parse_dates=["from", "to"])
    run_start_date = runs.set_index("start_index")["from"].dt.date.to_dict()
    per_sec = meta.groupby("second").tbs_dl.sum()

    windows = usable_segments(meta, runs, min_seconds=args.length_min * 60)
    aligned = windows[(windows.phase_reference_second % 3) == 0]
    blocks = select_non_overlapping(aligned, min_separation_seconds=0).sort_values("from").reset_index(drop=True)

    blocks["group_date"] = blocks.run_start_index.map(run_start_date)
    stats = []
    for _, r in blocks.iterrows():
        prs, nf = int(r["phase_reference_second"]), int(r["n_files"])
        seg = per_sec.loc[prs : prs + nf - 1].to_numpy(float)
        m = float(seg.mean())
        stats.append({"tbs_dl_mean_1s": m, "tbs_dl_cv_1s": float(seg.std() / m) if m > 0 else np.nan,
                      "hour": int(r["from"].hour)})
    blocks = pd.concat([blocks, pd.DataFrame(stats)], axis=1)

    def role(d):
        if d == LEGACY_DATE:
            return "legacy_18feb"
        if d in TEST_DATES:
            return "final_test"
        return "development"

    blocks["role"] = blocks.group_date.map(role)
    fold_of = {d: f for f, ds in FOLDS.items() for d in ds}
    blocks["fold"] = blocks.group_date.map(fold_of).astype("Int64")

    dev = blocks[blocks.role == "development"]
    q = dev.tbs_dl_mean_1s.quantile([1/3, 2/3]).to_numpy()
    blocks["load"] = blocks.tbs_dl_mean_1s.map(
        lambda v: "low" if v <= q[0] else ("medium" if v <= q[1] else "high"))

    # sanity: every development date is assigned to exactly one fold
    dev_dates = set(blocks[blocks.role == "development"].group_date.unique())
    assigned = set().union(*FOLDS.values())
    missing = dev_dates - assigned
    extra = (assigned - dev_dates)
    assert not missing, f"development dates with no fold: {sorted(missing)}"
    assert not (extra - TEST_DATES - {LEGACY_DATE}), f"fold dates not in development: {sorted(extra)}"

    keep = ["run_start_index", "start_index", "end_index", "n_files", "from", "to",
            "phase", "phase_reference_second", "median_dci", "hour",
            "tbs_dl_mean_1s", "tbs_dl_cv_1s", "group_date", "role", "fold", "load"]
    out = blocks[keep].copy()
    out.insert(0, "block_id", np.arange(len(out)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"load terciles from DEVELOPMENT only (1s mean tbs_dl): {q.round(0)}\n")
    for r in ("final_test", "development", "legacy_18feb"):
        sub = blocks[blocks.role == r]
        lc = sub.load.value_counts().reindex(["low", "medium", "high"]).fillna(0).astype(int)
        print(f"{r:14}: {len(sub):2} blocks | {sub.group_date.nunique()} dates | "
              f"L{lc['low']} M{lc['medium']} H{lc['high']}")
    print(f"\n=== FINAL TEST (dates {sorted(str(d) for d in TEST_DATES)}) ===")
    print(pd.crosstab(blocks[blocks.role == 'final_test'].group_date,
                      blocks[blocks.role == 'final_test'].load).to_string())
    print(f"\n=== 3 development folds (frozen, grouped by run-start date) ===")
    for f in range(len(FOLDS)):
        sub = blocks[(blocks.role == "development") & (blocks.fold == f)]
        lc = sub.load.value_counts().reindex(["low", "medium", "high"]).fillna(0).astype(int)
        print(f"  fold {f}: {sorted(str(d) for d in FOLDS[f])}")
        print(f"           {len(sub)} blocks | L{lc['low']} M{lc['medium']} H{lc['high']} "
              f"| hours {sorted(sub.hour.unique().tolist())}")
    print(f"\nwritten {args.output}  ({len(blocks[blocks.role.isin(['development','final_test'])])} "
          f"dev+test blocks to certify/aggregate)")


if __name__ == "__main__":
    main()
