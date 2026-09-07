#!/usr/bin/env python
"""Scan the whole trace once, then find every maximal run with a determined millisecond phase.

Sampling probes cannot answer "does a clean three-hour run exist" — one can sit entirely between
two probes. Every file is read once, only per-file metadata is kept, and the runs come from that.

Nothing is filtered or corrected here, and no forecaster is fitted. The thresholds are integrity
thresholds, calibrated on timeline statistics alone; the sensitivity sweep at the end shows whether
the long runs exist because of the data or because of a threshold.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from liquid_traffic.tti_timeline import (
    MIN_INFORMATIVE_FRAC,
    MIN_MEDIAN_DCI,
    MIN_SEGMENT_SECONDS,
    SCAN_COLUMNS,
    TTIS_PER_SECOND,
    find_runs,
    scan_file,
    usable_segments,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default=Path("data/raw/PobleSec_201802/SUPERCOM_PobleSec_201802"), type=Path)
    p.add_argument("--workers", default=14, type=int)
    p.add_argument("--limit", default=0, type=int)
    p.add_argument("--metadata", default=Path("reports/tti_metadata.parquet"), type=Path)
    p.add_argument("--runs", default=Path("reports/tti_runs.csv"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(str(p) for p in args.raw_dir.glob("*_output.txt"))
    if args.limit:
        files = files[: args.limit]
    print(f"scanning {len(files):,} files with {args.workers} workers")

    with Pool(args.workers) as pool:
        rows = pool.map(scan_file, files, chunksize=512)
    meta = pd.DataFrame(rows, columns=SCAN_COLUMNS)
    assert len(meta) == len(files), "a file was lost in the scan"
    meta = meta.sort_values(["second", "path"]).reset_index(drop=True)
    assert meta.second.is_monotonic_increasing
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(args.metadata, index=False)
    print(f"written {args.metadata}  ({len(meta):,} rows)\n")

    live = meta[meta.n_records > 0]
    print("=== what the trace looks like ===")
    print(f"  files with no time-admissible record : {(meta.n_records == 0).sum():,}")
    print(f"  duplicated seconds                   : {int(meta.second.duplicated().sum()):,}")
    print(f"  missing seconds                      : "
          f"{int(meta.second.max() - meta.second.min() + 1 - meta.second.nunique()):,}")
    print(f"  records the benchmark admits but the timeline cannot (bad SFN/subframe): "
          f"{int(meta.invalid_time.sum()):,} of {int(meta.benchmark_admitted.sum()):,} "
          f"({meta.invalid_time.sum() / max(meta.benchmark_admitted.sum(), 1):.4%})")
    print(f"  files out of order                   : {int((~live.monotone).sum()):,} "
          f"({float((~live.monotone).mean()):.3%})")
    print(f"  files spanning >= 1000 TTIs (cannot be one second, whatever the phase): "
          f"{int((live.span >= TTIS_PER_SECOND).sum()):,} ({float((live.span >= TTIS_PER_SECOND).mean()):.2%})")
    print(f"  median arc span                      : {float(live.span.median()):.0f} of 1000 TTIs "
          f"-> a single second leaves ~{1000 - int(live.span.median())} candidate ms")

    runs = find_runs(meta)
    runs.to_csv(args.runs, index=False)
    print(f"\n=== {len(runs):,} maximal runs with a common phase ===")
    print(runs.hours.describe(percentiles=[0.5, 0.9, 0.99]).round(3).to_string())
    print(f"\ntime inside a run: {runs.n_files.sum() / 3600:.1f} h of {len(meta) / 3600:.1f} h scanned")
    print(f"runs pinning the phase to a single millisecond: "
          f"{int((runs.phase_ambiguity_ms == 1).sum()):,} of {len(runs):,}")

    # Second stage. Coverage and density are not monotone under inclusion, so they cannot be
    # applied to a maximal run and left there: an eight-hour run whose first two hours are sparse
    # would be rejected whole, and the six clean hours inside it would never be considered.
    segments = usable_segments(meta, runs)
    segments.to_csv(args.runs.with_name("tti_segments.csv"), index=False)
    print(f"\n=== usable segments (>= {MIN_SEGMENT_SECONDS/3600:.0f} h, phase pinned to 1 ms, "
          f"informative >= {MIN_INFORMATIVE_FRAC:.0%}, DCI/s >= {MIN_MEDIAN_DCI}): {len(segments)} ===")
    if len(segments):
        print(segments[["from", "to", "hours", "median_dci", "informative_frac",
                        "phase", "phase_reference_second"]].round(3).to_string(index=False))
    else:
        print("none. The longest runs with an unambiguous phase were:")
        pinned = runs[runs.phase_ambiguity_ms == 1]
        print(pinned.nlargest(10, "hours")[["from", "to", "hours", "median_dci",
                                            "informative_frac"]].round(3).to_string(index=False))

    print("\n=== sensitivity of the integrity thresholds (no forecaster has been fitted) ===")
    print(f"  {'weak_arc':>9} {'max_weak':>9} {'amb_ms':>7} | {'runs':>6} {'hours':>9} {'longest':>9}")
    for weak_arc in (300, 500, 700):
        for max_weak in (0, 2, 5, 10):
            r = find_runs(meta, weak_arc=weak_arc, max_consecutive_weak=max_weak)
            for amb in (1, 10):
                seg = usable_segments(meta, r, weak_arc=weak_arc, max_phase_ambiguity=amb)
                longest = float(seg.hours.max()) if len(seg) else 0.0
                total = float(seg.n_files.sum() / 3600) if len(seg) else 0.0
                print(f"  {weak_arc:>9} {max_weak:>9} {amb:>7} | {len(seg):>6} "
                      f"{total:>9.1f} {longest:>9.2f}", flush=True)

    print(f"\nwritten {args.runs}")


if __name__ == "__main__":
    main()
