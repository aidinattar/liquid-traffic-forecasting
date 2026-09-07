"""Record-level certification + aggregation of the 38 frozen dev+test blocks. No models.

For every development and final-test block in the frozen manifest (reports/tti_protocol_frozen.csv):
  1. re-read its raw DCI files and place every record on the block's own phase (place_records);
  2. CERTIFY: 0 unplaceable, files in order, and TBS conserved vs the scan's per-file sums;
  3. aggregate to the full S(T) at T in {10,30,60,120} ms with conservation asserts;
  4. cache one parquet per (block, T) and a summary row.

The manifest SHA256 is recorded so the cache is tied to the exact frozen protocol. Legacy 18 Feb is
skipped here (kept separate). One block at a time to bound memory.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from liquid_traffic.tti_timeline import absolute_bin, parse_dci_file, place_records

TIMESLOTS = (10, 30, 60, 120)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default=Path("reports/tti_metadata.parquet"), type=Path)
    p.add_argument("--manifest", default=Path("reports/tti_protocol_frozen.csv"), type=Path)
    p.add_argument("--out-dir", default=Path("data/interim/poblesec_tti_blocks"), type=Path)
    p.add_argument("--summary", default=Path("reports/tti_coverage_inventory_certified.csv"), type=Path)
    p.add_argument("--roles", nargs="+", default=["development", "final_test"])
    return p.parse_args()


def gather(meta_block: pd.DataFrame, phase: int, phase_ref: int):
    frames, unplaceable, disordered = [], 0, 0
    for row in meta_block.itertuples():
        rec, _ = parse_dci_file(row.path)
        if len(rec) == 0:
            continue
        offset, placeable, ordered = place_records(rec, int(row.second), phase, phase_ref)
        unplaceable += int((~placeable).sum())
        disordered += 0 if ordered else 1
        frames.append(pd.DataFrame({
            "second": int(row.second), "offset_ms": offset, "direction": rec[:, 3],
            "rb": rec[:, 5], "tbs": rec[:, 6], "rnti": rec[:, 2],
        }))
    records = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["second", "offset_ms", "direction", "rb", "tbs", "rnti"])
    return records, unplaceable, disordered


def build_grid(records: pd.DataFrame, phase_ref: int, n_files: int, bin_ms: int) -> pd.DataFrame:
    n = n_files * 1000 // bin_ms
    first = (1000 * phase_ref) // bin_ms
    b = absolute_bin(records.second.to_numpy(), records.offset_ms.to_numpy(), bin_ms) - first
    assert b.min() >= 0 and b.max() < n, "record outside block bins"
    dl = records.direction.to_numpy() == 1
    tbs, rb = records.tbs.to_numpy(float), records.rb.to_numpy(float)
    g = pd.DataFrame({"bin_id": np.arange(first, first + n)})
    g["tbs_dl"] = np.bincount(b, weights=tbs * dl, minlength=n)[:n]
    g["tbs_ul"] = np.bincount(b, weights=tbs * ~dl, minlength=n)[:n]
    g["rb_dl"] = np.bincount(b, weights=rb * dl, minlength=n)[:n]
    g["rb_ul"] = np.bincount(b, weights=rb * ~dl, minlength=n)[:n]
    g["n_msg_dl"] = np.bincount(b, weights=dl.astype(float), minlength=n)[:n]
    g["n_msg_ul"] = np.bincount(b, weights=(~dl).astype(float), minlength=n)[:n]
    g["n_dci"] = np.bincount(b, minlength=n)[:n]
    g["n_rnti"] = pd.Series(records.rnti.to_numpy()).groupby(b).nunique() \
                    .reindex(np.arange(n), fill_value=0).to_numpy()
    g["start_time"] = pd.to_datetime(g.bin_id * bin_ms, unit="ms")
    assert np.isclose(g.tbs_dl.sum(), tbs[dl].sum()) and np.isclose(g.tbs_ul.sum(), tbs[~dl].sum()), \
        "TBS not conserved in binning"
    assert int(g.n_dci.sum()) == len(records), "records lost in binning"
    return g


def main() -> None:
    args = parse_args()
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    print(f"manifest {args.manifest} sha256 {manifest_hash}", flush=True)
    meta = pd.read_parquet(args.metadata).sort_values(["second", "path"]).reset_index(drop=True)
    blocks = pd.read_csv(args.manifest)
    todo = blocks[blocks.role.isin(args.roles)].reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} blocks to certify+aggregate\n", flush=True)

    rows = []
    for r in todo.itertuples():
        mb = meta.iloc[int(r.start_index): int(r.end_index) + 1]
        records, unplaceable, disordered = gather(mb, int(r.phase), int(r.phase_reference_second))
        dl_ok = np.isclose(float(records.tbs[records.direction == 1].sum()), float(mb.tbs_dl.sum()))
        ul_ok = np.isclose(float(records.tbs[records.direction == 0].sum()), float(mb.tbs_ul.sum()))
        certified = (unplaceable == 0) and (disordered == 0) and dl_ok and ul_ok
        info = {"block_id": int(r.block_id), "role": r.role, "fold": r.fold, "load": r.load,
                "group_date": r.group_date, "n_records": len(records), "unplaceable": unplaceable,
                "files_out_of_order": disordered, "tbs_dl_ok": dl_ok, "tbs_ul_ok": ul_ok,
                "certified": certified, "manifest_sha256": manifest_hash}
        if not certified:
            print(f"  block {r.block_id:2} {r.role:11} REJECTED "
                  f"(unplaceable {unplaceable}, disorder {disordered}, dl {dl_ok}, ul {ul_ok})", flush=True)
            rows.append(info); pd.DataFrame(rows).to_csv(args.summary, index=False)
            continue
        for bin_ms in TIMESLOTS:
            g = build_grid(records, int(r.phase_reference_second), int(r.n_files), bin_ms)
            g.to_parquet(args.out_dir / f"block{int(r.block_id):02d}_T{bin_ms}.parquet", index=False)
            if bin_ms == 120:
                y = g.tbs_dl.to_numpy(); info["cv_dl_120"] = float(y.std() / max(y.mean(), 1e-9))
        print(f"  block {r.block_id:2} {r.role:11} {r.load:6} {r.group_date}  "
              f"{len(records):>8,} rec  cert OK  cv120 {info.get('cv_dl_120', float('nan')):.2f}", flush=True)
        rows.append(info)
        pd.DataFrame(rows).to_csv(args.summary, index=False)

    summ = pd.DataFrame(rows)
    summ.to_csv(args.summary, index=False)
    print(f"\ncertified {int(summ.certified.sum())}/{len(summ)} blocks | "
          f"total records {summ.n_records.sum():,}")
    print(f"written per-block parquets to {args.out_dir} and summary {args.summary}")


if __name__ == "__main__":
    main()
