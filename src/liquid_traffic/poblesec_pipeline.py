"""Rebuild the PobleSec 2-minute dataset from the raw PDCCH DCI files.

Raw column layout (dataset README): 0 SFN, 1 subframe, 2 RNTI, 3 direction (1=DL,
0=UL), 4 MCS, 5 RB, 6 TBS bits, ..., 16 correctness score (0..100).

Level 1 keeps a per-direction sum / sum-of-squares / count for every second, so any
window mean or variance can be recomputed at level 2 without re-reading the raw
files. ``audit_against_reference`` compares the result with the published CSV column
by column, merging on the timestamp.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Public-CSV column -> our 2-minute column (verified against data/CSV/PobleSec.csv header).
REFERENCE_TO_OURS = {
    "down": "tb_dl",
    "up": "tb_ul",
    "rnti_count": "rnti_count",
    "mcs_down": "mcs_dl_mean",
    "mcs_down_var": "mcs_dl_nvar",
    "mcs_up": "mcs_ul_mean",
    "mcs_up_var": "mcs_ul_nvar",
    "rb_down": "rb_dl_mean",
    "rb_down_var": "rb_dl_nvar",
    "rb_up": "rb_ul_mean",
    "rb_up_var": "rb_ul_nvar",
}

# per-second schema: per direction (dl=1, ul=0) we keep enough to reconstruct any
# window mean/variance at level 2 without the raw files.
PER_SECOND_COLUMNS = [
    "timestamp", "n_dci", "n_corrupted", "n_out_of_domain", "rnti_distinct",
    "tb_dl_sum", "tb_ul_sum",
    "rb_dl_sum", "rb_dl_sumsq", "rb_dl_n", "rb_ul_sum", "rb_ul_sumsq", "rb_ul_n",
    "mcs_dl_sum", "mcs_dl_sumsq", "mcs_dl_n", "mcs_ul_sum", "mcs_ul_sumsq", "mcs_ul_n",
]
TWO_MIN_FEATURES = [
    "tb_dl", "tb_ul",
    "rb_dl_mean", "rb_dl_nvar", "rb_ul_mean", "rb_ul_nvar",
    "mcs_dl_mean", "mcs_dl_nvar", "mcs_ul_mean", "mcs_ul_nvar",
    "rnti_count",
]


@dataclass(frozen=True)
class PoblesecConfig:
    # The reference applies no correctness-score filter; 0 disables the rule. Dropping
    # correctness < 100 would remove 70% of the downlink TBS.
    corrupted_below_correctness: int = 0
    corrupted_handling: str = "drop_dci"    # drop_dci | zero_tbs | zero_all
    tbs_field: int = 6
    # ~0.04% of records decode to impossible values (MCS ~ 2**24, RB > 110) while still
    # reporting correctness=100. One is enough to wreck a window's MCS/RB mean.
    validate_domains: bool = True
    mcs_max: int = 31
    rb_max: int = 110
    rnti_max: int = 65535
    # Reserved RNTIs (65534/65535) are broadcast/paging, not user traffic.
    exclude_rnti_at_least: int | None = None

    tb_window_agg: str = "sum"              # sum | mean
    rb_mcs_mean_over: str = "dci"           # over the DCIs, or over 1000 TTIs/s including zeros
    # rb = sum(RB) / (TTIs in the window * PRB capacity); 100 PRB is the 20 MHz LTE cell.
    rb_normalization: str = "utilization"   # utilization | dci_mean
    rb_capacity: int = 100
    tti_per_second: int = 1000
    rb_tti_basis: str = "observed"          # observed | nominal
    variance_metric: str = "var"            # var | cv2 | var_over_max | var_over_range
    variance_source: str = "dci"            # pooled over DCIs | var of the per-second means
    rnti_count: str = "distinct_per_second_sum"  # sum | mean of the per-second distinct counts

    # The reference keeps every 2-minute slot, averaging over whatever seconds are present.
    window_seconds: int = 120
    min_coverage: float = 0.0
    drop_windows_with_missing_variable: bool = False
    exclude_edge_windows: bool = False

    def validate(self) -> None:
        allowed = {
            "corrupted_handling": {"drop_dci", "zero_tbs", "zero_all"},
            "tb_window_agg": {"sum", "mean"},
            "rb_mcs_mean_over": {"dci", "tti"},
            "variance_metric": {"var", "cv2", "var_over_max", "var_over_range"},
            "variance_source": {"dci", "per_second_mean"},
            "rnti_count": {"distinct_per_second_sum", "distinct_per_second_mean"},
            "rb_normalization": {"utilization", "dci_mean"},
            "rb_tti_basis": {"observed", "nominal"},
        }
        for name, options in allowed.items():
            if getattr(self, name) not in options:
                raise ValueError(f"{name} must be one of {sorted(options)}, got {getattr(self, name)!r}.")
        if not (0.0 <= self.min_coverage <= 1.0):
            raise ValueError("min_coverage must be in [0, 1].")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")


def timestamp_from_filename(path: str | Path) -> datetime:
    """'20180206121416_output.txt' -> 2018-02-06 12:14:16. Filenames are the clock."""

    return datetime.strptime(Path(path).name.split("_")[0], "%Y%m%d%H%M%S")


# ---------------------------------------------------------------- level 1
def build_per_second(raw_dir: str | Path, config: PoblesecConfig, *, start_index: int = 0, n_files: int = 1800, pattern: str = "*_output.txt") -> pd.DataFrame:
    """Raw DCI files (one per wall-clock second) -> one row per second."""

    config.validate()
    files = sorted(Path(raw_dir).glob(pattern))[start_index : start_index + n_files]
    if not files:
        raise ValueError(f"No trace files under {raw_dir} at start_index={start_index}.")

    rows = []
    for path in files:
        n_dci = n_corrupted = n_out_of_domain = 0
        rnti = set()
        tb = {1: 0.0, 0: 0.0}
        rb_sum = {1: 0.0, 0: 0.0}; rb_sq = {1: 0.0, 0: 0.0}; rb_n = {1: 0, 0: 0}
        mcs_sum = {1: 0.0, 0: 0.0}; mcs_sq = {1: 0.0, 0: 0.0}; mcs_n = {1: 0, 0: 0}
        for ln in open(path):
            f = ln.split()
            if len(f) < 17:
                continue
            n_dci += 1
            direction = int(f[3])
            if direction not in (0, 1):
                continue
            if config.exclude_rnti_at_least is not None and int(f[2]) >= config.exclude_rnti_at_least:
                continue
            if config.validate_domains and not (
                0 <= int(f[4]) <= config.mcs_max
                and 0 <= int(f[5]) <= config.rb_max
                and 0 <= int(f[2]) <= config.rnti_max
                and int(f[config.tbs_field]) >= 0
            ):
                n_out_of_domain += 1
                continue
            corrupted = config.corrupted_below_correctness > 0 and int(f[16]) < config.corrupted_below_correctness
            if corrupted:
                n_corrupted += 1
                if config.corrupted_handling == "drop_dci":
                    continue
            zero_all = corrupted and config.corrupted_handling == "zero_all"
            zero_tbs = corrupted and config.corrupted_handling in ("zero_tbs", "zero_all")
            rnti.add(int(f[2]))
            tbs = 0.0 if zero_tbs else float(f[config.tbs_field])
            rb = 0.0 if zero_all else float(f[5])
            mcs = 0.0 if zero_all else float(f[4])
            tb[direction] += tbs
            rb_sum[direction] += rb; rb_sq[direction] += rb * rb; rb_n[direction] += 1
            mcs_sum[direction] += mcs; mcs_sq[direction] += mcs * mcs; mcs_n[direction] += 1
        rows.append(
            (
                timestamp_from_filename(path), n_dci, n_corrupted, n_out_of_domain, len(rnti),
                tb[1], tb[0],
                rb_sum[1], rb_sq[1], rb_n[1], rb_sum[0], rb_sq[0], rb_n[0],
                mcs_sum[1], mcs_sq[1], mcs_n[1], mcs_sum[0], mcs_sq[0], mcs_n[0],
            )
        )
    frame = pd.DataFrame(rows, columns=PER_SECOND_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


# ---------------------------------------------------------------- level 2
def _normalize_variance(var: float, mean: float, peak: float, rng: float, metric: str) -> float:
    if not np.isfinite(var):
        return float("nan")
    if metric == "var":
        return var
    if metric == "cv2":
        return var / (mean * mean) if abs(mean) > 1e-12 else 0.0
    if metric == "var_over_max":
        return var / peak if peak > 1e-12 else 0.0
    return var / rng if rng > 1e-12 else 0.0


def _window_mean_var(g: pd.DataFrame, direction: str, kind: str, config: PoblesecConfig) -> tuple[float, float]:
    """Return (mean, normalized-variance) of RB or MCS over one 2-minute window."""

    s = g[f"{kind}_{direction}_sum"].to_numpy(dtype=np.float64)
    sq = g[f"{kind}_{direction}_sumsq"].to_numpy(dtype=np.float64)
    n = g[f"{kind}_{direction}_n"].to_numpy(dtype=np.float64)
    total_n = float(n.sum())

    # With no DCI in this direction RB utilization is still 0, while the MCS mean is
    # undefined. The reference reports exactly that: rb_up = 0, mcs_up = NaN.
    if kind == "rb" and config.rb_normalization == "utilization":
        seconds = len(g) if config.rb_tti_basis == "observed" else config.window_seconds / 1.0
        ttis = float(seconds) * config.tti_per_second
        denom = ttis * config.rb_capacity
        per_sec = np.divide(s, 1.0) / (config.tti_per_second * config.rb_capacity)  # per-second utilization
        mean = float(s.sum()) / denom if denom > 0 else float("nan")
        var = float(np.var(per_sec)) if len(per_sec) >= 2 else 0.0
        peak = float(np.max(per_sec)) if len(per_sec) else 0.0
        rng = float(per_sec.max() - per_sec.min()) if len(per_sec) else 0.0
        return mean, _normalize_variance(var, mean, peak, rng, config.variance_metric)

    if total_n <= 0:
        return float("nan"), float("nan")

    if config.rb_mcs_mean_over == "tti":
        mean = float(s.sum()) / (len(g) * 1000.0)
    else:
        mean = float(s.sum()) / total_n

    if config.variance_source == "dci":
        # pooled variance over all DCIs in the window
        pooled_mean = float(s.sum()) / total_n
        var = float(sq.sum()) / total_n - pooled_mean * pooled_mean
        peak = rng = float("nan")  # peak/range over DCIs not tracked; only var/cv2 supported for this source
    else:
        per_sec = np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0)
        per_sec = per_sec[np.isfinite(per_sec)]
        var = float(np.var(per_sec)) if len(per_sec) >= 2 else 0.0
        peak = float(np.max(per_sec)) if len(per_sec) else 0.0
        rng = float(per_sec.max() - per_sec.min()) if len(per_sec) else 0.0
        pooled_mean = float(np.mean(per_sec)) if len(per_sec) else 0.0

    return mean, _normalize_variance(var, pooled_mean, peak, rng, config.variance_metric)


def two_minute_windows(per_second: pd.DataFrame, config: PoblesecConfig) -> pd.DataFrame:
    """Every wall-clock-aligned 2-minute window, with a ``status`` giving its keep/drop reason."""

    config.validate()
    if per_second.empty:
        raise ValueError("per_second is empty.")
    w = config.window_seconds
    ps = per_second.copy()
    ps["_bucket"] = (ps["timestamp"].astype("int64") // 1_000_000_000 // w).to_numpy()

    rows = []
    for bucket, g in ps.groupby("_bucket", sort=True):
        n_seconds = len(g)
        row = {"timestamp": pd.Timestamp(int(bucket) * w, unit="s"), "n_seconds": n_seconds}
        divisor = n_seconds if config.tb_window_agg == "mean" else 1.0
        row["tb_dl"] = float(g["tb_dl_sum"].sum()) / divisor
        row["tb_ul"] = float(g["tb_ul_sum"].sum()) / divisor
        for direction in ("dl", "ul"):
            for kind in ("rb", "mcs"):
                mean, nvar = _window_mean_var(g, direction, kind, config)
                row[f"{kind}_{direction}_mean"] = mean
                row[f"{kind}_{direction}_nvar"] = nvar
        distinct = g["rnti_distinct"].to_numpy(dtype=np.float64)
        row["rnti_count"] = float(distinct.sum()) if config.rnti_count == "distinct_per_second_sum" else float(distinct.mean())
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    status = np.full(len(frame), "kept", dtype=object)
    status[frame["n_seconds"].to_numpy() < config.min_coverage * w] = "low_coverage"
    if config.drop_windows_with_missing_variable:
        missing = frame[TWO_MIN_FEATURES].isna().any(axis=1).to_numpy()
        status[(status == "kept") & missing] = "missing_variable"
    if config.exclude_edge_windows:
        kept_idx = np.flatnonzero(status == "kept")
        for edge in kept_idx[:1].tolist() + kept_idx[-1:].tolist():
            status[edge] = "edge"
    frame["status"] = status
    return frame


def build_two_minute(per_second: pd.DataFrame, config: PoblesecConfig) -> pd.DataFrame:
    """Per-second series -> the kept, wall-clock-aligned 2-minute feature windows."""

    frame = two_minute_windows(per_second, config)
    frame = frame[frame["status"] == "kept"].reset_index(drop=True)
    frame.insert(0, "window", np.arange(len(frame)))
    return frame[["window", "timestamp", "n_seconds"] + TWO_MIN_FEATURES]


def coverage_report(windows: pd.DataFrame, reference: pd.DataFrame, *, reference_time_col: str = "time", window_seconds: int = 120) -> dict:
    """Coverage over the period the two frames share, with our per-status drop counts.

    ``windows`` is the full ``two_minute_windows`` frame. Counting only the overlap
    matters: outside it, "missing" rows are simply out of range.
    """

    w = windows.copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    r_time = pd.to_datetime(reference[reference_time_col])
    lo = max(w["timestamp"].min(), r_time.min())
    hi = min(w["timestamp"].max(), r_time.max())

    w_in = w[(w["timestamp"] >= lo) & (w["timestamp"] <= hi)]
    r_in = r_time[(r_time >= lo) & (r_time <= hi)]
    ours_kept = set(w_in.loc[w_in["status"] == "kept", "timestamp"])
    ref_set = set(r_in)
    expected = int((hi - lo).total_seconds() // window_seconds) + 1
    return {
        "common_range": [str(lo), str(hi)],
        "expected_slots": expected,
        "reference_windows": int(len(ref_set)),
        "our_kept_windows": int(len(ours_kept)),
        "in_reference_not_ours": int(len(ref_set - ours_kept)),
        "in_ours_not_reference": int(len(ours_kept - ref_set)),
        "our_status_counts": {k: int(v) for k, v in w_in["status"].value_counts().items()},
        "reference_only_timestamps_sample": [str(t) for t in sorted(ref_set - ours_kept)[:10]],
    }


# ---------------------------------------------------------------- caching + manifest
def _source_fingerprint(raw_dir: str | Path, start_index: int, n_files: int, pattern: str) -> dict:
    files = sorted(Path(raw_dir).glob(pattern))[start_index : start_index + n_files]
    return {
        "n_files": len(files),
        "first_file": files[0].name if files else None,
        "last_file": files[-1].name if files else None,
        "total_bytes": int(sum(f.stat().st_size for f in files)),
        "filelist_sha256_16": hashlib.sha256("".join(f.name for f in files).encode()).hexdigest()[:16],
    }


def write_with_manifest(frame: pd.DataFrame, path: str | Path, manifest: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    manifest = {**manifest, "rows": int(len(frame)), "columns": list(frame.columns)}
    with gzip.open(path.with_suffix(path.suffix + ".manifest.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    return path


def build_dataset(raw_dir: str | Path, config: PoblesecConfig, *, start_index: int = 0, n_files: int = 1800, pattern: str = "*_output.txt", cache_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per_second = build_per_second(raw_dir, config, start_index=start_index, n_files=n_files, pattern=pattern)
    two_min = build_two_minute(per_second, config)
    manifest = {"config": asdict(config), "source": _source_fingerprint(raw_dir, start_index, n_files, pattern), "start_index": start_index, "n_files": n_files}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        write_with_manifest(per_second, cache_dir / "poblesec_per_second.parquet", manifest)
        write_with_manifest(two_min, cache_dir / "poblesec_2min.parquet", manifest)
    return per_second, two_min, manifest


# ---------------------------------------------------------------- validation oracle
def audit_against_reference(ours: pd.DataFrame, reference: pd.DataFrame, *, ours_time_col: str = "timestamp", reference_time_col: str = "time", mapping: dict[str, str] = REFERENCE_TO_OURS) -> dict:
    """Per-column agreement with the public CSV, merged on the timestamp.

    Never positional: one extra dropped window would otherwise shift every later row.
    The scale factor (ours ~ factor * reference) separates a units mismatch from a
    wrong formula.
    """

    o = ours.copy()
    o["_t"] = pd.to_datetime(o[ours_time_col]).dt.floor("s")
    # Prefix reference columns so a shared name (e.g. rnti_count) does not collide on merge.
    r = reference.rename(columns={c: f"ref__{c}" for c in reference.columns if c != reference_time_col})
    r = r.copy()
    r["_t"] = pd.to_datetime(reference[reference_time_col]).dt.floor("s")
    merged = o.merge(r, on="_t", how="inner")

    coverage = {
        "n_ours": int(len(o)),
        "n_reference": int(len(r)),
        "n_matched": int(len(merged)),
        "n_ours_only": int(len(o) - len(merged)),
        "n_reference_only": int(len(r) - len(merged)),
        "matched_time_range": [str(merged["_t"].min()), str(merged["_t"].max())] if len(merged) else [None, None],
    }

    rows = []
    for ref_col, our_col in mapping.items():
        if f"ref__{ref_col}" not in r.columns or our_col not in o.columns:
            continue
        a = pd.to_numeric(merged[our_col], errors="coerce").to_numpy(dtype=np.float64)
        b = pd.to_numeric(merged[f"ref__{ref_col}"], errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
            rows.append({"reference": ref_col, "ours": our_col, "n": int(len(a)), "correlation": float("nan"), "median_rel_error": float("nan"), "scale_factor": float("nan"), "median_rel_error_after_scale": float("nan")})
            continue
        # Guard relative to the column's own magnitude: RB utilization is ~1e-8, and a
        # fixed floor would report NaN for a perfectly well-defined scale.
        bb = float(np.dot(b, b))
        scale = float(np.dot(a, b) / bb) if bb > 1e-12 * max(float(np.mean(b * b)), 1e-30) else float("nan")
        denom = np.where(np.abs(b) > 1e-12, np.abs(b), np.nan)
        rows.append(
            {
                "reference": ref_col, "ours": our_col, "n": int(len(a)),
                "correlation": float(np.corrcoef(a, b)[0, 1]),
                "median_rel_error": float(np.nanmedian(np.abs(a - b) / denom)),
                "scale_factor": scale,
                "median_rel_error_after_scale": float(np.nanmedian(np.abs(a - scale * b) / denom)),
            }
        )
    return {"coverage": coverage, "columns": pd.DataFrame(rows)}
