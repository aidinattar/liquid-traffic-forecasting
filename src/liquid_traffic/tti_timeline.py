"""The millisecond timeline of the raw PDCCH trace. This is the only active implementation.

`ms_timeline` and `ms_aggregation` resolved the phase on the frame counter (Z_1024). That is a
10 ms timeline wearing a 1 ms label: a one-second file need not open on subframe 0, so a window
from (frame 100, subframe 5) to (frame 200, subframe 4) is a perfectly good second touching 101
distinct SFNs, and a frame-level model calls it impossible while leaving the subframe offset
undetermined. Everything here works on the TTI counter instead:

    u = 10 * (SFN mod 1024) + subframe,          u in Z_10240   (a 10.24 s cycle)
    a file at wall-clock second s admits phase f iff, for every record,
        (u - (f + 1000 * (s - s_ref))) mod 10240 < 1000

The records of one file occupy a minimal circular arc [a, a+span]; the phases that place them all
form a contiguous arc of length 1000 - span. A run of files is consistent exactly while the
intersection of those arcs is non-empty, and the intersection is what pins the phase — the median
file covers 958 of 1000 TTIs, so no single second determines it alone, but a few consecutive ones
do.

Runs are found with a sliding window, not greedily. A greedy pass that restarts on the file which
empties the intersection loses genuinely maximal runs: with A admitting {0}, B admitting {0,1} and
C admitting {1}, the maximal runs are [A,B] and [B,C], and a greedy pass returns [A,B] and [C].
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SFN_MODULO = 1024
TTIS_PER_SECOND = 1000
TTI_MODULO = SFN_MODULO * 10          # 10240 TTIs = 10.24 s
N_FIELDS = 17
MCS_MAX, RB_MAX, RNTI_MAX = 31, 110, 65535
SUBFRAME_MAX = 9

# Calibrated on timeline-integrity statistics only, before any forecaster was fitted or scored.
WEAK_ARC = TTIS_PER_SECOND // 2       # a file constraining the phase by less than half a second
MAX_CONSECUTIVE_WEAK = 5
MAX_PHASE_AMBIGUITY = 10              # the run must determine the phase to within 10 ms
BIN_MS = 120

_FULL = (1 << TTI_MODULO) - 1


# ---------------------------------------------------------------- parsing (one shared rule)


@dataclass(frozen=True)
class ParseCounts:
    lines: int
    malformed: int          # fewer than 17 fields, or a field that is not an integer
    out_of_domain: int      # the radio domains the certified per-second pipeline checks
    invalid_time: int       # SFN < 0 or subframe outside 0..9 — the per-second pipeline never
                            # looks at these fields, so it admits such rows; the timeline cannot
    admitted: int           # passed the radio domains AND has usable time fields
    benchmark_admitted: int # passed the radio domains, whatever the time fields say


def parse_dci_file(path: str | Path) -> tuple[np.ndarray, ParseCounts]:
    """(n, 7) of SFN, subframe, RNTI, direction, MCS, RB, TBS — plus what was rejected and why.

    The radio-domain rule is the certified per-second pipeline's, and `benchmark_admitted` counts
    exactly what that pipeline would have taken. The time fields are checked separately: a row with
    subframe 10 is fine for a per-second aggregate, which never reads it, but on the TTI counter
    `10 * sfn + 10` silently becomes the next frame and looks like a valid instant. Those rows are
    counted, not mixed in.
    """

    records = []
    lines = malformed = out_of_domain = invalid_time = benchmark_admitted = 0
    with open(path) as handle:
        for line in handle:
            lines += 1
            f = line.split()
            if len(f) < N_FIELDS:
                malformed += 1
                continue
            try:
                sfn, sub, rnti, direction = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                mcs, rb, tbs = int(f[4]), int(f[5]), int(f[6])
            except ValueError:
                malformed += 1
                continue
            if direction not in (0, 1) or not (
                0 <= mcs <= MCS_MAX and 0 <= rb <= RB_MAX and 0 <= rnti <= RNTI_MAX and tbs >= 0
            ):
                out_of_domain += 1
                continue
            benchmark_admitted += 1
            if sfn < 0 or not (0 <= sub <= SUBFRAME_MAX):
                invalid_time += 1
                continue
            records.append((sfn, sub, rnti, direction, mcs, rb, tbs))

    array = np.array(records, dtype=np.int64) if records else np.zeros((0, 7), dtype=np.int64)
    counts = ParseCounts(lines, malformed, out_of_domain, invalid_time, len(array), benchmark_admitted)
    return array, counts


def file_second(path: str | Path) -> int:
    """Wall-clock second from the filename, read as naive and never through the local timezone.

    `datetime.strptime(...).timestamp()` interprets a naive datetime in the machine's timezone, so
    the same trace would key on different epochs in Barcelona and in Rome, and the reconciliation
    against the per-second dataset (which stores naive timestamps) would silently miss by an hour.
    """

    parsed = datetime.strptime(Path(path).name.split("_")[0], "%Y%m%d%H%M%S")
    return int(pd.Timestamp(parsed).value // 1_000_000_000)


# ---------------------------------------------------------------- the phase geometry


def tti_coordinate(sfn: np.ndarray, subframe: np.ndarray) -> np.ndarray:
    """Position on the 10.24-second TTI cycle. An SFN past 1023 (OWL's counter runs free between
    re-anchors) means the same instant modulo the cycle."""

    return (10 * (np.asarray(sfn) % SFN_MODULO) + np.asarray(subframe)) % TTI_MODULO


def minimal_arc(values: np.ndarray) -> tuple[int, int]:
    """Start and span of the smallest circular arc containing every value. (-1, -1) if empty."""

    unique = np.unique(np.asarray(values) % TTI_MODULO)
    if len(unique) == 0:
        return -1, -1
    if len(unique) == 1:
        return int(unique[0]), 0
    gaps = np.diff(np.concatenate([unique, unique[:1] + TTI_MODULO]))
    j = int(np.argmax(gaps))
    return int(unique[(j + 1) % len(unique)]), int(TTI_MODULO - gaps[j])


def phase_bits(arc_start: int, span: int, delta: int) -> int:
    """The phases this file admits, as a 10240-bit set.

    A second opening at TTI s contains an arc [a, a+span] iff s lies in [a+span-999, a], an arc of
    length 1000-span. The phase is s shifted back by the 1000 TTIs per second elapsed since the
    reference. An empty file constrains nothing; one spanning 1000 TTIs or more admits nothing.
    """

    if span < 0:
        return _FULL
    length = TTIS_PER_SECOND - span
    if length <= 0:
        return 0
    lo = (arc_start + span - (TTIS_PER_SECOND - 1) - TTIS_PER_SECOND * delta) % TTI_MODULO
    bits = ((1 << length) - 1) << lo
    return ((bits & _FULL) | (bits >> TTI_MODULO)) & _FULL


def lowest_phase(bits: int) -> int:
    return (bits & -bits).bit_length() - 1


# ---------------------------------------------------------------- maximal runs


class _AndQueue:
    """A FIFO of bit sets whose running AND is available in amortised constant time.

    Two stacks with cumulative ANDs: the classic queue-with-aggregate. A sliding window needs to
    drop files from the left when the intersection empties, and recomputing the AND from scratch
    each time would be quadratic.
    """

    def __init__(self) -> None:
        self._front: list[tuple[int, int]] = []
        self._back: list[tuple[int, int]] = []

    def __len__(self) -> int:
        return len(self._front) + len(self._back)

    def push(self, bits: int) -> None:
        running = bits if not self._back else self._back[-1][1] & bits
        self._back.append((bits, running))

    def pop(self) -> None:
        if not self._front:
            while self._back:
                bits, _ = self._back.pop()
                running = bits if not self._front else self._front[-1][1] & bits
                self._front.append((bits, running))
        if self._front:
            self._front.pop()

    def value(self) -> int:
        front = self._front[-1][1] if self._front else _FULL
        back = self._back[-1][1] if self._back else _FULL
        return front & back

    def clear(self) -> None:
        self._front.clear()
        self._back.clear()


def find_runs(meta: pd.DataFrame, weak_arc: int = WEAK_ARC,
              max_consecutive_weak: int = MAX_CONSECUTIVE_WEAK) -> pd.DataFrame:
    """Every maximal stretch of files admitting a common millisecond phase.

    Barriers — a file out of order, a file spanning a whole second, a duplicated second — are
    excluded and cut the run on both sides, so the clean stretches either side of one bad second
    survive as separate candidates. A hole in wall-clock time, or too many consecutive files
    carrying almost no constraint, also ends a run: an unobservable stretch must not bridge two
    tracts whose phases may differ.

    The phase of each run is reported relative to that run's own first second, so it can be applied
    to the segment without knowing where the scan started.
    """

    meta = meta.sort_values("second").reset_index(drop=True)
    second = meta.second.to_numpy()
    n_records = meta.n_records.to_numpy()
    arc_start = meta.arc_start.to_numpy()
    span = meta.span.to_numpy()
    monotone = meta.monotone.to_numpy()
    n = len(meta)

    duplicate = np.zeros(n, dtype=bool)
    if n > 1:
        duplicate[1:] |= second[1:] == second[:-1]
        duplicate[:-1] |= second[1:] == second[:-1]

    runs: list[dict] = []
    queue = _AndQueue()
    base = int(second[0])
    left = 0
    streak = 0

    def emit(lo: int, hi: int, bits: int) -> None:
        if hi < lo or not bits:
            return
        dense = n_records[lo : hi + 1] > 0
        if not dense.any():
            return
        # the phase is fitted against `base`; re-reference it to the run's own first second so a
        # segment can be rebuilt without knowing where the scan started
        phase = (lowest_phase(bits) + TTIS_PER_SECOND * (int(second[lo]) - base)) % TTI_MODULO
        runs.append({
            "start_index": lo, "end_index": hi, "n_files": hi - lo + 1,
            "hours": (hi - lo + 1) / 3600.0,
            "from": pd.to_datetime(second[lo], unit="s"),
            "to": pd.to_datetime(second[hi], unit="s"),
            "phase": phase,
            "phase_reference_second": int(second[lo]),
            "phase_ambiguity_ms": int(bin(bits).count("1")),
            "informative_frac": float(((span[lo : hi + 1] >= weak_arc) & dense).mean()),
            "median_dci": float(np.median(n_records[lo : hi + 1][dense])),
            "empty_files": int((~dense).sum()),
        })

    for i in range(n):
        # A barrier is not a member of any run, and it cuts on both sides so the clean stretches
        # either side of one bad second survive as separate candidates.
        if (not monotone[i]) or span[i] >= TTIS_PER_SECOND or duplicate[i]:
            if len(queue):
                emit(left, i - 1, queue.value())
            queue.clear()
            left, streak = i + 1, 0
            continue

        if len(queue) and second[i] != second[i - 1] + 1:      # a hole in wall-clock time
            emit(left, i - 1, queue.value())
            queue.clear()
            left, streak = i, 0

        weak = n_records[i] == 0 or span[i] < weak_arc
        streak = streak + 1 if weak else 0

        prev_left = left
        prev_bits = queue.value() if len(queue) else 0
        queue.push(phase_bits(int(arc_start[i]), int(span[i]), int(second[i] - base)))

        # Every constraint is downward closed, so each one only ever pushes `left` forward: the
        # window is shrunk by the least it takes, never reset. Resetting on a weak run would throw
        # away the suffix that is still admissible, which is how a greedy pass loses maximal runs.
        while len(queue) > 1 and not queue.value():
            queue.pop()
            left += 1
        if streak > max_consecutive_weak:
            while left < i - max_consecutive_weak + 1:
                queue.pop()
                left += 1

        if left > prev_left:
            emit(prev_left, i - 1, prev_bits)                 # cannot be extended right: maximal

    if len(queue):
        emit(left, n - 1, queue.value())
    return pd.DataFrame(runs)


def _run_bits(meta: pd.DataFrame, lo: int, hi: int) -> int:
    bits = _FULL
    base = int(meta.second.iloc[0])
    for i in range(lo, hi + 1):
        bits &= phase_bits(int(meta.arc_start.iloc[i]), int(meta.span.iloc[i]),
                           int(meta.second.iloc[i]) - base)
    return bits


# ---------------------------------------------------------------- record reconstruction


def place_records(records: np.ndarray, second: int, phase: int, phase_reference_second: int):
    """Millisecond offset of each record inside its second, on the run's own phase.

    Returns (offset, placeable, monotone). Nothing is clipped: a record the phase cannot place is
    flagged. Order is judged on the reconstructed offsets, not on the raw modular counter, which
    reads ... 10238, 10239, 0, 1 ... across the wrap and looks like a jump backwards.
    """

    if len(records) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool), True
    delta = second - phase_reference_second
    start = (phase + TTIS_PER_SECOND * delta) % TTI_MODULO
    u = tti_coordinate(records[:, 0], records[:, 1])
    offset = (u - start) % TTI_MODULO
    placeable = offset < TTIS_PER_SECOND
    ordered = bool(np.all(np.diff(offset[placeable]) >= 0)) if placeable.any() else True
    return offset, placeable, ordered


def absolute_bin(second: np.ndarray, offset_ms: np.ndarray, bin_ms: int = BIN_MS,
                 origin_ms: int = 0) -> np.ndarray:
    """Bin index on one wall-clock grid shared by every segment.

    Indexing bins from the start of each segment would give dev, validation and holdout grids
    offset from one another, so the same instant would fall in a differently aligned bin depending
    on which segment it came from.

    `origin_ms` shifts the grid. gcd(1000, 120) = 40, so only offsets 0..39 give genuinely
    different alignments relative to the second boundary — 0, 40 and 80 are the same alignment.
    The protocol fixes origin_ms = 0; the others exist for a sensitivity check, not for selection.
    """

    absolute = 1000 * np.asarray(second, dtype=np.int64) + np.asarray(offset_ms, dtype=np.int64)
    return (absolute - origin_ms) // bin_ms


def series_quality(frame: pd.DataFrame, target: str) -> dict[str, float | int]:
    """Sparsity and burstiness of an aggregated target, reported alongside every result."""

    y = frame[target].to_numpy(dtype=np.float64)
    mean = float(y.mean()) if len(y) else 0.0
    return {
        "n_bins": int(len(y)),
        "empty_bin_fraction": float((y == 0).mean()) if len(y) else 0.0,
        "mean": mean,
        "median": float(np.median(y)) if len(y) else 0.0,
        "p90": float(np.percentile(y, 90)) if len(y) else 0.0,
        "max": float(y.max()) if len(y) else 0.0,
        "std": float(y.std()) if len(y) else 0.0,
        "cv": float(y.std() / mean) if mean > 0 else float("nan"),
    }


# ---------------------------------------------------------------- usable segments

MIN_MEDIAN_DCI = 100
MIN_INFORMATIVE_FRAC = 0.90
MIN_SEGMENT_SECONDS = 3 * 3600


def scan_file(path: str) -> tuple:
    """One light row per file: enough to segment the trace without holding any record."""

    records, counts = parse_dci_file(path)
    second = file_second(path)
    if counts.admitted == 0:
        return (second, str(path), 0, -1, -1, True, 0.0, 0.0,
                counts.invalid_time, counts.benchmark_admitted)

    u = tti_coordinate(records[:, 0], records[:, 1])
    arc_start, span = minimal_arc(u)
    relative = (u - arc_start) % TTI_MODULO      # order on the arc, not on the raw modular counter
    dl = records[:, 3] == 1
    return (second, str(path), counts.admitted, arc_start, span,
            bool(np.all(np.diff(relative) >= 0)),
            float(records[dl, 6].sum()), float(records[~dl, 6].sum()),
            counts.invalid_time, counts.benchmark_admitted)


SCAN_COLUMNS = ["second", "path", "n_records", "arc_start", "span", "monotone",
                "tbs_dl", "tbs_ul", "invalid_time", "benchmark_admitted"]


def usable_segments(meta: pd.DataFrame, runs: pd.DataFrame,
                    min_seconds: int = MIN_SEGMENT_SECONDS,
                    min_informative: float = MIN_INFORMATIVE_FRAC,
                    min_median_dci: int = MIN_MEDIAN_DCI,
                    weak_arc: int = WEAK_ARC,
                    max_phase_ambiguity: int = 1,
                    require_causal_phase: bool = True) -> pd.DataFrame:
    """Every fixed-length window inside a run that meets the coverage and density bars.

    No merging. Coverage and density are not monotone under inclusion — with a 10-second window at
    90% coverage, the pattern 0 1 1 1 1 1 1 1 1 1 0 yields two valid windows, [0,9] and [1,10],
    whose union spans 11 at 81.8% and fails — so any rule that grows windows into maximal segments
    must decide what to do when the union breaks, and every such rule discards good windows. The
    fixed-length window is the experimental unit; `select_non_overlapping` applies a frozen policy.

    Maximal runs may overlap (that is exactly the case that exposed the old greedy segmenter: A
    admits {0}, B admits {0,1}, C admits {1}, so [A,B] carries phase 0 and [B,C] carries phase 1).
    A window inside the overlap is therefore emitted once per run, with a *different* inherited
    phase each time. Phases are re-referenced to the window's own start and compared: identical
    ones are deduplicated, conflicting ones disqualify the window, because there is no principled
    way to pick between them.

    `require_causal_phase` demands that the phase already be pinned by the files strictly *before*
    the window — the clock is reconstructed from the past, never from the seconds we are about to
    forecast. A window opening on the run's first second has no such prefix and is dropped.
    """

    sort_keys = ["second", "path"] if "path" in meta else ["second"]
    meta = meta.sort_values(sort_keys).reset_index(drop=True)
    n_records = meta.n_records.to_numpy()
    span = meta.span.to_numpy()
    arc_start = meta.arc_start.to_numpy()
    second = meta.second.to_numpy()

    out = []
    for run in runs.itertuples():
        if run.phase_ambiguity_ms > max_phase_ambiguity or run.n_files < min_seconds:
            continue
        lo, hi = int(run.start_index), int(run.end_index)

        # running intersection from the run's start: prefix_bits[k] covers [lo, lo+k]
        prefix_bits: list[int] = []
        bits = _FULL
        for i in range(lo, hi + 1):
            bits &= phase_bits(int(arc_start[i]), int(span[i]), int(second[i]) - int(second[lo]))
            prefix_bits.append(bits)

        good = pd.Series(((span[lo : hi + 1] >= weak_arc) & (n_records[lo : hi + 1] > 0)).astype(float))
        counts = pd.Series(n_records[lo : hi + 1], dtype=float)
        frac = good.rolling(min_seconds).mean()
        # the median over *every* second of the window, empty ones included. Taking it over the
        # non-empty seconds only would let a window with systematic holes through as long as the
        # surviving seconds were busy, which is not what "the window is dense" is supposed to mean.
        dci = counts.rolling(min_seconds).median()
        ends = np.flatnonzero(((frac >= min_informative) & (dci >= min_median_dci)).to_numpy())

        for end in ends:
            k = int(end) - min_seconds + 1                 # window start, relative to the run
            a, b = lo + k, lo + int(end)
            causal = bin(prefix_bits[k - 1]).count("1") if k >= 1 else TTI_MODULO
            if require_causal_phase and causal > max_phase_ambiguity:
                continue

            window_phase = (int(run.phase) + TTIS_PER_SECOND
                            * (int(second[a]) - int(run.phase_reference_second))) % TTI_MODULO
            if k >= 1 and causal == 1:
                # the clock read off the prefix alone must be the clock the whole run agrees on;
                # a mismatch would mean a time-reference bug, so say so rather than trust it
                from_prefix = (lowest_phase(prefix_bits[k - 1]) + TTIS_PER_SECOND
                               * (int(second[a]) - int(second[lo]))) % TTI_MODULO
                assert from_prefix == window_phase, "the causal phase disagrees with the run's"

            block = n_records[a : b + 1] > 0
            out.append({
                "run_start_index": lo, "start_index": a, "end_index": b,
                "n_files": b - a + 1, "hours": (b - a + 1) / 3600.0,
                "from": pd.to_datetime(second[a], unit="s"),
                "to": pd.to_datetime(second[b], unit="s"),
                # re-referenced to this window, so windows from overlapping runs are comparable
                "phase": window_phase,
                "phase_reference_second": int(second[a]),
                "phase_ambiguity_ms": int(run.phase_ambiguity_ms),
                "phase_ambiguity_from_prefix_ms": int(causal),
                "informative_frac": float(((span[a : b + 1] >= weak_arc) & block).mean()),
                "median_dci": float(np.median(n_records[a : b + 1])),
                "median_dci_nonempty": float(np.median(n_records[a : b + 1][block])) if block.any() else 0.0,
            })

    windows = pd.DataFrame(out)
    if windows.empty:
        return windows

    # one window, one phase: overlapping runs must not hand the same seconds two different clocks
    kept = []
    for _, group in windows.groupby(["start_index", "end_index"], sort=False):
        if group.phase.nunique() != 1:
            continue                       # the phase would depend on which run we looked through
        kept.append(group.iloc[0])
    return pd.DataFrame(kept).reset_index(drop=True) if kept else windows.iloc[0:0]


def select_non_overlapping(windows: pd.DataFrame,
                           min_separation_seconds: int = 24 * 3600) -> pd.DataFrame:
    """The frozen selection policy: chronological, non-overlapping, separated in time.

    Take the earliest qualifying window; skip everything that overlaps it or sits closer than
    `min_separation_seconds`, so a development segment and a holdout cannot be neighbouring hours
    of the same evening. Nothing here looks at predictability — windows are ordered by time, not by
    how well anything forecasts on them.
    """

    if windows.empty:
        return windows
    ordered = windows.sort_values(["from", "to"]).reset_index(drop=True)
    chosen: list[int] = []
    for i, row in ordered.iterrows():
        if chosen:
            last = ordered.loc[chosen[-1]]
            if row["from"] <= last["to"]:
                continue
            # `to` is the last second *included*, so the window really occupies data up to to + 1 s
            last_end = last["to"] + pd.Timedelta(seconds=1)
            if (row["from"] - last_end).total_seconds() < min_separation_seconds:
                continue
        chosen.append(i)
    return ordered.loc[chosen].reset_index(drop=True)
