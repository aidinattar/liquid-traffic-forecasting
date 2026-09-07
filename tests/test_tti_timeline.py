"""The millisecond timeline, from a raw line to a 120 ms bin.

The property test against a brute-force enumerator is the one that matters: a greedy segmenter
that restarts on the file which empties the phase intersection loses maximal runs (A admits {0},
B admits {0,1}, C admits {1} — the maximal runs are [A,B] and [B,C], greedy returns [A,B] and [C]),
and no amount of unit testing of the geometry catches that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from liquid_traffic.poblesec_pipeline import PoblesecConfig, build_per_second
from liquid_traffic.tti_timeline import (
    BIN_MS,
    TTI_MODULO,
    TTIS_PER_SECOND,
    WEAK_ARC,
    absolute_bin,
    file_second,
    find_runs,
    minimal_arc,
    parse_dci_file,
    phase_bits,
    place_records,
    tti_coordinate,
)

RAW_DIR = Path("data/raw/PobleSec_201802/SUPERCOM_PobleSec_201802")


def arc_of(events: list[tuple[int, int]]) -> tuple[int, int]:
    sfn = np.array([f for f, _ in events])
    sub = np.array([s for _, s in events])
    return minimal_arc(tti_coordinate(sfn, sub))


# ---------------------------------------------------------------- phase geometry


def test_a_second_that_starts_mid_frame_is_valid():
    """(100,5) .. (200,4): 1000 TTIs over 101 distinct SFNs. A frame-level model rejects this."""

    events = [(100, s) for s in range(5, 10)]
    events += [(f, s) for f in range(101, 200) for s in range(10)]
    events += [(200, s) for s in range(0, 5)]
    start, span = arc_of(events)
    assert (start, span) == (1005, 999)
    assert len({f for f, _ in events}) == 101
    assert bin(phase_bits(start, span, 0)).count("1") == 1


def test_a_second_across_the_counter_wrap():
    events = [(1023, s) for s in range(5, 10)]
    events += [(f, s) for f in range(0, 99) for s in range(10)]
    events += [(99, s) for s in range(0, 5)]
    start, span = arc_of(events)
    assert (start, span) == (10235, 999)
    assert bin(phase_bits(start, span, 0)).count("1") == 1


def test_an_arc_of_999_is_a_second_and_1000_is_not():
    assert bin(phase_bits(0, TTIS_PER_SECOND - 1, 0)).count("1") == 1
    assert phase_bits(0, TTIS_PER_SECOND, 0) == 0


def test_a_sparse_file_leaves_a_wide_arc_and_the_phase_walks_with_time():
    bits = phase_bits(500, 0, 0)
    assert bin(bits).count("1") == TTIS_PER_SECOND
    later = phase_bits(500, 0, 1)
    assert later == ((bits >> TTIS_PER_SECOND) | (bits << (TTI_MODULO - TTIS_PER_SECOND))) & ((1 << TTI_MODULO) - 1)


def test_extended_sfn_folds_into_the_cycle():
    assert tti_coordinate(np.array([1110]), np.array([7]))[0] == tti_coordinate(np.array([86]), np.array([7]))[0]


# ---------------------------------------------------------------- maximal runs


def _meta(specs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(specs)


def _file(second: int, arc_start: int, span: int, n_records: int = 200,
          monotone: bool = True) -> dict:
    return {"second": second, "n_records": n_records, "arc_start": arc_start,
            "span": span, "monotone": monotone}


def _brute_force_runs(meta: pd.DataFrame, weak_arc: int, max_weak: int) -> set[tuple[int, int]]:
    """Every maximal interval that is admissible. Quadratic, only for tests."""

    meta = meta.sort_values("second").reset_index(drop=True)
    n = len(meta)
    second = meta.second.to_numpy()
    dup = np.zeros(n, dtype=bool)
    if n > 1:
        dup[1:] |= second[1:] == second[:-1]
        dup[:-1] |= second[1:] == second[:-1]

    def admissible(lo: int, hi: int) -> bool:
        bits = (1 << TTI_MODULO) - 1
        streak = 0
        for i in range(lo, hi + 1):
            row = meta.iloc[i]
            if not row.monotone or row.span >= TTIS_PER_SECOND or dup[i]:
                return False
            if i > lo and second[i] != second[i - 1] + 1:
                return False
            weak = row.n_records == 0 or row.span < weak_arc
            streak = streak + 1 if weak else 0
            if streak > max_weak:
                return False
            bits &= phase_bits(int(row.arc_start), int(row.span), int(second[i] - second[0]))
            if not bits:
                return False
        return bits != 0 and (meta.n_records.to_numpy()[lo : hi + 1] > 0).any()

    ok = {(lo, hi) for lo in range(n) for hi in range(lo, n) if admissible(lo, hi)}
    return {(lo, hi) for lo, hi in ok
            if not any((a <= lo and hi <= b) and (a, b) != (lo, hi) for a, b in ok)}


def test_the_greedy_counterexample():
    """A admits {0}; B admits {0,1}; C admits {1}. The maximal runs are [A,B] and [B,C]."""

    # with span 999 the admissible phase is arc_start - 1000*delta; span 998 admits two
    meta = _meta([
        _file(1000, arc_start=0, span=999),                         # phase {0} at delta 0
        _file(1001, arc_start=1001, span=998),                      # phases {0,1} at delta 1
        _file(1002, arc_start=2001, span=999),                      # phase {1} at delta 2
    ])
    runs = find_runs(meta, weak_arc=WEAK_ARC, max_consecutive_weak=5)
    intervals = {(int(r.start_index), int(r.end_index)) for r in runs.itertuples()}
    assert intervals == {(0, 1), (1, 2)}


@pytest.mark.parametrize("seed", range(40))
def test_find_runs_matches_brute_force(seed: int):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    rows, second = [], 1000
    for _ in range(n):
        if rng.random() < 0.15:
            second += int(rng.integers(2, 4))                       # a hole
        span = int(rng.choice([0, 300, 700, 950, 999, TTIS_PER_SECOND]))
        rows.append(_file(second, arc_start=int(rng.integers(0, TTI_MODULO)), span=span,
                          n_records=int(rng.choice([0, 5, 200])),
                          monotone=bool(rng.random() > 0.1)))
        second += 1
    meta = _meta(rows)

    got = {(int(r.start_index), int(r.end_index))
           for r in find_runs(meta, weak_arc=500, max_consecutive_weak=2).itertuples()}
    assert got == _brute_force_runs(meta, weak_arc=500, max_weak=2)


def test_a_bad_second_is_a_barrier_and_the_clean_sides_survive():
    rows = [_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO, span=999) for i in range(5)]
    rows.append(_file(1005, arc_start=5500, span=999, monotone=False))
    rows += [_file(1006 + i, arc_start=(1000 * (6 + i) + 500) % TTI_MODULO, span=999) for i in range(5)]
    runs = find_runs(_meta(rows))
    assert sorted(runs.n_files.tolist()) == [5, 5]


def test_a_duplicated_second_is_a_barrier():
    rows = [_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO, span=999) for i in range(4)]
    rows.append(_file(1003, arc_start=3500, span=999))              # the same second twice
    rows += [_file(1004 + i, arc_start=(1000 * (4 + i) + 500) % TTI_MODULO, span=999) for i in range(4)]
    runs = find_runs(_meta(rows))
    assert all(r.n_files <= 4 for r in runs.itertuples())
    assert not runs.empty


def test_the_phase_is_reported_against_the_run_start():
    rows = [_file(5000 + i, arc_start=(1000 * i + 777) % TTI_MODULO, span=999) for i in range(6)]
    runs = find_runs(_meta(rows))
    assert len(runs) == 1
    run = runs.iloc[0]
    assert int(run.phase) == 777
    assert int(run.phase_reference_second) == 5000
    assert int(run.phase_ambiguity_ms) == 1


# ---------------------------------------------------------------- placement and binning


def test_place_records_and_the_absolute_grid():
    records = np.array([[100, 5, 1, 1, 10, 5, 800], [150, 0, 2, 0, 10, 5, 400]], dtype=np.int64)
    offset, placeable, ordered = place_records(records, second=2000, phase=1005,
                                               phase_reference_second=2000)
    assert list(offset) == [0, 495] and placeable.all() and ordered

    # one second later the same instants keep the same offsets
    later = np.array([[200, 5, 1, 1, 10, 5, 800]], dtype=np.int64)
    off2, ok2, _ = place_records(later, second=2001, phase=1005, phase_reference_second=2000)
    assert ok2.all() and int(off2[0]) == 0

    # the 120 ms grid is anchored to the wall clock, not to the segment
    a = absolute_bin(np.array([2000]), np.array([0]), BIN_MS)
    b = absolute_bin(np.array([2001]), np.array([0]), BIN_MS)
    assert int(b[0] - a[0]) == 1000 // BIN_MS or int(b[0] - a[0]) == 1000 // BIN_MS + 1
    assert int(a[0]) == (2000 * 1000) // BIN_MS


def test_place_records_flags_the_unplaceable_instead_of_clipping():
    records = np.array([[500, 0, 1, 1, 10, 5, 800]], dtype=np.int64)   # far from the phase
    offset, placeable, _ = place_records(records, second=0, phase=0, phase_reference_second=0)
    assert not placeable.any() and offset[0] >= TTIS_PER_SECOND


def test_order_is_judged_on_the_reconstructed_offsets_not_the_raw_counter():
    # a second running 10237..10239, 0..20: the raw counter looks like a jump backwards
    records = np.array([[1023, 7, 1, 1, 10, 5, 1], [1023, 9, 1, 1, 10, 5, 1],
                        [0, 0, 1, 1, 10, 5, 1], [2, 0, 1, 1, 10, 5, 1]], dtype=np.int64)
    u = tti_coordinate(records[:, 0], records[:, 1])
    assert not np.all(np.diff(u) >= 0)
    _, placeable, ordered = place_records(records, second=0, phase=10237, phase_reference_second=0)
    assert placeable.all() and ordered


# ---------------------------------------------------------------- parsing


def test_invalid_time_fields_are_counted_and_not_admitted(tmp_path: Path):
    good = "0100\t5\t2688\t1\t26\t14\t15984\t0\t0\t8\t0\t0\t2\t40\t0\t2\t97"
    bad_sub = "0100\t10\t2688\t1\t26\t14\t15984\t0\t0\t8\t0\t0\t2\t40\t0\t2\t97"
    out_of_domain = "0100\t5\t2688\t1\t99\t14\t15984\t0\t0\t8\t0\t0\t2\t40\t0\t2\t97"
    path = tmp_path / "20180224101449_output.txt"
    path.write_text("Using Volk machine: avx2\n" + "\n".join([good, bad_sub, out_of_domain]) + "\n")

    records, counts = parse_dci_file(path)
    assert counts.admitted == 1 and len(records) == 1
    assert counts.invalid_time == 1          # subframe 10 would silently become the next frame
    assert counts.out_of_domain == 1
    assert counts.malformed == 1             # the Volk banner
    assert counts.benchmark_admitted == 2    # the per-second pipeline never reads the time fields


def test_file_second_does_not_depend_on_the_machine_timezone(tmp_path: Path):
    path = tmp_path / "20180224101449_output.txt"
    path.write_text("")
    assert file_second(path) == int(pd.Timestamp("2018-02-24 10:14:49").value // 10**9)


@pytest.mark.skipif(not RAW_DIR.exists(), reason="raw trace not available")
def test_the_radio_domain_rule_matches_the_certified_pipeline():
    config = PoblesecConfig()
    files = sorted(RAW_DIR.glob("*_output.txt"))
    rng = np.random.default_rng(0)
    idx = np.unique(np.concatenate([np.linspace(0, len(files) - 1, 25).astype(int),
                                    rng.choice(len(files), 25, replace=False)]))
    for i in idx:
        path = files[int(i)]
        records, counts = parse_dci_file(path)
        row = build_per_second(path.parent, config, start_index=0, n_files=1,
                               pattern=path.name).iloc[0]
        assert counts.benchmark_admitted == int(row["n_dci"]) - int(row["n_out_of_domain"]), path.name
        if counts.invalid_time == 0:
            dl = records[:, 3] == 1
            assert float(records[dl, 6].sum()) == pytest.approx(float(row["tb_dl_sum"])), path.name
            assert float(records[~dl, 6].sum()) == pytest.approx(float(row["tb_ul_sum"])), path.name
            assert float(records[dl, 5].sum()) == pytest.approx(float(row["rb_dl_sum"])), path.name
            assert len(np.unique(records[:, 2])) == int(row["rnti_distinct"]), path.name


# ---------------------------------------------------------------- end-to-end oracle


def _row(sfn: int, sub: int, rnti: int, direction: int, tbs: int, mcs: int = 10, rb: int = 5) -> str:
    return "\t".join(str(v) for v in
                     [sfn, sub, rnti, direction, mcs, rb, tbs, 0, 0, 8, 0, 0, 2, 40, 0, 2, 97])


def test_end_to_end_from_raw_text_to_120ms_bins(tmp_path: Path):
    """A synthetic trace with a known phase, exercised through the whole chain.

    Phase 1005 means each second opens on TTI 1005 of the 10.24 s cycle. Second 0 therefore runs
    from (frame 100, subframe 5) to (frame 200, subframe 4) — a valid second that is not frame
    aligned, and that a frame-level pipeline would reject.
    """

    phase, base_second = 1005, int(pd.Timestamp("2018-02-10 18:00:00").value // 10**9)
    expected = []                                  # (second, offset_ms, direction, tbs)
    for delta in range(6):
        start = (phase + TTIS_PER_SECOND * delta) % TTI_MODULO
        lines = ["Using Volk machine: avx2"]
        for offset in (0, 119, 120, 500, 999):     # includes both sides of a 120 ms boundary
            u = (start + offset) % TTI_MODULO
            sfn, sub = divmod(u, 10)
            direction = 1 if offset % 2 == 0 else 0
            tbs = 1000 + offset
            lines.append(_row(sfn, sub, 2000 + offset, direction, tbs))
            expected.append((base_second + delta, offset, direction, tbs))
        if delta == 3:
            lines.append(_row(0, 12, 999, 1, 7))   # subframe 12: admissible for the benchmark,
                                                   # not for the timeline
        stamp = pd.Timestamp(base_second + delta, unit="s").strftime("%Y%m%d%H%M%S")
        (tmp_path / f"{stamp}_output.txt").write_text("\n".join(lines) + "\n")

    # parse -> metadata
    rows, invalid_time = [], 0
    for path in sorted(tmp_path.glob("*_output.txt")):
        records, counts = parse_dci_file(path)
        invalid_time += counts.invalid_time
        u = tti_coordinate(records[:, 0], records[:, 1])
        arc_start, span = minimal_arc(u)
        rel = (u - arc_start) % TTI_MODULO
        rows.append({"second": file_second(path), "n_records": counts.admitted,
                     "arc_start": arc_start, "span": span,
                     "monotone": bool(np.all(np.diff(rel) >= 0))})
    assert invalid_time == 1                        # the subframe-12 row, caught and excluded

    # metadata -> one run, with the phase recovered exactly
    runs = find_runs(pd.DataFrame(rows), weak_arc=WEAK_ARC, max_consecutive_weak=5)
    assert len(runs) == 1
    run = runs.iloc[0]
    assert int(run.n_files) == 6
    assert int(run.phase_ambiguity_ms) == 1
    assert int(run.phase) == phase
    assert int(run.phase_reference_second) == base_second

    # run -> records placed on the millisecond timeline
    seen = []
    for path in sorted(tmp_path.glob("*_output.txt")):
        records, _ = parse_dci_file(path)
        second = file_second(path)
        offset, placeable, ordered = place_records(records, second, int(run.phase),
                                                   int(run.phase_reference_second))
        assert placeable.all() and ordered
        for k in range(len(records)):
            seen.append((second, int(offset[k]), int(records[k, 3]), int(records[k, 6])))
    assert sorted(seen) == sorted(expected)

    # records -> 120 ms bins on the absolute wall-clock grid
    second = np.array([s for s, _, _, _ in seen])
    offsets = np.array([o for _, o, _, _ in seen])
    tbs = np.array([t for _, _, _, t in seen])
    bins = absolute_bin(second, offsets, BIN_MS)

    # the events at offsets 119 and 120 of the same second must land in different bins
    first = second == base_second
    b119 = bins[first & (offsets == 119)][0]
    b120 = bins[first & (offsets == 120)][0]
    assert b120 == b119 + 1

    # nothing is lost: the bits binned equal the bits parsed
    assert tbs.sum() == sum(t for _, _, _, t in expected)
    assert len(np.unique(bins)) > 1


# ---------------------------------------------------------------- usable segments


def test_a_clean_suffix_survives_a_sparse_prefix():
    """Coverage and density are not monotone under inclusion.

    A geometric run whose first stretch is sparse must not be discarded whole: the clean part has
    to be found inside it. Applying the criteria to the maximal run alone would throw it away.
    """

    from liquid_traffic.tti_timeline import usable_segments

    min_seconds = 10
    rows = []
    for i in range(6):                                       # sparse, low traffic
        rows.append(_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO, span=100, n_records=5))
    for i in range(6, 26):                                   # dense and informative
        rows.append(_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO, span=999, n_records=300))
    meta = _meta(rows)

    runs = find_runs(meta, weak_arc=500, max_consecutive_weak=6)
    assert len(runs) == 1 and int(runs.n_files.iloc[0]) == 26   # one geometric run over everything
    whole_informative = float(runs.informative_frac.iloc[0])
    assert whole_informative < 0.90                             # the run as a whole fails coverage

    windows = usable_segments(meta, runs, min_seconds=min_seconds, min_informative=0.90,
                              min_median_dci=100, weak_arc=500)
    assert not windows.empty                                     # the clean suffix is found
    assert (windows.n_files == min_seconds).all()                # fixed-length units, no merging
    assert int(windows.start_index.min()) >= 5                   # never reaching into the sparse head
    assert (windows.informative_frac >= 0.90).all()

    # the phase is inherited from the run but re-referenced to the window's own first second
    run = runs.iloc[0]
    for w in windows.itertuples():
        expected = (int(run.phase) + TTIS_PER_SECOND
                    * (int(w.phase_reference_second) - int(run.phase_reference_second))) % TTI_MODULO
        assert int(w.phase) == expected

    from liquid_traffic.tti_timeline import select_non_overlapping
    picked = select_non_overlapping(windows, min_separation_seconds=0)
    assert len(picked) >= 1 and int(picked.start_index.iloc[0]) == int(windows.start_index.min())


def test_an_ambiguous_run_yields_no_segment():
    from liquid_traffic.tti_timeline import usable_segments

    rows = [_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO, span=990, n_records=300)
            for i in range(20)]
    runs = find_runs(_meta(rows), weak_arc=500, max_consecutive_weak=5)
    assert int(runs.phase_ambiguity_ms.iloc[0]) == 10            # ten candidate milliseconds
    segments = usable_segments(_meta(rows), runs, min_seconds=10, max_phase_ambiguity=1)
    assert segments.empty                                        # not good enough for the pilot


def test_scan_file_schema(tmp_path: Path):
    from liquid_traffic.tti_timeline import SCAN_COLUMNS, scan_file

    path = tmp_path / "20180210180000_output.txt"
    path.write_text("\n".join([_row(100, 5, 1, 1, 800), _row(150, 0, 2, 0, 400)]) + "\n")
    row = scan_file(str(path))
    assert len(row) == len(SCAN_COLUMNS)
    frame = pd.DataFrame([row], columns=SCAN_COLUMNS)
    assert int(frame.n_records.iloc[0]) == 2
    assert int(frame.second.iloc[0]) == int(pd.Timestamp("2018-02-10 18:00:00").value // 10**9)
    assert bool(frame.monotone.iloc[0])
    assert float(frame.tbs_dl.iloc[0]) == 800 and float(frame.tbs_ul.iloc[0]) == 400


def test_merging_windows_must_not_destroy_them():
    """0 1 1 1 1 1 1 1 1 1 0 with a 10-window at 90% coverage.

    [0,9] and [1,10] each sit at exactly 90% and qualify; their union spans 11 at 81.8% and does
    not. Discarding the union would throw both valid windows away and report no usable segment.
    """

    from liquid_traffic.tti_timeline import usable_segments

    informative = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
    rows = [_file(1000 + i, arc_start=(1000 * i + 500) % TTI_MODULO,
                  span=999 if flag else 100, n_records=300)
            for i, flag in enumerate(informative)]
    meta = _meta(rows)
    runs = find_runs(meta, weak_arc=500, max_consecutive_weak=5)
    assert len(runs) == 1

    windows = usable_segments(meta, runs, min_seconds=10, min_informative=0.90,
                              min_median_dci=100, weak_arc=500, require_causal_phase=False)
    # BOTH valid windows must survive: dropping one of them would make W2 unavailable for a later
    # union with W3, and a rule that discards it can report "no usable segment" while several exist
    assert len(windows) == 2
    assert sorted(windows.start_index.tolist()) == [0, 1]
    assert (windows.n_files == 10).all() and (windows.informative_frac >= 0.90).all()

    from liquid_traffic.tti_timeline import select_non_overlapping
    picked = select_non_overlapping(windows, min_separation_seconds=0)
    assert len(picked) == 1 and int(picked.start_index.iloc[0]) == 0   # the earliest, then no overlap


def test_two_bin_origins_are_equivalent_only_if_they_differ_by_a_whole_bin():
    """Only o and o + 120k give the same partition of time; 0, 40 and 80 are three real grids.

    It is tempting to argue that since gcd(1000, 120) = 40, an origin of 40 straddles the second
    boundaries just like an origin of 0. That is true of the *aggregate set* of boundary residues
    and false of the assignments: shifting the grid by 40 ms moves individual events between bins.
    A sensitivity check therefore has to sweep 0, 40 and 80 as distinct grids.
    """

    from liquid_traffic.tti_timeline import absolute_bin

    # an event moves bin under a shift of d only if it sits within d of a boundary, so the probe
    # has to include events at several distances from one
    # a shift of d moves an event only if it sits within d of a boundary, so the probe needs
    # events at a spread of distances — including one further than 80 ms from the nearest boundary
    second = np.full(5, 1000)
    offsets = np.array([0, 39, 60, 80, 119])      # absolute mod 120 = 40, 79, 100, 0, 39
    base = absolute_bin(second, offsets, BIN_MS, origin_ms=0)

    whole_bin = absolute_bin(second, offsets, BIN_MS, origin_ms=BIN_MS)
    assert np.array_equal(base - whole_bin, np.ones(5, dtype=np.int64))   # a pure relabelling

    for origin in (10, 40, 80):
        delta = base - absolute_bin(second, offsets, BIN_MS, origin_ms=origin)
        assert not np.all(delta == delta[0]), f"origin {origin} must be a different partition"


def test_overlapping_runs_must_not_hand_a_window_two_clocks():
    """The greedy counterexample again, now as a phase-conflict hazard.

    A admits {0}, B admits {0,1}, C admits {1}: the maximal runs [A,B] and [B,C] carry phases 0 and
    1. Any window inside the overlap is emitted once per run with a different inherited phase, and
    picking whichever row happens to come first in the frame would choose the clock arbitrarily.
    """

    from liquid_traffic.tti_timeline import usable_segments

    rows = [
        _file(1000, arc_start=0, span=999),           # phase {0}
        _file(1001, arc_start=1001, span=998),        # phases {0, 1}
        _file(1002, arc_start=2001, span=999),        # phase {1}
    ]
    meta = _meta(rows)
    runs = find_runs(meta, weak_arc=500, max_consecutive_weak=5)
    assert len(runs) == 2
    # each run reports its phase against its own first second: run [A,B] starts at 1000 with phase
    # 0, run [B,C] starts at 1001 and its phase 1 (at base 1000) becomes 1001 there
    assert set(runs.phase) == {0, 1001}

    # a one-second window over file B sits in both runs; re-referenced to second 1001 the two
    # inherited phases are 1000 and 1001, so the clock would depend on which run we looked through
    windows = usable_segments(meta, runs, min_seconds=1, min_informative=0.0, min_median_dci=0,
                              weak_arc=500, require_causal_phase=False)
    over_b = windows[(windows.start_index == 1) & (windows.end_index == 1)]
    assert over_b.empty, "a window whose clock depends on the surrounding run must be dropped"

    # the windows belonging to only one run survive, with one unambiguous clock each
    assert set(zip(windows.start_index, windows.end_index)) == {(0, 0), (2, 2)}


def test_the_phase_must_be_pinned_by_the_past_not_by_the_window_itself():
    from liquid_traffic.tti_timeline import usable_segments

    rows = [_file(2000 + i, arc_start=(1000 * i + 321) % TTI_MODULO, span=999, n_records=300)
            for i in range(12)]
    meta = _meta(rows)
    runs = find_runs(meta, weak_arc=500, max_consecutive_weak=5)

    causal = usable_segments(meta, runs, min_seconds=5, min_informative=0.0, min_median_dci=0,
                             weak_arc=500, require_causal_phase=True)
    # a window opening on the run's first second has no prefix to reconstruct the clock from
    assert int(causal.start_index.min()) >= 1
    assert (causal.phase_ambiguity_from_prefix_ms == 1).all()
    assert (causal.phase_reference_second == causal["from"].astype("int64") // 10**9).all()

    allowed = usable_segments(meta, runs, min_seconds=5, min_informative=0.0, min_median_dci=0,
                              weak_arc=500, require_causal_phase=False)
    assert int(allowed.start_index.min()) == 0        # without the rule, it would be admitted


def test_the_separation_is_measured_from_the_end_of_the_window_not_its_last_second():
    """`to` is the last second included, so the window's data runs to `to` + 1 s.

    Measuring the gap from `to` accepts 23:59:59 as "at least 24 hours apart".
    """

    from liquid_traffic.tti_timeline import select_non_overlapping

    day = 24 * 3600
    windows = pd.DataFrame([
        {"from": pd.Timestamp("2018-02-10 00:00:00"), "to": pd.Timestamp("2018-02-10 02:59:59"),
         "start_index": 0, "end_index": 10799},
        # opens exactly 24 h after the last *second*, i.e. 23:59:59 after the window really ends
        {"from": pd.Timestamp("2018-02-11 02:59:59"), "to": pd.Timestamp("2018-02-11 05:59:58"),
         "start_index": 99000, "end_index": 109799},
        {"from": pd.Timestamp("2018-02-11 03:00:00"), "to": pd.Timestamp("2018-02-11 05:59:59"),
         "start_index": 99001, "end_index": 109800},
    ])
    picked = select_non_overlapping(windows, min_separation_seconds=day)
    assert len(picked) == 2
    assert picked["from"].iloc[1] == pd.Timestamp("2018-02-11 03:00:00")   # not the 02:59:59 one


def test_median_dci_counts_the_empty_seconds():
    """A window with systematic holes must not pass because the seconds that survive are busy."""

    from liquid_traffic.tti_timeline import usable_segments

    rows = []
    for i in range(20):
        empty = i % 4 == 0                                   # a quarter of the window is empty
        rows.append(_file(3000 + i, arc_start=(1000 * i + 42) % TTI_MODULO, span=999,
                          n_records=0 if empty else 400))
    meta = _meta(rows)
    runs = find_runs(meta, weak_arc=500, max_consecutive_weak=5)

    windows = usable_segments(meta, runs, min_seconds=8, min_informative=0.0, min_median_dci=200,
                              weak_arc=500, require_causal_phase=False)
    for w in windows.itertuples():
        assert w.median_dci >= 200                           # zeros included
        assert w.median_dci_nonempty >= w.median_dci         # and reported separately
