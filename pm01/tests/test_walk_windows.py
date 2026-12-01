from pm01.walk_windows import new_starts


def test_warmup_and_target_use_only_unused_frames():
    occupied = [(0, 331), (300, 631), (1090, 1421), (2000, 2331)]
    starts = new_starts(7840, occupied, 8)
    assert len(starts) == 8
    intervals = [(start - 30, start + 301) for start in starts]
    for begin, end in intervals:
        assert 0 <= begin < end <= 7840
        assert all(end <= lo or hi <= begin for lo, hi in occupied)
    assert all(previous[1] <= current[0] for previous, current in zip(intervals, intervals[1:]))
    assert starts == new_starts(7840, list(reversed(occupied)), 8)


def test_window_must_fit_with_its_warmup_and_last_target_frame():
    assert not new_starts(330, [], 8)
    assert new_starts(331, [], 8) == [30]
    assert new_starts(662, [(0, 331)], 8) == [361]
