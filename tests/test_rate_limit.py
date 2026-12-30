from backend.main import SQLiteWindowLimiter, SlidingWindowLimiter


def test_memory_limiter_blocks_over_limit_and_recovers_after_window():
    lim = SlidingWindowLimiter(window_s=60.0)
    assert lim.allow("k", 2, now=100.0)[0] is True
    assert lim.allow("k", 2, now=101.0)[0] is True
    ok, retry = lim.allow("k", 2, now=102.0)
    assert ok is False and retry >= 1
    # After the window has passed the old hits expire.
    assert lim.allow("k", 2, now=200.0)[0] is True


def test_sqlite_limiter_blocks_over_limit_and_shares_state(tmp_path):
    path = str(tmp_path / "rl.sqlite3")
    a = SQLiteWindowLimiter(path, window_s=60.0)
    b = SQLiteWindowLimiter(path, window_s=60.0)
    assert a.allow("k", 2, now=1000.0)[0] is True
    assert b.allow("k", 2, now=1001.0)[0] is True
    ok, retry = a.allow("k", 2, now=1002.0)
    assert ok is False and retry >= 1
    assert b.allow("k", 2, now=1100.0)[0] is True
    # A different key has its own counter.
    assert a.allow("other", 1, now=1003.0)[0] is True
