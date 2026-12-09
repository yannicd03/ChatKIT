"""KIT quota 429s (``chatkit.quota``) and how ``TransientRetry`` treats them.

The message texts are KIT's own, copied from production logs (2026-11/12).
Hermetic: fake clocks, no network.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from chatkit import quota as q
from chatkit.retry import TransientRetry

RPM = ("Error code: 429 - {'error': {'message': 'Requests-per-minute limit exceeded "
       "(60 req/min). Try again at 2026-12-03 08:26 UTC (in 4s).', 'type': 'rate_limit_error'}}")
TPM = ("Error code: 429 - {'error': {'message': 'Per-minute token quota exceeded: 608,386 / "
       "600,000 free tokens used. Free tokens = fresh tokens + 10% of cached tokens'}}")
DAILY = ("Error code: 429 - {'error': {'message': 'Daily request quota exceeded: 2,001 / 2,000 "
         "requests today. Quota resets at 2026-12-03 00:00 UTC (in 34317s).', "
         "'type': 'rate_limit_error'}}")
MONTHLY = ("Error code: 429 - {'error': {'message': 'Monthly token quota exceeded: 400,045,262 / "
           "400,000,000 free tokens used. Free tokens = fresh tokens + 10% of cached tokens "
           "(prompt-cache hits are 10x cheaper). Quota resets at 2026-12-01 00:00 UTC "
           "(in 332573s).', 'type': 'rate_limit_error'}}")


class RateLimitError(Exception):
    """Stands in for ``openai.RateLimitError`` (matched by class name)."""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(q.MAX_QUOTA_WAIT_ENV, raising=False)
    q.clear_quota_block()
    q._announced.clear()
    yield
    q.clear_quota_block()
    q._announced.clear()


def _retry(**kw):
    waits: list[float] = []
    kw.setdefault("sleep", waits.append)
    return waits, TransientRetry(**kw)


def _failing(*messages, then="ok"):
    calls = {"n": 0}

    def fn():
        i = calls["n"]
        calls["n"] += 1
        if i < len(messages):
            raise RateLimitError(messages[i])
        return then

    return calls, fn


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text,window,unit,reset_in,resets_at", [
    (RPM, "minute", "requests", 4.0, "2026-12-03 08:26 UTC"),
    (DAILY, "day", "requests", 34317.0, "2026-12-03 00:00 UTC"),
    (MONTHLY, "month", "tokens", 332573.0, "2026-12-01 00:00 UTC"),
])
def test_parse_known_texts(text, window, unit, reset_in, resets_at):
    got = q.parse_kit_quota(text)
    assert (got.window, got.unit, got.reset_in, got.resets_at) == (window, unit, reset_in, resets_at)


def test_per_minute_tokens_without_reset_waits_for_the_next_minute():
    got = q.parse_kit_quota(TPM, now=1_000_000_037.0)  # 17 s into a minute (1_000_000_020 is a minute boundary)
    assert (got.window, got.unit) == ("minute", "tokens")
    assert got.reset_in == pytest.approx(43.0)


def test_hourly_text_is_recognised():
    got = q.parse_kit_quota("429 Hourly token quota exceeded: 6,000,100 / 6,000,000 (in 1200s)")
    assert (got.window, got.reset_in) == ("hour", 1200.0)


def test_reset_from_timestamp_when_no_seconds_given():
    now = 1796083200.0 - 30  # 30 s before 2026-12-01 00:00 UTC
    got = q.parse_kit_quota("Daily request quota exceeded. Quota resets at 2026-12-01 00:00 UTC.", now=now)
    assert got.reset_in == pytest.approx(30.0)


@pytest.mark.parametrize("text", ["Connection error.", "Error code: 429 - Too Many Requests", ""])
def test_not_a_quota(text):
    assert q.parse_kit_quota(text) is None


def test_generic_rate_limit_text_has_unknown_window():
    got = q.parse_kit_quota("Rate limit exceeded")
    assert got.window == "unknown" and got.reset_in is None


def test_quota_found_in_exception_chain():
    try:
        try:
            raise RateLimitError(DAILY)
        except RateLimitError as inner:
            raise RuntimeError("agent failed") from inner
    except RuntimeError as outer:
        assert q.quota_from_exception(outer).window == "day"


# --------------------------------------------------------------------------
# TransientRetry
# --------------------------------------------------------------------------

def test_per_minute_limit_waits_exactly_and_keeps_ladder_and_attempts():
    waits, r = _retry(max_attempts=1)  # a quota wait must not spend max_attempts
    calls, fn = _failing(RPM, RPM)
    assert r.run(fn) == "ok"
    assert waits == [5.0, 5.0]  # reset 4 s + 1 s margin, no ladder steps
    assert r.level == 0
    assert calls["n"] == 3


def test_daily_quota_fails_fast_and_logs_marker_once(caplog):
    waits, r = _retry()
    calls, fn = _failing(DAILY, DAILY)
    with caplog.at_level(logging.WARNING, logger="chatkit"):
        with pytest.raises(RateLimitError) as ei:
            r.run(fn)
    assert calls["n"] == 1 and waits == []
    assert "Daily request quota" in str(ei.value)  # the ORIGINAL error, text intact
    assert any("quota exhausted" in n for n in getattr(ei.value, "__notes__", ["quota exhausted"]))
    markers = [m for m in caplog.messages if "KIT quota exhausted" in m]
    assert len(markers) == 1 and "window=day" in markers[0]


def test_circuit_breaker_blocks_further_calls_without_contacting_kit():
    _, r = _retry()
    calls, fn = _failing(DAILY)
    with pytest.raises(RateLimitError):
        r.run(fn)
    with pytest.raises(q.KitQuotaBlocked) as ei:
        r.run(fn)
    assert calls["n"] == 1  # second call never reached fn
    assert "429" in str(ei.value) and "quota exceeded" in str(ei.value)
    q.clear_quota_block()
    assert r.run(fn) == "ok"


def test_monthly_quota_fails_fast():
    waits, r = _retry()
    calls, fn = _failing(MONTHLY)
    with pytest.raises(RateLimitError):
        r.run(fn)
    assert calls["n"] == 1 and waits == []
    assert q.quota_block().window == "month"


def test_env_raises_the_wait_limit_so_daily_quota_waits(monkeypatch):
    monkeypatch.setenv(q.MAX_QUOTA_WAIT_ENV, "90000")
    waits, r = _retry()
    calls, fn = _failing(DAILY)
    assert r.run(fn) == "ok"
    assert waits == [34318.0]


def test_constructor_limit_overrides_env(monkeypatch):
    monkeypatch.setenv(q.MAX_QUOTA_WAIT_ENV, "90000")
    waits, r = _retry(max_quota_wait=0)
    _, fn = _failing(RPM)
    with pytest.raises(RateLimitError):
        r.run(fn)
    assert waits == []


def test_quota_wait_budget():
    waits, r = _retry(max_quota_waits=2)
    calls, fn = _failing(RPM, RPM, RPM)
    with pytest.raises(RateLimitError) as ei:
        r.run(fn)
    assert waits == [5.0, 5.0] and calls["n"] == 3
    assert "max_quota_waits=2" in " ".join(ei.value.__notes__)


def test_quota_wait_respects_max_elapsed():
    t = {"now": 0.0}
    waits, r = _retry(max_elapsed=3.0, monotonic=lambda: t["now"])
    _, fn = _failing(RPM)
    with pytest.raises(RateLimitError):
        r.run(fn)
    assert waits == []


def test_quota_unaware_instance_uses_the_ladder():
    waits, r = _retry(quota_aware=False)
    _, fn = _failing(DAILY)
    assert r.run(fn) == "ok"
    assert waits == [2.0]


def test_generic_429_still_uses_the_ladder():
    waits, r = _retry()
    _, fn = _failing("Error code: 429 - Rate limit exceeded")
    assert r.run(fn) == "ok"
    assert waits == [2.0]


def test_async_per_minute_wait_and_daily_fail_fast():
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    r = TransientRetry(asleep=asleep, sleep=lambda w: pytest.fail("sync sleep in async path"))
    calls, fn = _failing(RPM, DAILY)

    async def afn():
        return fn()

    with pytest.raises(RateLimitError):
        asyncio.run(r.arun(afn))
    assert waits == [5.0] and calls["n"] == 2
    with pytest.raises(q.KitQuotaBlocked):
        asyncio.run(r.arun(afn))


# --------------------------------------------------------------------------
# Circuit-breaker deadline (1.4.1): fixed at the reset, never re-armed by the
# calls it blocks. 1.4.0 re-noted the blocked call's stale "(in Ns)" as fresh,
# so every blocked call pushed the deadline N seconds further.
# --------------------------------------------------------------------------

class _Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock(1_796_000_000.0)
    monkeypatch.setattr(q, "_wall", c)
    return c


def _exhaust_daily(r):
    calls, fn = _failing(DAILY)  # "(in 34317s)"
    with pytest.raises(RateLimitError):
        r.run(fn)
    return calls, fn


def test_blocked_calls_do_not_extend_the_breaker(clock):
    _, r = _retry()
    calls, fn = _exhaust_daily(r)
    deadline = q._blocked[0]
    assert deadline == q.quota_block().reset_epoch
    t0 = clock.t
    for dt in (1_000, 20_000, 34_000):  # blocked calls well inside the window
        clock.t = t0 + dt
        with pytest.raises(q.KitQuotaBlocked):
            r.run(fn)
        assert q._blocked[0] == deadline
    assert calls["n"] == 1


def test_breaker_lifts_at_the_original_reset_despite_blocked_calls(clock):
    _, r = _retry()
    calls, fn = _exhaust_daily(r)
    t0 = clock.t
    for dt in range(300, 34_200, 300):  # a caller every 5 min, like ORCA's API
        clock.t = t0 + dt
        with pytest.raises(q.KitQuotaBlocked):
            r.run(fn)
    clock.t = t0 + 34_318
    assert q.quota_block() is None
    assert r.run(fn) == "ok" and calls["n"] == 2


def test_blocked_call_close_to_the_reset_waits_out_the_remaining_time(clock):
    waits, r = _retry()
    calls, fn = _exhaust_daily(r)
    t0 = clock.t
    clock.t = t0 + 34_317 - 100  # 100 s left, below max_quota_wait (900 s)

    def sleep(w):
        waits.append(w)
        clock.t += w

    r._sleep = sleep
    assert r.run(fn) == "ok"
    assert waits == [pytest.approx(101.0)] and calls["n"] == 2


def test_blocked_quota_reports_the_remaining_time(clock):
    _, r = _retry()
    _, fn = _exhaust_daily(r)
    clock.t += 30_000
    with pytest.raises(q.KitQuotaBlocked) as ei:
        r.run(fn)
    assert q.quota_from_exception(ei.value).reset_in == pytest.approx(4_317.0)
