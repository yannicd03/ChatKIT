"""Unit tests for the provider-agnostic transient-error retry core.

Hermetic: backoff is driven by an injected fake clock (``sleep=waits.append``),
so no wall-clock time passes and no network is touched. This is chatkit's core
(langchain-free) surface — these tests must pass with only ``openai``/``httpx``
installed.
"""

from __future__ import annotations

import asyncio
import random
import sys
import types

import httpx
import openai
import pytest

from chatkit import (
    SHARED_RETRY,
    TransientRetry,
    create_with_retry,
    is_timeout_error,
    is_transient_error,
    is_transient_message,
)


def _client(create):
    return types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )


def _status_error(cls, status: int, detail: str):
    """An openai.APIStatusError of ``cls`` shaped exactly as the SDK builds one."""
    request = httpx.Request("POST", "https://chat.kit.edu/api/chat/completions")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    return cls(f"Error code: {status} - {{'detail': {detail!r}}}", response=response, body=None)


def test_is_transient_error_classifies():
    assert is_transient_error(Exception("Open WebUI: Server Connection Error"))
    assert is_transient_error(Exception("429 rate limit"))
    assert not is_transient_error(Exception("401 unauthorized"))
    # Auth wins even if a transient-looking token co-occurs.
    assert not is_transient_error(Exception("401 unauthorized (connection error)"))


# Real error strings seen on the KIT endpoint, with the verdict each one must get.
# The four marked REGRESSION are the ones plain substring matching got wrong: it
# missed three transient KIT failures and retried a deterministic context overflow
# ten times over ~10 min of backoff because "150000" contains "500".
MESSAGE_CASES = [
    # --- transient ----------------------------------------------------------
    pytest.param(
        "litellm.APIConnectionError: APIConnectionError: OpenAIException - "
        "Response payload is not completed",
        True, id="litellm-payload-not-completed",  # REGRESSION
    ),
    pytest.param(
        "Error code: 400 - {'detail': 'litellm.APIConnectionError: "
        "Response payload is not completed'}",
        True, id="gateway-wrapped-400",  # REGRESSION
    ),
    pytest.param(
        "peer closed connection without sending complete message body "
        "(incomplete chunked read)",
        True, id="peer-closed-connection",  # REGRESSION
    ),
    pytest.param(
        "Error code: 503 - service unavailable (request_id=a401f)",
        True, id="503-with-401-in-request-id",  # REGRESSION
    ),
    pytest.param("Error code: 400 - {'detail': 'Open WebUI: Server Connection Error'}",
                 True, id="open-webui-400"),
    pytest.param("Open WebUI: Server Connection Error", True, id="open-webui-bare"),
    pytest.param("Request timed out.", True, id="sdk-timeout"),
    pytest.param("Connection error.", True, id="sdk-connection-error"),
    pytest.param("503 service unavailable", True, id="bare-503"),
    pytest.param("429 rate limit", True, id="bare-429"),
    pytest.param("Error code: 502 - Bad Gateway", True, id="502"),
    pytest.param("connection reset by peer", True, id="connection-reset"),
    # --- deterministic ------------------------------------------------------
    pytest.param(
        "Error code: 400 - This model's maximum context length is 150000 tokens. "
        "However, you requested 162144 tokens",
        False, id="context-overflow",  # REGRESSION
    ),
    pytest.param("Error code: 404 - Model not found", False, id="404-model-not-found"),
    pytest.param("Error code: 400 - Not the same number of function calls and responses",
                 False, id="400-tool-call-mismatch"),
    pytest.param("401 unauthorized", False, id="bare-401"),
    pytest.param("Error code: 403 - Forbidden", False, id="403"),
    pytest.param("invalid api key", False, id="invalid-api-key"),
    pytest.param("Error code: 400 - {'detail': 'ExceededBudget'}", False, id="budget"),
]


@pytest.mark.parametrize("message,transient", MESSAGE_CASES)
def test_is_transient_error_on_real_messages(message, transient):
    assert is_transient_error(Exception(message)) is transient


@pytest.mark.parametrize("message,transient", MESSAGE_CASES)
def test_is_transient_message_matches_exception_verdict(message, transient):
    """The string-level helper (used on errors read back from result files)."""
    assert is_transient_message(message) is transient


def test_openai_connection_and_timeout_errors_are_transient():
    request = httpx.Request("POST", "https://chat.kit.edu/api/chat/completions")
    assert is_transient_error(openai.APIConnectionError(request=request))
    assert is_transient_error(openai.APITimeoutError(request=request))


def test_openai_status_errors_classify_by_status():
    assert is_transient_error(_status_error(openai.RateLimitError, 429, "slow down"))
    assert is_transient_error(
        _status_error(openai.InternalServerError, 500, "internal server error")
    )
    assert not is_transient_error(
        _status_error(openai.AuthenticationError, 401, "invalid token")
    )


def test_openai_400_transient_only_with_gateway_body():
    """A 400 is deterministic unless the gateway put a connection failure in it."""
    gateway = _status_error(
        openai.BadRequestError, 400,
        "litellm.APIConnectionError: Response payload is not completed",
    )
    overflow = _status_error(
        openai.BadRequestError, 400,
        "This model's maximum context length is 150000 tokens. "
        "However, you requested 162144 tokens",
    )
    assert is_transient_error(gateway)
    assert not is_transient_error(overflow)


def test_httpx_remote_protocol_error_is_transient():
    exc = httpx.RemoteProtocolError(
        "peer closed connection without sending complete message body "
        "(incomplete chunked read)"
    )
    assert is_transient_error(exc)


def test_httpx_local_protocol_error_is_not_transient():
    """LocalProtocolError shares httpx's TransportError base but is our own bug."""
    assert not is_transient_error(httpx.LocalProtocolError("bad header value"))


def test_transient_cause_is_found_through_the_chain():
    """The decisive signal often sits under a wrapper with a blameless message."""
    cause = httpx.ConnectTimeout("")
    wrapped = RuntimeError("agent step failed")
    wrapped.__cause__ = cause
    assert is_transient_error(wrapped)

    implicit = RuntimeError("agent step failed")
    implicit.__context__ = httpx.ReadError("")
    assert is_transient_error(implicit)


def test_known_status_outranks_a_transient_looking_cause():
    """A deterministic 4xx stays deterministic even when raised from a transport error.

    Deliberate: the status is the provider's own verdict on the request, and this is
    what stops a context overflow from burning the whole backoff ladder.
    """
    overflow = _status_error(
        openai.BadRequestError, 400, "maximum context length is 150000 tokens"
    )
    overflow.__cause__ = httpx.ReadError("")
    assert not is_transient_error(overflow)


def test_cyclic_cause_chain_terminates():
    a = Exception("first link")
    b = Exception("second link")
    a.__cause__ = b
    b.__cause__ = a
    assert is_transient_error(a) is False  # must return, not spin


def test_custom_is_transient_predicate_is_honoured():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, is_transient=lambda exc: "retry me" in str(exc))
    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] == 1:
            raise Exception("retry me")
        return "OK"

    assert r.run(fn) == "OK"
    assert waits == [2.0]
    # ...and the injected predicate fully replaces the default classifier.
    with pytest.raises(Exception, match="503"):
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))


def test_transient_retry_escalates_and_resets():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append)
    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] <= 3:
            raise Exception("503 service unavailable")
        return "OK"

    assert r.run(fn) == "OK"
    assert waits == [2.0, 5.0, 10.0]
    assert r.level == 0  # reset after success


def test_transient_retry_reraises_deterministic():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append)
    with pytest.raises(Exception, match="invalid api key"):
        r.run(lambda: (_ for _ in ()).throw(Exception("invalid api key")))
    assert waits == []


def test_transient_retry_gives_up_after_max_attempts():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, max_attempts=2)
    with pytest.raises(Exception, match="503"):
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))
    assert len(waits) == 1  # one retry attempted, then gave up


def test_create_with_retry_wraps_client():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append)
    n = {"i": 0}

    def create(**kw):
        n["i"] += 1
        if n["i"] == 1:
            raise Exception("connection reset")
        return "resp"

    out = create_with_retry(_client(create), retry=r, model="m", messages=[])
    assert out == "resp"
    assert waits == [2.0]


def test_sequential_level_persists_across_calls_and_resets_on_success():
    """One caller, several calls: the ladder walks 2, 5, 10 and survives give-ups.

    Pins the behaviour the concurrency fix must not disturb — a give-up must not
    consume a rung, so each call starts where the last one left off.
    """
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, max_attempts=2)

    def boom():
        raise Exception("503 service unavailable")

    for _ in range(3):
        with pytest.raises(Exception, match="503"):
            r.run(boom)
    assert waits == [2.0, 5.0, 10.0]  # one retry per call, ladder persists across them
    assert r.level == 3

    assert r.run(lambda: "OK") == "OK"
    assert r.level == 0


def test_run_and_arun_share_one_ladder():
    """Sync and async entry points on one instance escalate and reset the same ramp."""
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    r = TransientRetry(sleep=waits.append, asleep=asleep, max_attempts=2)

    def boom():
        raise Exception("503 service unavailable")

    async def aboom():
        raise Exception("503 service unavailable")

    with pytest.raises(Exception, match="503"):
        r.run(boom)
    with pytest.raises(Exception, match="503"):
        asyncio.run(r.arun(aboom))
    with pytest.raises(Exception, match="503"):
        r.run(boom)
    assert waits == [2.0, 5.0, 10.0]  # one ladder, walked by both entry points

    async def aok():
        return "OK"

    assert asyncio.run(r.arun(aok)) == "OK"
    assert r.level == 0  # ...and an async success resets what a sync failure raised


# ---------------------------------------------------------------------------
# Concurrency: the ramp escalates per outage WAVE, not per caller
# ---------------------------------------------------------------------------

class _Herd:
    """Releases ``size`` concurrent callers together, once per retry round.

    Without this the fake async clock never suspends, so ``asyncio.gather`` would
    run each caller to completion in turn and the "many callers, one blip" shape —
    the whole point of these tests — would never occur.
    """

    def __init__(self, size: int):
        self.size = size
        self._arrived = 0
        self._gate = asyncio.Event()

    async def wave(self) -> None:
        self._arrived += 1
        if self._arrived >= self.size:
            self._arrived = 0
            gate, self._gate = self._gate, asyncio.Event()  # arm the next wave
            gate.set()
            return
        await self._gate.wait()


def _gather_herd(retry: TransientRetry, failures: int, size: int = 8):
    """Run ``size`` concurrent callers that each fail ``failures`` times, then succeed."""
    herd = _Herd(size)

    async def caller(idx: int):
        seen = {"n": 0}

        async def fn():
            await herd.wave()  # every attempt is a synchronised round
            seen["n"] += 1
            if seen["n"] <= failures:
                raise Exception("Open WebUI: Server Connection Error")
            return f"ok-{idx}"

        return await retry.arun(fn)

    async def drive():
        return await asyncio.gather(*(caller(i) for i in range(size)))

    return asyncio.run(drive())


def test_one_blip_costs_eight_concurrent_callers_one_step_each():
    """THE probe: one endpoint blip, eight callers in flight.

    Before the fix the shared level was bumped once per failing caller, handing out
    2, 5, 10, 20, 40, 80, 160, 300 — one unlucky agent slept five minutes for a
    single hiccup. All eight failed in the same wave, so all eight wait ``steps[0]``.
    """
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    r = TransientRetry(asleep=asleep)
    assert _gather_herd(r, failures=1) == [f"ok-{i}" for i in range(8)]
    assert waits == [2.0] * 8
    assert r.level == 0  # every caller succeeded on the retry: ramp reset


def test_a_second_wave_escalates_one_step():
    """Two rounds of failure: wave 1 waits steps[0], wave 2 steps[1] — once each."""
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    r = TransientRetry(asleep=asleep)
    _gather_herd(r, failures=2)
    assert sorted(waits) == [2.0] * 8 + [5.0] * 8
    assert r.level == 0


# ---------------------------------------------------------------------------
# Jitter — so a herd that failed together does not wake together
# ---------------------------------------------------------------------------

def test_jitter_defaults_to_zero_so_explicit_instances_stay_exact():
    assert TransientRetry().jitter == 0.0


def test_shared_retry_jitters_because_its_callers_are_concurrent():
    """SHARED_RETRY is the instance concurrent production callers share."""
    assert SHARED_RETRY.jitter > 0


def test_jitter_scales_each_wait_by_the_injected_rng():
    waits: list[float] = []
    rolls = iter([0.0, 1.0, 0.5])  # -> factors 0.75, 1.25, 1.00
    r = TransientRetry(
        sleep=waits.append, max_attempts=2, jitter=0.25, rng=lambda: next(rolls)
    )

    def boom():
        raise Exception("503 service unavailable")

    for _ in range(3):
        with pytest.raises(Exception, match="503"):
            r.run(boom)
    assert waits == [pytest.approx(1.5), pytest.approx(6.25), pytest.approx(10.0)]


def test_jitter_stays_within_bounds_and_actually_varies():
    waits: list[float] = []
    r = TransientRetry(
        steps=(10.0,), max_attempts=20, sleep=waits.append,
        jitter=0.25, rng=random.Random(7).random,
    )
    with pytest.raises(Exception, match="503"):
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))
    assert len(waits) == 19
    assert all(7.5 <= w <= 12.5 for w in waits)
    assert len(set(waits)) > 1  # de-synced, not a lockstep herd


# ---------------------------------------------------------------------------
# Timeout classification and its separate budget
# ---------------------------------------------------------------------------

def _request():
    return httpx.Request("POST", "https://chat.kit.edu/api/chat/completions")


def _timeout_chain():
    wrapped = RuntimeError("agent step failed")
    wrapped.__cause__ = httpx.ConnectTimeout("")
    return wrapped


TIMEOUT_CASES = [
    # --- timeouts -----------------------------------------------------------
    pytest.param(openai.APITimeoutError(request=_request()), True, id="openai-apitimeout"),
    pytest.param(httpx.ReadTimeout(""), True, id="httpx-readtimeout"),
    pytest.param(_timeout_chain(), True, id="timeout-under-a-wrapper"),
    pytest.param(TimeoutError("nope"), True, id="builtin-timeouterror"),
    pytest.param(asyncio.TimeoutError(), True, id="asyncio-timeouterror"),
    # 504 is the KIT gateway reporting its own 600 s limit; body says nothing.
    pytest.param(_status_error(openai.InternalServerError, 504, "upstream is sad"),
                 True, id="504-by-status"),
    pytest.param(_status_error(openai.APIStatusError, 408, "client took too long"),
                 True, id="408-by-status"),
    pytest.param(Exception("Request timed out."), True, id="sdk-timeout-string"),
    # --- not timeouts (but some of them ARE transient) ----------------------
    pytest.param(openai.APIConnectionError(request=_request()), False, id="connection-error"),
    pytest.param(_status_error(openai.InternalServerError, 503, "service unavailable"),
                 False, id="503"),
    pytest.param(
        _status_error(openai.BadRequestError, 400,
                      "This model's maximum context length is 150000 tokens"),
        False, id="context-overflow",
    ),
    pytest.param(Exception("Open WebUI: Server Connection Error"), False, id="open-webui"),
]


@pytest.mark.parametrize("exc,timeout", TIMEOUT_CASES)
def test_is_timeout_error_table(exc, timeout):
    assert is_timeout_error(exc) is timeout


def _notes(exc: BaseException) -> str:
    """Give-up reason as attached by the retry (3.11+; empty string on 3.10)."""
    return " ".join(getattr(exc, "__notes__", []))


def test_timeouts_get_their_own_smaller_budget():
    """A request that deterministically times out is slow, not flaky (ORCA ADR-035).

    Ten attempts at ``timeout=600`` is ~115 min of nothing; three is 30.
    """
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append)  # default max_attempts=10
    n = {"i": 0}

    def fn():
        n["i"] += 1
        raise openai.APITimeoutError(request=_request())

    with pytest.raises(openai.APITimeoutError) as excinfo:
        r.run(fn)
    assert n["i"] == 3                       # not 10
    assert waits == [2.0, 5.0]
    # The ORIGINAL error is re-raised — callers and the classifier dispatch on it...
    assert is_transient_error(excinfo.value)
    # ...and the give-up reason rides along rather than replacing it.
    if sys.version_info >= (3, 11):
        assert "max_timeout_attempts=3" in _notes(excinfo.value)


def test_async_path_uses_the_same_timeout_budget():
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    r = TransientRetry(asleep=asleep)
    n = {"i": 0}

    async def fn():
        n["i"] += 1
        raise openai.APITimeoutError(request=_request())

    with pytest.raises(openai.APITimeoutError):
        asyncio.run(r.arun(fn))
    assert n["i"] == 3
    assert waits == [2.0, 5.0]


def test_mixed_timeouts_and_connection_errors_respect_both_budgets():
    """Cheap failures keep retrying; the third timeout ends the call under max_attempts."""
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append)  # max_attempts=10, max_timeout_attempts=3
    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] % 2 == 0:  # attempts 2, 4, 6 time out; the rest fail fast
            raise openai.APITimeoutError(request=_request())
        raise Exception("Open WebUI: Server Connection Error")

    with pytest.raises(openai.APITimeoutError) as excinfo:
        r.run(fn)
    assert n["i"] == 6  # 3 timeouts spent, well inside the 10-attempt budget
    assert waits == [2.0, 5.0, 10.0, 20.0, 40.0]
    if sys.version_info >= (3, 11):
        assert "3 timed-out attempt(s)" in _notes(excinfo.value)


def test_max_attempts_still_governs_non_timeout_failures():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, max_attempts=4)
    with pytest.raises(Exception, match="503") as excinfo:
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))
    assert waits == [2.0, 5.0, 10.0]
    if sys.version_info >= (3, 11):
        assert "max_attempts=4" in _notes(excinfo.value)


def test_max_elapsed_stops_before_an_over_budget_sleep():
    waits: list[float] = []
    clock = {"t": 0.0}

    def sleep(w):
        waits.append(w)
        clock["t"] += w

    r = TransientRetry(sleep=sleep, max_elapsed=10.0, monotonic=lambda: clock["t"])
    with pytest.raises(Exception, match="503") as excinfo:
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))
    # 0 + 2 <= 10, 2 + 5 <= 10, 7 + 10 > 10 -> stop instead of sleeping
    assert waits == [2.0, 5.0]
    if sys.version_info >= (3, 11):
        assert "max_elapsed=10.0" in _notes(excinfo.value)


def test_max_elapsed_is_off_by_default():
    """No wall-clock budget unless asked for: the clock is not even consulted."""
    r = TransientRetry(sleep=lambda w: None, max_attempts=2)
    assert r.max_elapsed is None
    ticks = {"n": 0}

    def clock():
        ticks["n"] += 1
        return 0.0

    r._monotonic = clock
    with pytest.raises(Exception, match="503"):
        r.run(lambda: (_ for _ in ()).throw(Exception("503 service unavailable")))
    assert ticks["n"] == 0


def test_custom_is_transient_still_spends_the_timeout_budget():
    """A custom predicate owns WHETHER to retry; timeout budgeting keeps working."""
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, is_transient=lambda exc: True)
    n = {"i": 0}

    def fn():
        n["i"] += 1
        raise TimeoutError("read timed out")

    with pytest.raises(TimeoutError):
        r.run(fn)
    assert n["i"] == 3


def test_timeout_budget_can_be_opted_out_of():
    waits: list[float] = []
    r = TransientRetry(sleep=waits.append, max_attempts=4, is_timeout=lambda exc: False)
    n = {"i": 0}

    def fn():
        n["i"] += 1
        raise openai.APITimeoutError(request=_request())

    with pytest.raises(openai.APITimeoutError):
        r.run(fn)
    assert n["i"] == 4  # max_attempts governs alone
