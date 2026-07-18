"""Unit tests for the provider-agnostic transient-error retry core.

Hermetic: backoff is driven by an injected fake clock (``sleep=waits.append``),
so no wall-clock time passes and no network is touched. This is chatkit's core
(langchain-free) surface — these tests must pass with only ``openai``/``httpx``
installed.
"""

from __future__ import annotations

import types

import pytest

from chatkit import TransientRetry, create_with_retry, is_transient_error


def _client(create):
    return types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )


def test_is_transient_error_classifies():
    assert is_transient_error(Exception("Open WebUI: Server Connection Error"))
    assert is_transient_error(Exception("429 rate limit"))
    assert not is_transient_error(Exception("401 unauthorized"))
    # Auth wins even if a transient-looking token co-occurs.
    assert not is_transient_error(Exception("401 unauthorized (connection error)"))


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
