"""Tests for TransientRetry's wiring into the LangChain ``ChatKIT`` surface.

The retry core itself is covered in ``test_retry.py``. Here we verify that the
model actually runs its four transport methods under that core, that streaming
retries only cover OPENING the stream, and that nesting one entry point inside
another does not multiply the attempt budget.

These call ``_generate``/``_stream`` directly, so they pin the wrappers but say
nothing about which of them a public call actually reaches. That routing — and
the whole-call retry ``invoke()``/``ainvoke()`` get from it — is covered in
``test_invoke_path.py``.

Hermetic: the parent ``ChatOpenAI`` transport methods are monkeypatched and
backoff runs on injected fake clocks, so no network and no wall-clock sleeping.
"""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from chatkit.client import get_kit_model, make_chat_kit_class
from chatkit.retry import SHARED_RETRY, TransientRetry


@pytest.fixture(scope="module")
def ChatKIT():
    return make_chat_kit_class()


@pytest.fixture
def model(ChatKIT):
    return ChatKIT(
        api_key="sk-test", base_url="https://example.invalid/v1", model="kit.x",
    )


def _result(text="ok"):
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _chunk(text):
    return ChatGenerationChunk(message=AIMessageChunk(content=text))


def _fake_clocks():
    """Return (waits, sync_sleep, async_sleep) sharing one recording list."""
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    return waits, waits.append, asleep


# ---------------------------------------------------------------------------
# Non-streaming paths
# ---------------------------------------------------------------------------

class TestGenerateRetry:
    def test_retries_transient_then_succeeds(self, model, monkeypatch):
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)
        n = {"i": 0}

        def fake_generate(self, *a, **k):
            n["i"] += 1
            if n["i"] <= 2:
                raise Exception("Open WebUI: Server Connection Error")
            return _result()

        monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
        assert model._generate([]).generations[0].message.content == "ok"
        assert n["i"] == 3
        assert waits == [2.0, 5.0]

    def test_deterministic_error_is_not_retried(self, model, monkeypatch):
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)
        n = {"i": 0}

        def fake_generate(self, *a, **k):
            n["i"] += 1
            raise Exception("401 unauthorized")

        monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
        with pytest.raises(Exception, match="401"):
            model._generate([])
        assert n["i"] == 1
        assert waits == []

    def test_retry_false_disables(self, model, monkeypatch):
        waits, sleep, _ = _fake_clocks()
        model._retry = False
        n = {"i": 0}

        def fake_generate(self, *a, **k):
            n["i"] += 1
            raise Exception("503 service unavailable")

        monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
        with pytest.raises(Exception, match="503"):
            model._generate([])
        assert n["i"] == 1
        assert waits == []


class TestAgenerateRetry:
    def test_async_path_retries_without_blocking_sleep(self, model, monkeypatch):
        waits, sleep, asleep = _fake_clocks()
        # No sync sleep injected: if the async path wrongly used run()/time.sleep
        # this test would block on real seconds instead of recording waits.
        model._retry = TransientRetry(asleep=asleep)
        n = {"i": 0}

        async def fake_agenerate(self, *a, **k):
            n["i"] += 1
            if n["i"] <= 2:
                raise Exception("429 rate limit")
            return _result("async-ok")

        monkeypatch.setattr(ChatOpenAI, "_agenerate", fake_agenerate)
        res = asyncio.run(model._agenerate([]))
        assert res.generations[0].message.content == "async-ok"
        assert waits == [2.0, 5.0]


# ---------------------------------------------------------------------------
# Streaming paths — retry covers opening the stream only
# ---------------------------------------------------------------------------

class TestStreamRetry:
    def test_retries_failure_before_first_chunk(self, model, monkeypatch):
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)
        n = {"i": 0}

        def fake_stream(self, *a, **k):
            n["i"] += 1
            if n["i"] <= 1:
                raise Exception("connection reset")
            yield _chunk("a")
            yield _chunk("b")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        chunks = list(model._stream([]))
        assert [c.message.content for c in chunks] == ["a", "b"]
        assert n["i"] == 2
        assert waits == [2.0]

    def test_midstream_failure_propagates_unretried(self, model, monkeypatch):
        """Re-running a partly-consumed stream would duplicate emitted text."""
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)
        n = {"i": 0}

        def fake_stream(self, *a, **k):
            n["i"] += 1
            yield _chunk("a")
            raise Exception("connection reset")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        seen = []
        with pytest.raises(Exception, match="connection reset"):
            for chunk in model._stream([]):
                seen.append(chunk.message.content)
        assert seen == ["a"]
        assert n["i"] == 1
        assert waits == []

    def test_async_stream_retries_open(self, model, monkeypatch):
        waits, _, asleep = _fake_clocks()
        model._retry = TransientRetry(asleep=asleep)
        n = {"i": 0}

        async def fake_astream(self, *a, **k):
            n["i"] += 1
            if n["i"] <= 1:
                raise Exception("502 bad gateway")
            yield _chunk("a")

        monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)

        async def drive():
            return [c.message.content async for c in model._astream([])]

        assert asyncio.run(drive()) == ["a"]
        assert waits == [2.0]

    def test_empty_stream_is_not_an_error(self, model, monkeypatch):
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)

        def fake_stream(self, *a, **k):
            return iter(())

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        assert list(model._stream([])) == []
        assert waits == []


# ---------------------------------------------------------------------------
# Re-entrancy — the reason _IN_RETRY exists
# ---------------------------------------------------------------------------

class TestNoNestedLadders:
    def test_generate_delegating_to_stream_runs_one_ladder(self, model, monkeypatch):
        """A ``_generate`` that delegates into ``self._stream`` runs one ladder.

        Both are wrapped, so without the re-entrancy guard the ladders would nest
        and the attempt budget would multiply. Exactly one ladder must run. The
        delegation is stubbed here (this fixture's model has ``streaming`` unset);
        ``test_invoke_path.py`` covers the real one ChatKIT performs under
        ``streaming=True``.
        """
        waits, sleep, _ = _fake_clocks()
        model._retry = TransientRetry(sleep=sleep)
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 2:
                raise Exception("503 service unavailable")
            yield _chunk("done")

        def fake_generate(self, *a, **k):
            # mirrors ChatOpenAI's streaming delegation
            list(self._stream(*a, **k))
            return _result("via-stream")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)

        assert model._generate([]).generations[0].message.content == "via-stream"
        assert opens["i"] == 3          # 1 initial + 2 retries, not 2x2 nested
        assert waits == [2.0, 5.0]      # one ladder, not a restarted one


# ---------------------------------------------------------------------------
# Factory defaults
# ---------------------------------------------------------------------------

class TestGetKitModelDefaults:
    def test_sdk_retries_off_by_default_so_backoff_is_not_doubled(self):
        m = get_kit_model("kit.x", preflight=False, api_key="sk-test")
        assert m.max_retries == 0
        assert m._retry is None                      # -> SHARED_RETRY
        assert m._effective_retry() is SHARED_RETRY

    def test_retry_false_is_honoured(self):
        m = get_kit_model("kit.x", preflight=False, api_key="sk-test", retry=False, max_retries=3)
        assert m._effective_retry() is None
        assert m.max_retries == 3

    def test_explicit_instance_is_used(self):
        own = TransientRetry()
        m = get_kit_model("kit.x", preflight=False, api_key="sk-test", retry=own)
        assert m._effective_retry() is own
