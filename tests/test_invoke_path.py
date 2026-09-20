"""Tests for retry coverage on the PUBLIC entry points of ``ChatKIT``.

``tests/test_retry_wiring.py`` drives ``_generate``/``_stream`` directly, which
proves the wrappers work but not that production ever reaches them. It doesn't:
``get_kit_model`` passes ``streaming=True`` explicitly, which puts ``"streaming"``
into pydantic's ``model_fields_set``, which made ``BaseChatModel._should_stream``
route ``invoke()``/``ainvoke()`` through ``_stream`` — where retry only covers
opening the stream. A KIT connection dropped mid-answer was therefore never
retried in production.

These tests go through ``invoke``/``ainvoke``/``stream`` on models built exactly
the way production builds them (``get_kit_model``), so the routing itself is
under test. Hermetic: ``ChatOpenAI._stream``/``._astream`` are monkeypatched and
backoff runs on injected fake clocks — no network, no wall-clock sleeping.

The retry predicate is injected explicitly (``"boom-transient" in str(exc)``)
rather than inherited from :func:`chatkit.retry.is_transient_error`, so these
tests assert routing and retry coverage only and stay green independently of how
the error classifier is worded.

The one exception is the last section, which deliberately does the opposite: it
drives the two exceptions production actually raised through the public entry
points with the SHIPPED classifier, so routing and classification are pinned
together. Either half alone was green while the pair was broken.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tracers._streaming import _StreamingCallbackHandler
from langchain_openai import ChatOpenAI

from chatkit.client import get_kit_model
from chatkit.retry import TransientRetry, is_timeout_error, is_transient_error

TRANSIENT = "boom-transient"
PERMANENT = "kaboom-permanent"


def _is_transient(exc: BaseException) -> bool:
    """Explicit predicate: independent of chatkit.retry's marker lists."""
    return TRANSIENT in str(exc)


def _blocking_sleep_is_a_bug(_wait):
    raise RuntimeError("time.sleep() used on a path that must sleep asynchronously")


def _clocks():
    """``(waits, retry_kwargs)`` — fake sync+async clocks sharing one record."""
    waits: list[float] = []

    async def asleep(w):
        waits.append(w)

    return waits, {"sleep": waits.append, "asleep": asleep, "is_transient": _is_transient}


def _model(**retry_kwargs):
    """A model constructed the way production constructs one (streaming=True)."""
    waits, base = _clocks()
    base.update(retry_kwargs)
    return waits, get_kit_model(
        "kit.x",
        api_key="sk-test",
        base_url="https://example.invalid/v1",
        preflight=False,
        retry=TransientRetry(**base),
    )


def _chunk(text):
    return ChatGenerationChunk(message=AIMessageChunk(content=text))


def _text(message):
    """``.content`` as a plain string, whatever ``output_version`` is in play."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


# ---------------------------------------------------------------------------
# invoke() / ainvoke() — whole-call retry
# ---------------------------------------------------------------------------

class TestInvokeWholeCallRetry:
    def test_midstream_failure_is_retried_without_duplicating_text(self, monkeypatch):
        """The defect this file exists for: a drop after byte one must re-run.

        Nothing reached the caller, so the retry replays the whole call and the
        final message must contain the successful attempt's text ONLY.
        """
        waits, model = _model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 1:
                yield _chunk("attempt1-partial")
                raise Exception(TRANSIENT)
            yield _chunk("attempt2-")
            yield _chunk("complete")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        text = _text(model.invoke("hi"))
        assert text == "attempt2-complete"
        assert "attempt1-partial" not in text
        assert opens["i"] == 2
        assert waits == [2.0]

    def test_async_midstream_failure_is_retried_on_the_async_clock(self, monkeypatch):
        """``arun``/``asyncio.sleep``, never ``run``/``time.sleep``.

        A 300 s blocking step would stall every other in-flight agent, so the
        injected sync sleep raises rather than merely being unused.
        """
        waits, model = _model(sleep=_blocking_sleep_is_a_bug)
        opens = {"i": 0}

        async def fake_astream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 1:
                yield _chunk("attempt1-partial")
                raise Exception(TRANSIENT)
            yield _chunk("attempt2-")
            yield _chunk("complete")

        monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)
        text = _text(asyncio.run(model.ainvoke("hi")))
        assert text == "attempt2-complete"
        assert "attempt1-partial" not in text
        assert opens["i"] == 2
        assert waits == [2.0]

    def test_non_transient_midstream_error_propagates_after_one_attempt(self, monkeypatch):
        waits, model = _model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            yield _chunk("partial")
            raise Exception(PERMANENT)

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        with pytest.raises(Exception, match=PERMANENT):
            model.invoke("hi")
        assert opens["i"] == 1
        assert waits == []

    def test_attempt_budget_is_not_multiplied_by_the_nested_stream(self, monkeypatch):
        """``_generate`` drives ``self._stream``; both are wrapped.

        Without ``_IN_RETRY`` the ladders would nest and ``max_attempts=3`` would
        buy 9 stream opens. It must buy exactly 3.
        """
        waits, model = _model(max_attempts=3)
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            yield _chunk("partial")
            raise Exception(TRANSIENT)

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        with pytest.raises(Exception, match=TRANSIENT):
            model.invoke("hi")
        assert opens["i"] == 3
        assert waits == [2.0, 5.0]

    def test_retry_false_disables_retry_on_the_invoke_path(self, monkeypatch):
        model = get_kit_model(
            "kit.x", api_key="sk-test", base_url="https://example.invalid/v1",
            preflight=False, retry=False,
        )
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            yield _chunk("partial")
            raise Exception(TRANSIENT)

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        with pytest.raises(Exception, match=TRANSIENT):
            model.invoke("hi")
        assert opens["i"] == 1


# ---------------------------------------------------------------------------
# .stream() — open-only retry is the documented contract, not an oversight
# ---------------------------------------------------------------------------

class TestPublicStreamKeepsOpenOnlyRetry:
    def test_midstream_failure_propagates_after_chunks_were_yielded(self, monkeypatch):
        """The caller already has the partial text; re-running would duplicate it."""
        waits, model = _model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            yield _chunk("a")
            raise Exception(TRANSIENT)

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        seen = []
        with pytest.raises(Exception, match=TRANSIENT):
            for chunk in model.stream("hi"):
                seen.append(_text(chunk))
        assert seen == ["a"]
        assert opens["i"] == 1
        assert waits == []

    def test_failure_before_the_first_chunk_is_still_retried(self, monkeypatch):
        waits, model = _model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 1:
                raise Exception(TRANSIENT)
            yield _chunk("a")
            yield _chunk("b")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        # Empty chunks filtered: langchain-core >= 1.4 appends a trailing
        # ``chunk_position="last"`` marker chunk that 1.1 does not.
        assert [t for t in (_text(c) for c in model.stream("hi")) if t] == ["a", "b"]
        assert opens["i"] == 2
        assert waits == [2.0]


# ---------------------------------------------------------------------------
# Live token consumers keep open-only retry even through invoke()
# ---------------------------------------------------------------------------

class _LiveTokenHandler(BaseCallbackHandler, _StreamingCallbackHandler):
    """Stand-in for what LangGraph ``stream_mode="messages"`` attaches.

    ``BaseChatModel._should_stream`` looks for exactly this type on the run
    manager, so its presence is how ChatKIT knows tokens are leaving the process
    as they arrive.
    """

    def __init__(self):
        self.tokens: list[str] = []

    def on_llm_new_token(self, token, **kwargs):
        self.tokens.append(token)

    def tap_output_iter(self, run_id, output):
        return output

    def tap_output_aiter(self, run_id, output):
        return output


class TestStreamingHandlerKeepsOpenOnlyRetry:
    def test_invoke_with_a_streaming_handler_does_not_replay_delivered_tokens(
        self, monkeypatch,
    ):
        waits, model = _model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            yield _chunk("live-a")
            raise Exception(TRANSIENT)

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        handler = _LiveTokenHandler()
        with pytest.raises(Exception, match=TRANSIENT):
            model.invoke("hi", config={"callbacks": [handler]})
        assert opens["i"] == 1                       # open-only: not re-run
        assert waits == []
        assert handler.tokens.count("live-a") == 1   # and nothing duplicated


# ---------------------------------------------------------------------------
# Routing regression guard
# ---------------------------------------------------------------------------

class TestRoutingRegressionGuard:
    def test_invoke_reaches_generate_and_keeps_the_streaming_transport(
        self, monkeypatch,
    ):
        """Fail loudly if langchain ever routes ``invoke()`` past ``_generate`` again.

        Whole-call retry lives in ``_generate``. If routing changes and this stops
        holding, the retry silently goes dead in production — which is exactly the
        bug this module was written for, and it must not be able to come back
        unnoticed. The second half pins the other half of the contract: buffering
        the response must not cost us the streaming HTTP transport, which is what
        keeps long KIT answers from dying with "peer closed connection".
        """
        _waits, model = _model()
        seen = {"generate": 0, "stream": 0}
        chat_kit_cls = type(model)
        real_generate = chat_kit_cls._generate

        def spy_generate(self, *a, **k):
            seen["generate"] += 1
            return real_generate(self, *a, **k)

        def fake_stream(self, *a, **k):
            seen["stream"] += 1
            yield _chunk("ok")

        monkeypatch.setattr(chat_kit_cls, "_generate", spy_generate)
        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)

        assert _text(model.invoke("hi")) == "ok"
        assert seen["generate"] == 1
        assert seen["stream"] == 1

    def test_should_stream_routing_matrix(self):
        """The three routing cases, asserted directly on the predicate."""
        _waits, model = _model()

        class _Manager:
            def __init__(self, handlers):
                self.handlers = handlers

        # Buffered caller -> _generate owns the call.
        assert model._should_stream(async_api=False) is False
        assert model._should_stream(async_api=True, run_manager=_Manager([])) is False
        # Explicit stream= kwarg (.stream()/.astream()) -> inherited routing.
        assert model._should_stream(async_api=False, stream=True) is True
        # Live token consumer attached -> inherited routing.
        assert model._should_stream(
            async_api=False, run_manager=_Manager([_LiveTokenHandler()])
        ) is True


# ---------------------------------------------------------------------------
# The production failures, end to end, with the classifier that actually ships
# ---------------------------------------------------------------------------

#: The two mid-stream failures ORCA's ab10 benchmark campaign recorded against
#: KIT in 2026-09 — one raised by httpx through the OpenAI SDK, one arriving as
#: a plain ``Exception`` with a proxied error message and no usable type.
PRODUCTION_MIDSTREAM_FAILURES = {
    "httpx-remote-protocol-error": lambda: httpx.RemoteProtocolError(
        "peer closed connection without sending complete message body "
        "(incomplete chunked read)"
    ),
    "litellm-response-payload-not-completed": lambda: Exception(
        "litellm.APIConnectionError: APIConnectionError: OpenAIException - "
        "Response payload is not completed"
    ),
}


def _production_model(**retry_kwargs):
    """A production-shaped model whose retry uses the SHIPPED classifier.

    Unlike :func:`_model` above, nothing is injected into ``is_transient``: the
    point here is that :func:`chatkit.retry.is_transient_error` itself accepts
    these errors. Only the clocks are faked.
    """
    waits: list[float] = []

    async def asleep(wait):
        waits.append(wait)

    kwargs = {"sleep": waits.append, "asleep": asleep}
    kwargs.update(retry_kwargs)
    return waits, get_kit_model(
        "kit.deepseek-v4-flash",
        api_key="sk-test",
        base_url="https://example.invalid/v1",
        preflight=False,
        retry=TransientRetry(**kwargs),
    )


class TestProductionMidStreamFailures:
    """The two real failures, through ``invoke()`` and ``ainvoke()``, undoctored.

    These are the exact errors that killed calls during ORCA's ab10 campaign
    (2026-09): ``httpx.RemoteProtocolError: peer closed connection without
    sending complete message body (incomplete chunked read)`` and
    ``litellm.APIConnectionError: ... OpenAIException - Response payload is not
    completed``. Both arrive *after* the endpoint has begun answering, and
    before 1.3.0 neither was retried — two independent defects that had to be
    fixed together to matter:

    1. **Routing.** ``get_kit_model`` passes ``streaming=True``, which routed
       ``invoke()`` through ``_stream``, where retry covers only opening the
       stream. Whole-call retry existed but production never reached it.
    2. **Classification.** Even on a retried path, the old marker list did not
       recognise either message, so the failure was re-raised as deterministic.

    Every other test in this file injects its own predicate and so cannot see
    defect 2; ``tests/test_retry.py`` classifies these strings but never routes
    a call. This class is the only place the pair is pinned together, which is
    why it uses the public entry points AND the default classifier.
    """

    @pytest.mark.parametrize(
        "make_error",
        PRODUCTION_MIDSTREAM_FAILURES.values(),
        ids=list(PRODUCTION_MIDSTREAM_FAILURES),
    )
    def test_invoke_retries_and_keeps_only_the_successful_attempt(
        self, monkeypatch, make_error,
    ):
        waits, model = _production_model()
        opens = {"i": 0}

        def fake_stream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 1:
                yield _chunk("attempt1-partial")
                raise make_error()
            yield _chunk("attempt2-")
            yield _chunk("complete")

        monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
        text = _text(model.invoke("hi"))
        assert text == "attempt2-complete"
        assert "attempt1-partial" not in text
        assert opens["i"] == 2
        assert waits == [2.0]

    @pytest.mark.parametrize(
        "make_error",
        PRODUCTION_MIDSTREAM_FAILURES.values(),
        ids=list(PRODUCTION_MIDSTREAM_FAILURES),
    )
    def test_ainvoke_retries_and_keeps_only_the_successful_attempt(
        self, monkeypatch, make_error,
    ):
        waits, model = _production_model(sleep=_blocking_sleep_is_a_bug)
        opens = {"i": 0}

        async def fake_astream(self, *a, **k):
            opens["i"] += 1
            if opens["i"] <= 1:
                yield _chunk("attempt1-partial")
                raise make_error()
            yield _chunk("attempt2-")
            yield _chunk("complete")

        monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)
        text = _text(asyncio.run(model.ainvoke("hi")))
        assert text == "attempt2-complete"
        assert "attempt1-partial" not in text
        assert opens["i"] == 2
        assert waits == [2.0]

    def test_the_shipped_classifier_is_the_one_under_test(self):
        """No injected predicate, and neither error may be read as a timeout.

        A timeout would be spent against the much smaller
        ``max_timeout_attempts`` budget, so misclassifying a dropped connection
        as one would quietly cut the retries these calls get.
        """
        _waits, model = _production_model()
        assert model._retry._is_transient is is_transient_error
        for make_error in PRODUCTION_MIDSTREAM_FAILURES.values():
            assert is_transient_error(make_error()) is True
            assert is_timeout_error(make_error()) is False
