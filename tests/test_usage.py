"""Token accounting (``chatkit.usage``) and its wiring into both surfaces.

Hermetic: ``ChatOpenAI._stream``/``._astream`` are monkeypatched, the raw client
is a stub, nothing touches the network.

What must hold:

* ``ChatKIT`` asks for streamed usage by default. ``ChatOpenAI`` leaves
  ``stream_usage`` off for any custom ``base_url``, so before this every streamed
  KIT call — ChatKIT's default — came back with no usage at all.
* Every completed call is recorded once, on each entry point, with the cached
  part of the prompt kept apart, and "not reported" kept apart from "zero".
* Failed attempts record nothing, so a retried call is counted once.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from chatkit import raw, usage
from chatkit.client import get_kit_model
from chatkit.retry import TransientRetry

TRANSIENT = "boom-transient"


@pytest.fixture(autouse=True)
def _clean_usage(monkeypatch):
    monkeypatch.delenv(usage.USAGE_LOG_ENV, raising=False)
    usage.reset_usage()
    yield
    usage.reset_usage()


def _model(**kwargs):
    return get_kit_model(
        "kit.x",
        api_key="sk-test",
        base_url="https://example.invalid/v1",
        preflight=False,
        retry=TransientRetry(sleep=lambda w: None, is_transient=lambda e: TRANSIENT in str(e)),
        **kwargs,
    )


def _chunk(text, usage_metadata=None):
    return ChatGenerationChunk(
        message=AIMessageChunk(content=text, usage_metadata=usage_metadata))


def _um(inp, out, cache_read=None):
    um = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    if cache_read is not None:
        um["input_token_details"] = {"cache_read": cache_read}
    return um


# --------------------------------------------------------------------------
# The tracker itself
# --------------------------------------------------------------------------

def test_tracker_sums_and_weights_cached_tokens():
    usage.USAGE.record("m", input_tokens=1000, output_tokens=100, cache_read_tokens=800)
    usage.USAGE.record("m", input_tokens=500, output_tokens=50, cache_read_tokens=0)
    u = usage.USAGE.snapshot()["m"]
    assert (u.calls, u.input_tokens, u.output_tokens, u.cache_read_tokens) == (2, 1500, 150, 800)
    assert u.calls_with_cache_info == 2
    assert u.fresh_input_tokens == 700
    assert u.cache_hit_ratio == pytest.approx(800 / 1500)
    # fresh 700 + 0.1 * 800 + output 150
    assert u.quota_tokens() == pytest.approx(930)


def test_unreported_cache_is_not_zero_cache():
    usage.USAGE.record("m", input_tokens=1000, output_tokens=10)
    u = usage.USAGE.snapshot()["m"]
    assert u.calls == 1 and u.calls_with_cache_info == 0
    assert u.cache_hit_ratio is None  # unknown, not 0 %


def test_summary_has_per_model_and_total():
    usage.USAGE.record("a", input_tokens=10, output_tokens=1, cache_read_tokens=5)
    usage.USAGE.record("b", input_tokens=20, output_tokens=2)
    s = usage.usage_summary()
    assert set(s) == {"a", "b", "_total"}
    assert s["_total"]["calls"] == 2 and s["_total"]["input_tokens"] == 30
    json.dumps(s)  # serialisable


def test_jsonl_log_is_opt_in(tmp_path, monkeypatch):
    log = tmp_path / "usage.jsonl"
    usage.USAGE.record("m", input_tokens=1, output_tokens=1)
    assert not log.exists()
    monkeypatch.setenv(usage.USAGE_LOG_ENV, str(log))
    usage.USAGE.record("m", input_tokens=100, output_tokens=7, cache_read_tokens=60)
    usage.USAGE.record("m", input_tokens=50, output_tokens=3)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [(r["input_tokens"], r["cache_read_tokens"], r["output_tokens"]) for r in lines] == [
        (100, 60, 7), (50, None, 3)]
    assert all(r["model"] == "m" for r in lines)


def test_unwritable_log_never_breaks_a_call(tmp_path, monkeypatch):
    monkeypatch.setenv(usage.USAGE_LOG_ENV, str(tmp_path / "no-such-dir" / "u.jsonl"))
    usage.USAGE.record("m", input_tokens=1, output_tokens=1)
    assert usage.USAGE.snapshot()["m"].calls == 1


def test_record_usage_reads_langchain_usage_metadata():
    assert usage.record_usage("m", None) is False
    assert usage.record_usage("m", _um(300, 20, cache_read=256)) is True
    u = usage.USAGE.snapshot()["m"]
    assert (u.input_tokens, u.cache_read_tokens, u.output_tokens) == (300, 256, 20)


# --------------------------------------------------------------------------
# ChatKIT (LangChain surface)
# --------------------------------------------------------------------------

def test_chatkit_requests_streamed_usage_by_default():
    model = _model()
    assert model.stream_usage is True
    assert model._should_stream_usage() is True


def test_explicit_stream_usage_false_wins():
    model = _model(stream_usage=False)
    assert model.stream_usage is False
    assert model._should_stream_usage() is False


def test_streamed_invoke_records_usage_once(monkeypatch):
    def fake_stream(self, *a, **k):
        yield _chunk("hel")
        yield _chunk("lo")
        yield _chunk("", usage_metadata=_um(1200, 30, cache_read=1024))  # final usage chunk

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    msg = _model().invoke("hi")
    assert msg.usage_metadata["input_tokens"] == 1200
    u = usage.USAGE.snapshot()["kit.x"]
    assert (u.calls, u.input_tokens, u.cache_read_tokens, u.output_tokens) == (1, 1200, 1024, 30)


def test_public_stream_records_usage(monkeypatch):
    def fake_stream(self, *a, **k):
        yield _chunk("a")
        yield _chunk("", usage_metadata=_um(10, 2))

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    list(_model().stream("hi"))
    u = usage.USAGE.snapshot()["kit.x"]
    assert u.calls == 1 and u.calls_with_cache_info == 0


def test_async_invoke_records_usage(monkeypatch):
    async def fake_astream(self, *a, **k):
        yield _chunk("a")
        yield _chunk("", usage_metadata=_um(40, 4, cache_read=32))

    monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)
    asyncio.run(_model().ainvoke("hi"))
    assert usage.USAGE.snapshot()["kit.x"].cache_read_tokens == 32


def test_retried_call_is_counted_once(monkeypatch):
    opens = {"i": 0}

    def fake_stream(self, *a, **k):
        opens["i"] += 1
        if opens["i"] == 1:
            yield _chunk("partial")
            raise Exception(TRANSIENT)
        yield _chunk("ok", usage_metadata=_um(100, 5))

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    _model().invoke("hi")
    assert opens["i"] == 2
    assert usage.USAGE.snapshot()["kit.x"].calls == 1


def test_stream_without_usage_records_nothing(monkeypatch):
    def fake_stream(self, *a, **k):
        yield _chunk("no usage here")

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    _model().invoke("hi")
    assert usage.USAGE.snapshot() == {}


def test_non_streaming_result_maps_cached_tokens():
    """Real langchain-openai mapping: prompt_tokens_details.cached_tokens -> cache_read."""
    model = _model(streaming=False)
    response = {
        "id": "x", "object": "chat.completion", "created": 0, "model": "kit.x",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 12, "total_tokens": 912,
                  "prompt_tokens_details": {"cached_tokens": 768}},
    }
    model._create_chat_result(response)
    u = usage.USAGE.snapshot()["kit.x"]
    assert (u.calls, u.input_tokens, u.cache_read_tokens, u.output_tokens) == (1, 900, 768, 12)


# --------------------------------------------------------------------------
# Raw OpenAI-SDK surface
# --------------------------------------------------------------------------

class _FakeCompletions:
    def __init__(self, response):
        self.response = response

    def create(self, **kwargs):
        return self.response


def _fake_client(response):
    return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(response)))


def test_kit_chat_create_records_usage():
    resp = SimpleNamespace(
        model="kit.y",
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=40)))
    out = raw.kit_chat_create(_fake_client(resp), model="kit.y", messages=[])
    assert out is resp
    u = usage.USAGE.snapshot()["kit.y"]
    assert (u.input_tokens, u.cache_read_tokens, u.output_tokens) == (50, 40, 5)


def test_kit_chat_create_without_cache_details():
    resp = {"usage": {"prompt_tokens": 7, "completion_tokens": 1}}
    raw.kit_chat_create(_fake_client(resp), model="kit.y", messages=[])
    u = usage.USAGE.snapshot()["kit.y"]
    assert u.calls == 1 and u.calls_with_cache_info == 0


def test_kit_chat_create_streaming_is_not_recorded():
    raw.kit_chat_create(_fake_client(iter(())), model="kit.y", messages=[], stream=True)
    assert usage.USAGE.snapshot() == {}
