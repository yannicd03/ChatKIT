"""Tests for ChatKIT's inbound tool-call salvage wiring.

The pure parsing logic is covered in ``test_tool_call_parsers.py``. Here we
verify that ChatKIT actually applies salvage on both transport paths:

  * non-streaming — via ``_create_chat_result`` (tested through the
    ``_salvage_into_message`` helper it delegates to);
  * streaming — via the ``_stream``/``_astream`` tail chunk that carries the
    reconstructed calls, since LangChain bypasses ``_create_chat_result`` under
    ``streaming=True``.
"""
import pytest

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from chatkit.client import (
    _salvage_into_message,
    get_kit_model,
    make_chat_kit_class,
)


@pytest.fixture(scope="module")
def ChatKIT():
    return make_chat_kit_class()


@pytest.fixture
def gemma_model(ChatKIT):
    # No network is touched by the salvage helpers; a dummy key is fine.
    # The model id is the bare FAMILY token: salvage resolves parsers by
    # lowercase substring, so naming a concrete catalog id here would only pin
    # the test to a catalog that churns. ``test_tool_call_parsers.py`` covers
    # the ``kit.*``-spelling resolution separately.
    return ChatKIT(
        api_key="sk-test", base_url="https://example.invalid/v1",
        model="gemma",
    )


# ---------------------------------------------------------------------------
# Non-streaming path: _salvage_into_message (used by _create_chat_result)
# ---------------------------------------------------------------------------

class TestNonStreamingSalvage:
    def test_fills_empty_tool_calls_from_inline_markup(self):
        msg = AIMessage(content='Step 1.\n<call:f arg="v" />', tool_calls=[])
        _salvage_into_message("gemma", msg)
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["name"] == "f"
        assert msg.tool_calls[0]["args"] == {"arg": "v"}
        assert "<call" not in msg.content

    def test_noop_when_tool_calls_already_present(self):
        existing = {"name": "real", "args": {"x": 1},
                    "id": "call_existing", "type": "tool_call"}
        msg = AIMessage(content="<call:would_salvage />", tool_calls=[existing])
        _salvage_into_message("gemma", msg)
        assert msg.tool_calls == [existing]
        assert msg.content == "<call:would_salvage />"

    def test_noop_on_plain_text(self):
        msg = AIMessage(content="just a normal answer", tool_calls=[])
        _salvage_into_message("qwen", msg)
        assert msg.tool_calls == []
        assert msg.content == "just a normal answer"

    def test_create_chat_result_is_overridden(self, ChatKIT):
        assert "_create_chat_result" in ChatKIT.__dict__


# ---------------------------------------------------------------------------
# Streaming path: _salvage_tail_chunk (used by _stream / _astream)
# ---------------------------------------------------------------------------

class TestStreamingSalvage:
    def _acc(self, content, tool_call_chunks=None):
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content=content, tool_call_chunks=tool_call_chunks or []
            )
        )

    def test_tail_chunk_carries_salvaged_calls(self, gemma_model):
        acc = self._acc('Reasoning.\n<call:handoff_to_data reason="x" />')
        tail = gemma_model._salvage_tail_chunk(acc)
        assert tail is not None
        # Merging the accumulated stream with the tail yields the tool call.
        merged = acc + tail
        assert len(merged.message.tool_calls) == 1
        assert merged.message.tool_calls[0]["name"] == "handoff_to_data"
        assert merged.message.tool_calls[0]["args"] == {"reason": "x"}

    def test_no_tail_when_structured_calls_already_streamed(self, gemma_model):
        acc = self._acc(
            "",
            tool_call_chunks=[{
                "name": "real", "args": "{}", "id": "call_1",
                "index": 0, "type": "tool_call_chunk",
            }],
        )
        assert gemma_model._salvage_tail_chunk(acc) is None

    def test_no_tail_on_plain_text(self, gemma_model):
        acc = self._acc("A perfectly normal streamed answer.")
        assert gemma_model._salvage_tail_chunk(acc) is None

    def test_no_tail_on_empty_stream(self, gemma_model):
        assert gemma_model._salvage_tail_chunk(None) is None

    def test_stream_and_astream_are_overridden(self, ChatKIT):
        assert "_stream" in ChatKIT.__dict__
        assert "_astream" in ChatKIT.__dict__


# ---------------------------------------------------------------------------
# get_kit_model factory
# ---------------------------------------------------------------------------

class TestGetKitModel:
    def test_builds_model_without_preflight(self):
        model = get_kit_model(
            "kit.deepseek-v4-flash", api_key="sk-test", preflight=False,
        )
        assert model.model_name == "kit.deepseek-v4-flash"
        assert model.streaming is True

    def test_streaming_can_be_disabled(self):
        model = get_kit_model(
            "kit.deepseek-v4-flash", api_key="sk-test",
            preflight=False, streaming=False,
        )
        assert model.streaming is False
