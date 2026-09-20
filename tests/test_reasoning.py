"""Tests for the pure reasoning-model helpers in :mod:`chatkit.reasoning`.

The wiring into ``ChatKIT`` (request defaults, streaming/non-streaming response
repair) is covered separately in ``test_reasoning_wiring.py``; this file is
stdlib-only and needs neither langchain nor a network.
"""
import logging

import pytest

from chatkit.reasoning import (
    DEFAULT_REASONING_EFFORT,
    REASONING_MODEL_MARKERS,
    apply_reasoning_content,
    default_reasoning_effort,
    extract_reasoning_content,
    is_reasoning_model,
)


class _Msg:
    """Minimal stand-in for an AIMessage: content + additional_kwargs."""

    def __init__(self, content="", additional_kwargs=None):
        self.content = content
        self.additional_kwargs = additional_kwargs if additional_kwargs is not None else {}


class _ToolMsg(_Msg):
    """``_Msg`` plus whichever tool-call attribute a LangChain message exposes.

    ``AIMessage`` carries ``tool_calls`` / ``invalid_tool_calls``, a streamed
    ``AIMessageChunk`` accumulator carries ``tool_call_chunks``; both are set here
    by name so one stand-in covers every shape.
    """

    def __init__(self, content="", additional_kwargs=None, **tool_attrs):
        super().__init__(content, additional_kwargs)
        for name, value in tool_attrs.items():
            setattr(self, name, value)


_A_TOOL_CALL = {"name": "lookup_machine_state", "args": {"id": 7}, "id": "call_1"}
_A_TOOL_CALL_CHUNK = {
    "name": "lookup_machine_state", "args": '{"id": 7}', "id": "call_1",
    "index": 0, "type": "tool_call_chunk",
}
_A_RAW_TOOL_CALL = {
    "id": "call_1", "type": "function",
    "function": {"name": "lookup_machine_state", "arguments": '{"id": 7}'},
}


# ---------------------------------------------------------------------------
# Model classification
# ---------------------------------------------------------------------------

class TestIsReasoningModel:
    @pytest.mark.parametrize("model", [
        "kit.glm-5.3", "KIT.GLM-5.3", "glm-4.6", "alias.complex-local",
    ])
    def test_reasoning_families(self, model):
        assert is_reasoning_model(model) is True

    # The KIT catalog probed on 2026-09-07: every one of these returned an empty
    # reasoning channel, so none of chatkit's reasoning handling may touch them.
    @pytest.mark.parametrize("model", [
        "kit.deepseek-v4-flash", "kit.mistral-small-4-119b-a8b",
        "kit.qwen3.5-397b-A17b", "kit.gpt-oss-120b", "kit.gemma4-31b-it",
        "azure.gpt-5", "google.claude-opus-5", "alias.medium-local",
    ])
    def test_non_reasoning_models(self, model):
        assert is_reasoning_model(model) is False

    def test_handles_none_and_empty(self):
        assert is_reasoning_model(None) is False
        assert is_reasoning_model("") is False

    def test_markers_are_lowercase(self):
        assert all(m == m.lower() for m in REASONING_MODEL_MARKERS)


class TestDefaultReasoningEffort:
    def test_reasoning_model_gets_the_default(self):
        assert default_reasoning_effort("kit.glm-5.3") == DEFAULT_REASONING_EFFORT

    def test_other_models_get_nothing(self):
        assert default_reasoning_effort("kit.deepseek-v4-flash") is None
        assert default_reasoning_effort(None) is None


# ---------------------------------------------------------------------------
# Reading the out-of-schema reasoning_content field
# ---------------------------------------------------------------------------

class TestExtractReasoningContent:
    def test_from_dict(self):
        assert extract_reasoning_content({"reasoning_content": "why"}) == "why"

    def test_from_attribute(self):
        class M:
            reasoning_content = "why"
        assert extract_reasoning_content(M()) == "why"

    def test_from_model_extra(self):
        class M:
            model_extra = {"reasoning_content": "why"}
        assert extract_reasoning_content(M()) == "why"

    def test_absent_yields_empty_string(self):
        assert extract_reasoning_content({}) == ""
        assert extract_reasoning_content(None) == ""
        assert extract_reasoning_content(object()) == ""

    def test_non_string_is_ignored(self):
        assert extract_reasoning_content({"reasoning_content": {"a": 1}}) == ""


# ---------------------------------------------------------------------------
# The response repair
# ---------------------------------------------------------------------------

class TestApplyReasoningContent:
    def test_surfaces_reasoning_alongside_a_normal_answer(self):
        msg = _Msg(content='{"score": 1.0}')
        promoted = apply_reasoning_content(msg, "thinking out loud", "stop")
        assert promoted is None                       # nothing to repair
        assert msg.content == '{"score": 1.0}'        # answer untouched
        assert msg.additional_kwargs["reasoning_content"] == "thinking out loud"
        assert "reasoning_promoted" not in msg.additional_kwargs

    def test_promotes_reasoning_when_content_is_empty_and_generation_finished(self):
        msg = _Msg(content="")
        promoted = apply_reasoning_content(msg, '{"score": 1.0}', "stop")
        assert promoted == '{"score": 1.0}'
        assert msg.content == '{"score": 1.0}'
        assert msg.additional_kwargs["reasoning_promoted"] is True
        assert msg.additional_kwargs["reasoning_content"] == '{"score": 1.0}'

    def test_whitespace_only_content_counts_as_empty(self):
        msg = _Msg(content="   \n ")
        assert apply_reasoning_content(msg, "the answer", "stop") == "the answer"
        assert msg.content == "the answer"

    def test_does_not_promote_a_truncated_chain_of_thought(self):
        """finish_reason='length' means the answer never started.

        Promoting half a monologue would turn a loud failure into a
        plausible-looking wrong result, so the content stays empty.
        """
        msg = _Msg(content="")
        promoted = apply_reasoning_content(msg, "I should first consider whether", "length")
        assert promoted is None
        assert msg.content == ""
        assert msg.additional_kwargs["reasoning_content"].startswith("I should first")
        assert "reasoning_promoted" not in msg.additional_kwargs

    def test_budget_starvation_is_logged_with_the_real_cause(self, caplog):
        msg = _Msg(content="")
        with caplog.at_level(logging.WARNING, logger="chatkit"):
            apply_reasoning_content(
                msg, "x" * 13000, "length",
                model_name="kit.glm-5.3", max_tokens=3000)
        assert len(caplog.records) == 1
        text = caplog.records[0].getMessage()
        assert "kit.glm-5.3" in text
        assert "3000" in text
        assert "reasoning_effort" in text

    def test_noop_without_reasoning(self):
        msg = _Msg(content="")
        assert apply_reasoning_content(msg, "", "stop") is None
        assert msg.content == ""
        assert msg.additional_kwargs == {}

    def test_non_reasoning_response_is_byte_identical(self):
        """The whole module must be inert for models without the channel."""
        msg = _Msg(content="plain answer")
        assert apply_reasoning_content(msg, "", "stop") is None
        assert msg.content == "plain answer"
        assert msg.additional_kwargs == {}


# ---------------------------------------------------------------------------
# Tool-calling turns: the reasoning is surfaced but never becomes the answer
# ---------------------------------------------------------------------------

class TestApplyReasoningContentWithToolCalls:
    """``content=""`` + a tool call is a normal ReAct hop, not a hidden answer.

    Before the guard, a reasoning model's every tool-calling turn had its chain
    of thought promoted into ``content`` and flagged ``reasoning_promoted``, and
    the monologue then re-entered the message history on each hop of a
    multi-agent loop.
    """

    #: The shapes a tool call reaches ``apply_reasoning_content`` in.
    SHAPES = {
        "typed_tool_calls": (dict(tool_calls=[_A_TOOL_CALL]), "tool_calls"),
        "streaming_chunks": (dict(tool_call_chunks=[_A_TOOL_CALL_CHUNK]), "tool_calls"),
        "invalid_tool_calls": (dict(invalid_tool_calls=[_A_TOOL_CALL]), "tool_calls"),
        "legacy_additional_kwargs": (
            dict(additional_kwargs={"tool_calls": [_A_RAW_TOOL_CALL]}), None),
        "legacy_function_call": (
            dict(additional_kwargs={
                "function_call": {"name": "lookup_machine_state", "arguments": "{}"}}),
            None),
        # No tool-call attribute at all — only the endpoint's own verdict.
        "finish_reason_only": ({}, "tool_calls"),
        "function_call_finish_reason": ({}, "function_call"),
    }

    @pytest.fixture(params=sorted(SHAPES))
    def tool_turn(self, request):
        attrs, finish_reason = self.SHAPES[request.param]
        return _ToolMsg(content="", **attrs), finish_reason

    def test_reasoning_is_surfaced_but_not_promoted(self, tool_turn, caplog):
        msg, finish_reason = tool_turn
        with caplog.at_level(logging.INFO, logger="chatkit"):
            promoted = apply_reasoning_content(
                msg, "I should look up the machine state first...", finish_reason,
                model_name="kit.glm-5.3", max_tokens=3000)
        assert promoted is None
        assert msg.content == ""
        assert msg.additional_kwargs["reasoning_content"].startswith("I should look up")
        assert "reasoning_promoted" not in msg.additional_kwargs
        assert not any("promoting" in r.getMessage() for r in caplog.records)

    def test_an_empty_tool_call_list_does_not_suppress_promotion(self):
        """The regression guard: ``tool_calls=[]`` is what every plain answer has."""
        msg = _ToolMsg(content="", tool_calls=[], tool_call_chunks=[],
                       invalid_tool_calls=[])
        assert apply_reasoning_content(msg, '{"score": 1.0}', "stop") == '{"score": 1.0}'
        assert msg.content == '{"score": 1.0}'
        assert msg.additional_kwargs["reasoning_promoted"] is True

    def test_a_tool_call_next_to_real_content_is_still_left_alone(self):
        msg = _ToolMsg(content="calling the tool now", tool_calls=[_A_TOOL_CALL])
        assert apply_reasoning_content(msg, "because I need the state", "tool_calls") is None
        assert msg.content == "calling the tool now"
        assert msg.additional_kwargs["reasoning_content"] == "because I need the state"
        assert "reasoning_promoted" not in msg.additional_kwargs

    def test_a_truncated_tool_call_is_diagnosed_as_truncation_not_starvation(self, caplog):
        """``length`` + a tool call is a cut-off call, not an answer that never began.

        Nothing is promoted either way — a monologue cannot stand in for the
        call — but the log has to name the failure the caller actually hit.
        """
        msg = _ToolMsg(content="", tool_calls=[_A_TOOL_CALL])
        with caplog.at_level(logging.INFO, logger="chatkit"):
            promoted = apply_reasoning_content(
                msg, "x" * 2500, "length", model_name="kit.glm-5.3", max_tokens=3000)
        assert promoted is None
        assert msg.content == ""
        assert "reasoning_promoted" not in msg.additional_kwargs
        assert len(caplog.records) == 1
        text = caplog.records[0].getMessage()
        assert "tool call" in text
        assert "3000" in text
        assert "consumed the whole max_tokens budget" not in text  # the other failure
