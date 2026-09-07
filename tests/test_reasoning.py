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
