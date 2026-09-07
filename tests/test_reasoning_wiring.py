"""Tests that ChatKIT actually applies the reasoning-model handling.

Three wirings, each a separate failure the ORCA judge hit on ``kit.glm-5.3``:

  * **outbound** — ``get_kit_model`` puts a ``reasoning_effort`` on reasoning
    models (and nothing on the others), so the chain of thought cannot consume
    the entire ``max_tokens`` budget;
  * **non-streaming inbound** — ``_create_chat_result`` reads the
    ``reasoning_content`` that ``langchain-openai`` drops;
  * **streaming inbound** — ``_convert_chunk_to_generation_chunk`` keeps the
    reasoning deltas alive and ``_reasoning_tail_chunk`` promotes them when the
    model answered inside the reasoning channel.

All responses are mocked; no network and no KIT key are involved.
"""
import logging

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from chatkit.client import get_kit_model, make_chat_kit_class
from chatkit.reasoning import DEFAULT_REASONING_EFFORT


@pytest.fixture(scope="module")
def ChatKIT():
    return make_chat_kit_class()


@pytest.fixture
def glm_model(ChatKIT):
    return ChatKIT(
        api_key="sk-test", base_url="https://example.invalid/v1",
        model="kit.glm-5.3", max_tokens=3000,
    )


def _completion(content, reasoning=None, finish_reason="stop"):
    """A raw chat-completion dict shaped like the KIT endpoint's response."""
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-test",
        "model": "kit.glm-5.3",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 3033, "completion_tokens": 3000, "total_tokens": 6033},
    }


# ---------------------------------------------------------------------------
# Outbound: the reasoning_effort default
# ---------------------------------------------------------------------------

class TestReasoningEffortDefault:
    def test_reasoning_model_gets_the_default(self):
        model = get_kit_model("kit.glm-5.3", api_key="sk-test", preflight=False)
        assert model.reasoning_effort == DEFAULT_REASONING_EFFORT

    @pytest.mark.parametrize("name", [
        "kit.deepseek-v4-flash", "kit.mistral-small-4-119b-a8b",
        "kit.qwen3.5-397b-A17b",
    ])
    def test_other_models_are_untouched(self, name):
        """The regression guard: existing KIT paths must send no new parameter."""
        model = get_kit_model(name, api_key="sk-test", preflight=False)
        assert model.reasoning_effort is None

    def test_explicit_value_wins(self):
        model = get_kit_model(
            "kit.glm-5.3", api_key="sk-test", preflight=False,
            reasoning_effort="high",
        )
        assert model.reasoning_effort == "high"

    def test_explicit_none_opts_out(self):
        model = get_kit_model(
            "kit.glm-5.3", api_key="sk-test", preflight=False, reasoning_effort=None,
        )
        assert model.reasoning_effort is None

    def test_effort_reaches_the_request_payload(self):
        model = get_kit_model("kit.glm-5.3", api_key="sk-test", preflight=False)
        payload = model._get_request_payload([{"role": "user", "content": "hi"}])
        assert payload["reasoning_effort"] == DEFAULT_REASONING_EFFORT
        # It must ride the Chat Completions API, not be rewritten into the
        # Responses API's reasoning={"effort": ...} shape.
        assert "reasoning" not in payload
        assert model._use_responses_api(payload) is False


# ---------------------------------------------------------------------------
# Inbound, non-streaming: _create_chat_result
# ---------------------------------------------------------------------------

class TestNonStreamingReasoning:
    def test_reasoning_content_is_surfaced(self, glm_model):
        result = glm_model._create_chat_result(_completion('{"score": 1.0}', "why I scored"))
        msg = result.generations[0].message
        assert msg.content == '{"score": 1.0}'
        assert msg.additional_kwargs["reasoning_content"] == "why I scored"

    def test_answer_inside_the_reasoning_channel_is_promoted(self, glm_model):
        result = glm_model._create_chat_result(_completion("", '{"score": 1.0}'))
        msg = result.generations[0].message
        assert msg.content == '{"score": 1.0}'
        assert msg.additional_kwargs["reasoning_promoted"] is True

    def test_truncated_reasoning_is_not_promoted_but_is_logged(self, glm_model, caplog):
        """The exact ORCA failure: 3000 reasoning tokens, no answer, finish=length."""
        with caplog.at_level(logging.WARNING, logger="chatkit"):
            result = glm_model._create_chat_result(
                _completion("", "I should first consider", finish_reason="length"))
        msg = result.generations[0].message
        assert msg.content == ""
        assert msg.additional_kwargs["reasoning_content"] == "I should first consider"
        assert "reasoning_promoted" not in msg.additional_kwargs
        assert any("finish_reason='length'" in r.getMessage() for r in caplog.records)

    def test_response_without_a_reasoning_channel_is_unchanged(self, glm_model):
        result = glm_model._create_chat_result(_completion("plain answer"))
        msg = result.generations[0].message
        assert msg.content == "plain answer"
        assert msg.additional_kwargs == {}

    def test_convert_chunk_hook_is_overridden(self, ChatKIT):
        assert "_convert_chunk_to_generation_chunk" in ChatKIT.__dict__


# ---------------------------------------------------------------------------
# Inbound, streaming
# ---------------------------------------------------------------------------

def _stream_chunk(delta, finish_reason=None):
    return {
        "id": "chatcmpl-test",
        "model": "kit.glm-5.3",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


class TestStreamingReasoning:
    def test_reasoning_delta_survives_chunk_conversion(self, glm_model):
        gen = glm_model._convert_chunk_to_generation_chunk(
            _stream_chunk({"role": "assistant", "content": "", "reasoning_content": "step 1"}),
            AIMessageChunk, None,
        )
        assert gen.message.additional_kwargs["reasoning_content"] == "step 1"

    def test_reasoning_deltas_concatenate_across_chunks(self, glm_model):
        chunks = [
            glm_model._convert_chunk_to_generation_chunk(
                _stream_chunk({"role": "assistant", "content": "", "reasoning_content": part}),
                AIMessageChunk, None,
            )
            for part in ("step 1. ", "step 2.")
        ]
        acc = chunks[0] + chunks[1]
        assert acc.message.additional_kwargs["reasoning_content"] == "step 1. step 2."

    def test_content_deltas_are_left_alone(self, glm_model):
        gen = glm_model._convert_chunk_to_generation_chunk(
            _stream_chunk({"role": "assistant", "content": "hello"}), AIMessageChunk, None,
        )
        assert gen.message.content == "hello"
        assert "reasoning_content" not in gen.message.additional_kwargs

    def _acc(self, content, reasoning=None, finish_reason=None):
        kwargs = {"reasoning_content": reasoning} if reasoning is not None else {}
        return ChatGenerationChunk(
            message=AIMessageChunk(content=content, additional_kwargs=kwargs),
            generation_info={"finish_reason": finish_reason} if finish_reason else None,
        )

    def test_tail_chunk_promotes_an_answer_left_in_the_reasoning_channel(self, glm_model):
        acc = self._acc("", '{"score": 1.0}', "stop")
        tail = glm_model._reasoning_tail_chunk(acc)
        assert tail is not None
        # The tail is what LangChain appends to the (empty) streamed content, so
        # generate_from_stream's message ends up carrying the answer.
        assert tail.message.content == '{"score": 1.0}'

    def test_promotion_updates_the_accumulator_for_the_salvage_pass(self, glm_model):
        """ChatKIT's private accumulator is not the stream LangChain assembles.

        Mutating it is deliberate: ``_salvage_tail_chunk`` runs next and must see
        the promoted content, otherwise inline tool-call markup that arrived via
        the reasoning channel would be invisible to it.
        """
        acc = self._acc("", "<call:f />", "stop")
        glm_model._reasoning_tail_chunk(acc)
        assert acc.message.content == "<call:f />"

    def test_no_tail_when_content_already_streamed(self, glm_model):
        acc = self._acc('{"score": 1.0}', "why I scored", "stop")
        assert glm_model._reasoning_tail_chunk(acc) is None

    def test_no_tail_for_a_truncated_stream(self, glm_model):
        acc = self._acc("", "I should first consider", "length")
        assert glm_model._reasoning_tail_chunk(acc) is None

    def test_no_tail_without_reasoning(self, glm_model):
        assert glm_model._reasoning_tail_chunk(self._acc("", None, "stop")) is None
        assert glm_model._reasoning_tail_chunk(None) is None
