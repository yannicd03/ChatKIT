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
from langchain_openai import ChatOpenAI

from chatkit.client import _reasoning_by_choice, get_kit_model, make_chat_kit_class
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


#: One structured tool call in the OpenAI wire shape KIT's vLLM emits.
_TOOL_CALL = {
    "id": "call_1", "type": "function",
    "function": {"name": "lookup_machine_state", "arguments": '{"id": 7}'},
}


def _completion(content, reasoning=None, finish_reason="stop", tool_calls=None):
    """A raw chat-completion dict shaped like the KIT endpoint's response."""
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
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
        # Retired from the catalog since, and kept on purpose: it was PROBED
        # non-reasoning on 2026-09-07, so it stays a valid negative fixture.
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

    def test_a_tool_calling_turn_keeps_its_reasoning_out_of_content(self, glm_model, caplog):
        """The normal ReAct hop: empty content, one tool call, finish='tool_calls'.

        Promoting here dumped the chain of thought into ``content`` on every hop
        of a multi-agent loop, from where it re-entered the message history.
        """
        with caplog.at_level(logging.INFO, logger="chatkit"):
            result = glm_model._create_chat_result(_completion(
                "", "I should look up the machine state first...",
                finish_reason="tool_calls", tool_calls=[_TOOL_CALL]))
        msg = result.generations[0].message
        assert msg.content == ""
        assert [c["name"] for c in msg.tool_calls] == ["lookup_machine_state"]
        assert msg.tool_calls[0]["args"] == {"id": 7}
        assert msg.additional_kwargs["reasoning_content"].startswith("I should look up")
        assert "reasoning_promoted" not in msg.additional_kwargs
        assert not any("promoting" in r.getMessage() for r in caplog.records)

    def test_convert_chunk_hook_is_overridden(self, ChatKIT):
        assert "_convert_chunk_to_generation_chunk" in ChatKIT.__dict__


# ---------------------------------------------------------------------------
# Inbound, non-streaming, n > 1: one reasoning channel per choice
# ---------------------------------------------------------------------------

def _multi_completion(*choices):
    """A completion with one entry per ``(content, reasoning, finish_reason)``."""
    return {
        "id": "chatcmpl-test",
        "model": "kit.glm-5.3",
        "choices": [
            {
                "index": index,
                "message": {"role": "assistant", "content": content,
                            "reasoning_content": reasoning},
                "finish_reason": finish_reason,
            }
            for index, (content, reasoning, finish_reason) in enumerate(choices)
        ],
    }


class TestPerChoiceReasoning:
    """``n > 1`` returns independent generations; choice 0 does not speak for them.

    Reading reasoning + finish_reason from ``choices[0]`` and applying that pair
    to every generation mixed up whole answers: choice 0's chain of thought was
    promoted into a sibling's empty ``content``, and choice 0's
    ``finish_reason="length"`` suppressed a promotion that a cleanly finished
    sibling had earned.
    """

    def test_each_generation_gets_its_own_reasoning(self, glm_model):
        result = glm_model._create_chat_result(_multi_completion(
            ("", "answer from choice 0", "stop"),
            ("answer from choice 1", "how choice 1 thought", "stop"),
        ))
        first, second = (gen.message for gen in result.generations)
        assert first.content == "answer from choice 0"
        assert first.additional_kwargs["reasoning_promoted"] is True
        assert second.content == "answer from choice 1"
        assert second.additional_kwargs["reasoning_content"] == "how choice 1 thought"
        assert "reasoning_promoted" not in second.additional_kwargs

    def test_a_truncated_choice_does_not_suppress_its_siblings_promotion(self, glm_model):
        result = glm_model._create_chat_result(_multi_completion(
            ("", "cut off mid-thought", "length"),
            ("", "the sibling's actual answer", "stop"),
        ))
        first, second = (gen.message for gen in result.generations)
        assert first.content == ""                      # truncated: nothing to promote
        assert second.content == "the sibling's actual answer"

    def test_pairs_are_positional_and_a_missing_choices_list_is_empty(self):
        """The pairing ``_create_chat_result`` indexes into, asserted directly.

        An empty list is what makes the length-mismatch guard there a no-op
        instead of an ``IndexError``.
        """
        assert _reasoning_by_choice({}) == []
        assert _reasoning_by_choice(_multi_completion(
            ("a", "r0", "stop"), ("b", "r1", "length"),
        )) == [("r0", "stop"), ("r1", "length")]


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

    def test_promotion_reaches_the_salvage_pass_without_mutating_the_chunk(self, glm_model):
        """``_salvage_tail_chunk`` runs next and must see the promoted content.

        Otherwise inline tool-call markup that arrived via the reasoning channel
        would be invisible to it. It used to get there by mutating ``acc.message``
        in place, which is not safe: on a one-chunk stream that object is the
        chunk already handed to the caller. ``_stream`` merges the tail into the
        accumulator instead, which is asserted here as the requirement it is.
        """
        acc = self._acc("", "<call:f />", "stop")
        tail = glm_model._reasoning_tail_chunk(acc)
        assert acc.message.content == ""                    # untouched
        assert (acc + tail).message.content == "<call:f />"  # what _stream passes on

    def test_no_tail_when_content_already_streamed(self, glm_model):
        acc = self._acc('{"score": 1.0}', "why I scored", "stop")
        assert glm_model._reasoning_tail_chunk(acc) is None

    def test_no_tail_for_a_truncated_stream(self, glm_model):
        acc = self._acc("", "I should first consider", "length")
        assert glm_model._reasoning_tail_chunk(acc) is None

    def _tool_call_acc(self, reasoning, finish_reason="tool_calls"):
        """What the stream accumulates for a tool-calling hop: no content, chunks."""
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                additional_kwargs={"reasoning_content": reasoning},
                tool_call_chunks=[{
                    "name": "lookup_machine_state", "args": '{"id": 7}',
                    "id": "call_1", "index": 0, "type": "tool_call_chunk",
                }],
            ),
            generation_info={"finish_reason": finish_reason},
        )

    def test_no_tail_for_a_streamed_tool_call(self, glm_model, caplog):
        acc = self._tool_call_acc("I should look up the machine state first...")
        with caplog.at_level(logging.INFO, logger="chatkit"):
            assert glm_model._reasoning_tail_chunk(acc) is None
        assert acc.message.content == ""
        assert [c["name"] for c in acc.message.tool_call_chunks] == ["lookup_machine_state"]
        assert acc.message.additional_kwargs["reasoning_content"].startswith("I should look up")
        assert "reasoning_promoted" not in acc.message.additional_kwargs
        assert not any("promoting" in r.getMessage() for r in caplog.records)

    def test_no_tail_for_a_streamed_tool_call_without_a_finish_reason(self, glm_model):
        """The chunks alone are enough — the finish_reason need not have arrived."""
        acc = self._tool_call_acc("still thinking", finish_reason=None)
        assert glm_model._reasoning_tail_chunk(acc) is None
        assert acc.message.content == ""

    def test_no_tail_without_reasoning(self, glm_model):
        assert glm_model._reasoning_tail_chunk(self._acc("", None, "stop")) is None
        assert glm_model._reasoning_tail_chunk(None) is None


def _text(message):
    """``.content`` as a plain string, whatever ``output_version`` is in play."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


class TestPromotionThroughThePublicStream:
    """A one-chunk stream is the case where the accumulator is a delivered chunk.

    ``_stream`` accumulates with ``acc = first`` and only then merges further
    chunks, so with exactly one chunk ``acc.message`` *is* the object already
    yielded. Promoting in place rewrote that chunk after the caller had it and
    emitted the same text again as the tail — a consumer that accumulates chunks
    (``generate_from_stream``, a UI appending deltas) saw the answer twice.
    """

    def _model(self):
        return get_kit_model(
            "kit.glm-5.3", api_key="sk-test",
            base_url="https://example.invalid/v1", preflight=False,
        )

    def _one_chunk_stream(self, content, reasoning):
        def fake_stream(_self, *args, **kwargs):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=content,
                    additional_kwargs={"reasoning_content": reasoning},
                ),
                generation_info={"finish_reason": "stop"},
            )
        return fake_stream

    def test_single_chunk_stream_yields_the_promoted_answer_once(self, monkeypatch):
        monkeypatch.setattr(
            ChatOpenAI, "_stream", self._one_chunk_stream("", '{"score": 1.0}'))
        chunks = list(self._model().stream("hi"))
        texts = [_text(c) for c in chunks]
        assert texts[0] == ""                          # delivered chunk untouched
        assert "".join(texts) == '{"score": 1.0}'      # and promoted exactly once

    def test_single_chunk_stream_salvages_from_the_promoted_content(self, monkeypatch):
        """The reason the salvage pass needs the promotion: markup can arrive there."""
        monkeypatch.setattr(
            ChatOpenAI, "_stream",
            self._one_chunk_stream("", '<call:handoff_to_data reason="x" />'))
        model = self._model()
        model.model_name = "gemma"  # a family token with an inline grammar
        merged = None
        for chunk in model.stream("hi"):
            merged = chunk if merged is None else merged + chunk
        assert [c["name"] for c in merged.tool_calls] == ["handoff_to_data"]
