"""Unit tests for the inline tool-call salvage parsers.

Coverage:
  * Gemma — verified against real OpenRouter failures
  * JSON-tag — Qwen 3 / Minimax / generic native format
  * DeepSeek special-token block
  * KIT id resolution — the family registry matches `kit.*` ids (not just
    OpenRouter slugs)
  * Safety: unknown model, empty content, multimodal content, no patterns
"""
import pytest

from chatkit.tool_call_parsers import salvage_tool_calls


# ---------------------------------------------------------------------------
# Gemma — VERIFIED patterns
# ---------------------------------------------------------------------------

class TestGemmaInlineParser:
    def test_extracts_tool_call_colon_name_with_attribute(self):
        raw = (
            "Plan complete.\n\n"
            "<tool_call:handoff_to_system_analyst_agent "
            'task_description="Retrieve layout for Custom Mug Printing Line." />'
        )
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 1
        c = calls[0]
        assert c["name"] == "handoff_to_system_analyst_agent"
        assert c["args"] == {
            "task_description": "Retrieve layout for Custom Mug Printing Line."
        }
        assert c["id"].startswith("call_")
        assert c["type"] == "tool_call"
        assert "<tool_call" not in cleaned
        assert cleaned.startswith("Plan complete.")

    def test_extracts_call_colon_variant(self):
        raw = 'X\n<call:handoff_to_data_agent task_description="get state" />'
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "handoff_to_data_agent"
        assert calls[0]["args"]["task_description"] == "get state"
        assert "<call" not in cleaned

    def test_extracts_handoff_colon_variant(self):
        raw = 'done <handoff:simulation_agent reason="next" />'
        calls, _ = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "simulation_agent"
        assert calls[0]["args"] == {"reason": "next"}

    def test_extracts_multiple_inline_calls(self):
        raw = (
            "Step 1: <call:get_layout_overview />\n"
            'Step 2: <call:handoff_to_data_agent task_description="x" />'
        )
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 2
        assert calls[0]["name"] == "get_layout_overview"
        assert calls[0]["args"] == {}
        assert calls[1]["name"] == "handoff_to_data_agent"
        assert "<call" not in cleaned

    def test_handles_single_quoted_attribute(self):
        raw = "<call:run task_description='single quotes work' />"
        calls, _ = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert calls[0]["args"]["task_description"] == "single quotes work"

    def test_decodes_json_object_attribute(self):
        raw = "<call:run config={\"a\": 1} />"
        calls, _ = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "run"

    def test_extracts_tool_code_block_python_call(self):
        raw = (
            "Plan complete.\n\n"
            "<tool_code>\n"
            'handoff_to_system_analyst_agent(task_description="verify flow shop")\n'
            "</tool_code>"
        )
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "handoff_to_system_analyst_agent"
        assert calls[0]["args"]["task_description"] == "verify flow shop"
        assert "<tool_code>" not in cleaned
        assert "handoff_to" not in cleaned

    def test_tool_code_block_with_multiple_kwargs(self):
        raw = (
            '<tool_code>\nrun(layout="X", state="Y", iterations="100")\n</tool_code>'
        )
        calls, _ = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert calls[0]["name"] == "run"
        assert calls[0]["args"] == {"layout": "X", "state": "Y", "iterations": "100"}

    def test_tool_code_block_with_single_quotes(self):
        raw = "<tool_code>f(arg='single quote value')</tool_code>"
        calls, _ = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert calls[0]["args"]["arg"] == "single quote value"

    def test_tool_code_block_unparseable_body_is_skipped(self):
        raw = "<tool_code>\nx = 1\ny = 2\n</tool_code>"
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert calls == []
        assert "<tool_code>" not in cleaned


# ---------------------------------------------------------------------------
# JSON-in-tag — Minimax / Qwen 3 (DEFENSIVE)
# ---------------------------------------------------------------------------

class TestJsonTagParser:
    def test_minimax_native_format(self):
        raw = (
            'Reasoning preamble.\n<tool_call>{"name": "retrieve_context", '
            '"arguments": {"query": "layout"}}</tool_call>'
        )
        calls, cleaned = salvage_tool_calls("minimax/minimax-m2.7", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "retrieve_context"
        assert calls[0]["args"] == {"query": "layout"}
        assert "tool_call" not in cleaned

    def test_qwen3_native_format(self):
        raw = (
            '<tool_call>{"name": "schedule_neh", '
            '"arguments": {"jobs": [1, 2, 3]}}</tool_call>'
        )
        calls, _ = salvage_tool_calls("qwen/qwen3.6-72b", raw)
        assert calls[0]["name"] == "schedule_neh"
        assert calls[0]["args"] == {"jobs": [1, 2, 3]}

    def test_arguments_as_json_string(self):
        raw = (
            '<tool_call>{"name": "f", "arguments": "{\\"x\\": 1}"}</tool_call>'
        )
        calls, _ = salvage_tool_calls("qwen/qwen3.6-72b", raw)
        assert calls[0]["args"] == {"x": 1}

    def test_falls_back_to_parameters_key(self):
        raw = (
            '<tool_call>{"name": "f", "parameters": {"k": "v"}}</tool_call>'
        )
        calls, _ = salvage_tool_calls("minimax/minimax-m3", raw)
        assert calls[0]["args"] == {"k": "v"}

    def test_skips_when_no_name(self):
        raw = '<tool_call>{"arguments": {"x": 1}}</tool_call>'
        calls, _ = salvage_tool_calls("minimax/minimax-m2.7", raw)
        assert calls == []

    def test_skips_malformed_json(self):
        raw = '<tool_call>not json</tool_call>'
        calls, cleaned = salvage_tool_calls("minimax/minimax-m2.7", raw)
        assert calls == []
        assert cleaned == raw


# ---------------------------------------------------------------------------
# DeepSeek special-token block (DEFENSIVE)
# ---------------------------------------------------------------------------

class TestDeepseekBlockParser:
    def test_full_block_with_special_tokens(self):
        raw = (
            "I will use a tool.\n"
            "<|tool▁calls▁begin|>"
            "<|tool▁call▁begin|>function\nschedule_edd<|tool▁sep|>"
            '{"jobs": ["A", "B"]}<|tool▁call▁end|>'
            "<|tool▁calls▁end|>"
        )
        calls, cleaned = salvage_tool_calls("deepseek/deepseek-v4", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "schedule_edd"
        assert calls[0]["args"] == {"jobs": ["A", "B"]}
        assert "<|tool" not in cleaned
        assert cleaned.startswith("I will use a tool.")

    def test_underscore_variant_token_names(self):
        raw = (
            "<|tool_calls_begin|>"
            "<|tool_call_begin|>function\nf<|tool_sep|>"
            '{"a": 1}<|tool_call_end|>'
            "<|tool_calls_end|>"
        )
        calls, _ = salvage_tool_calls("deepseek/deepseek-v4", raw)
        assert calls[0]["name"] == "f"
        assert calls[0]["args"] == {"a": 1}


# ---------------------------------------------------------------------------
# KIT id resolution — the family registry matches `kit.*` ids, closing the
# second barrier from the reachability analysis (OpenRouter-slug keys never
# matched a `kit.*` id under the old `startswith` logic).
# ---------------------------------------------------------------------------

class TestKitIdResolution:
    """The ids below are SPELLINGS under test, not a claim about the catalog.

    What this class pins is that a ``kit.``-prefixed id reaches its family
    parser at all. The gemma/qwen/minimax/gpt-oss ids are the ones KIT actually
    served in 2026-07, when the ``startswith`` matcher was replaced — they were
    retired from the catalog by 2026-09-20 and are kept deliberately, because a
    retired id is exactly the case family matching has to keep surviving.
    """

    def test_kit_gemma_resolves_to_gemma_parser(self):
        raw = '<call:handoff_to_data_agent task_description="x" />'
        calls, _ = salvage_tool_calls("kit.gemma4-31b-it", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "handoff_to_data_agent"

    def test_kit_qwen_resolves_to_json_tag_parser(self):
        raw = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
        calls, _ = salvage_tool_calls("kit.qwen3.5-397b-A17b", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "f"
        assert calls[0]["args"] == {"x": 1}

    def test_kit_minimax_resolves_to_json_tag_parser(self):
        raw = '<tool_call>{"name": "g", "arguments": {}}</tool_call>'
        calls, _ = salvage_tool_calls("kit.minimax-m2.7-229b", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "g"

    def test_kit_deepseek_resolves_to_deepseek_parser(self):
        raw = (
            "<|tool_calls_begin|><|tool_call_begin|>function\nf<|tool_sep|>"
            '{"a": 1}<|tool_call_end|><|tool_calls_end|>'
        )
        calls, _ = salvage_tool_calls("kit.deepseek-v4-flash", raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "f"

    def test_kit_gpt_oss_is_noop(self):
        # gpt-oss has no salvage parser (uses a separate channel format) — must
        # be a safe no-op, not a mis-resolution.
        raw = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        calls, cleaned = salvage_tool_calls("kit.gpt-oss-120b", raw)
        assert calls == []
        assert cleaned == raw


# ---------------------------------------------------------------------------
# Safety / no-op cases
# ---------------------------------------------------------------------------

class TestSafety:
    def test_unknown_model_is_noop(self):
        raw = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        calls, cleaned = salvage_tool_calls("anthropic/claude-3-haiku", raw)
        assert calls == []
        assert cleaned == raw

    def test_empty_content_is_noop(self):
        assert salvage_tool_calls("google/gemma-4-31b-it", "") == ([], "")
        assert salvage_tool_calls("google/gemma-4-31b-it", None) == ([], None)

    def test_none_model_name_is_noop(self):
        assert salvage_tool_calls(None, "<call:f />") == ([], "<call:f />")

    def test_multimodal_list_content_passes_through_untouched(self):
        blocks = [{"type": "text", "text": "hello"}]
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", blocks)
        assert calls == []
        assert cleaned is blocks  # identity, not just equality

    def test_no_pattern_match_returns_content_unchanged(self):
        raw = "Plain text answer with no markup."
        calls, cleaned = salvage_tool_calls("google/gemma-4-31b-it", raw)
        assert calls == []
        assert cleaned == raw

    def test_case_insensitive_match(self):
        raw = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        calls, _ = salvage_tool_calls("MiniMax/MiniMax-M2.7", raw)
        assert len(calls) == 1
