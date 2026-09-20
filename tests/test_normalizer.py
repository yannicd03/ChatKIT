"""Unit tests for the KIT strict-chat-template message normalizer.

`normalize_kit_messages` repairs the vLLM-template violations observed on the
KIT sweeps:

  * mistral-small / minimax: "Cannot set `add_generation_prompt` to True when
    the last message is from the assistant."
  * minimax: "Message has tool role, but there was no previous assistant
    message with a tool call!"

The non-negotiable property is that the pass is a **strict no-op on
already-valid sequences** — the models that work today (gpt-oss, gemma, qwen,
and single-agent on every model) must see byte-identical input. The rest of
the cases prove it actually repairs the broken shapes, and that it is
idempotent.
"""
import pytest

from chatkit.normalizer import normalize_kit_messages
from chatkit.client import make_chat_kit_class


def _assistant_tc(tcid="call_1", name="handoff", args="{}", content=""):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": tcid, "type": "function",
             "function": {"name": name, "arguments": args}},
        ],
    }


def _tool(tcid="call_1", content="result", name=None):
    d = {"role": "tool", "content": content, "tool_call_id": tcid}
    if name is not None:
        d["name"] = name
    return d


# ---------------------------------------------------------------------------
# No-op guarantee on valid sequences
# ---------------------------------------------------------------------------

class TestNoOpOnValidSequences:
    def test_plain_user_turn_unchanged(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == msgs
        assert cont is False

    def test_canonical_tool_sequence_unchanged(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            _assistant_tc(),
            _tool(),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == msgs
        assert cont is False

    def test_parallel_tool_calls_run_unchanged(self):
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function",
                 "function": {"name": "g", "arguments": "{}"}},
            ],
        }
        msgs = [
            {"role": "user", "content": "q"},
            assistant,
            _tool(tcid="a"),
            _tool(tcid="b"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == msgs
        assert cont is False

    def test_trailing_user_message_unchanged(self):
        msgs = [
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "follow-up"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == msgs
        assert cont is False

    def test_does_not_mutate_input(self):
        msgs = [{"role": "user", "content": "q"}, _tool(tcid="orphan")]
        snapshot = [dict(m) for m in msgs]
        normalize_kit_messages(msgs)
        assert msgs == snapshot  # original list/dicts untouched


# ---------------------------------------------------------------------------
# Repair: orphaned tool message (minimax "no previous assistant" 400)
# ---------------------------------------------------------------------------

class TestOrphanedToolRepair:
    def test_orphan_tool_after_user_gets_synthetic_parent(self):
        msgs = [
            {"role": "user", "content": "q"},
            _tool(tcid="x", name="lookup"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool"]
        parent = out[1]
        assert parent["tool_calls"][0]["id"] == "x"
        assert parent["tool_calls"][0]["function"]["name"] == "lookup"
        assert out[2]["tool_call_id"] == "x"
        assert cont is False

    def test_orphan_tool_attaches_to_existing_trailing_assistant(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "thinking"},
            _tool(tcid="x"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool"]
        assert out[1]["content"] == "thinking"
        assert out[1]["tool_calls"][0]["id"] == "x"

    def test_orphan_tool_missing_id_gets_synthesized_matching_id(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "tool", "content": "result"},  # no tool_call_id
        ]
        out, cont = normalize_kit_messages(msgs)
        parent_id = out[1]["tool_calls"][0]["id"]
        assert out[2]["tool_call_id"] == parent_id  # parent <-> tool match

    def test_synthesized_id_satisfies_mistral_9char_rule(self):
        import re
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "tool", "content": "result"},  # forces id synthesis
        ]
        out, _ = normalize_kit_messages(msgs)
        synth_id = out[1]["tool_calls"][0]["id"]
        assert re.fullmatch(r"[a-zA-Z0-9]{9}", synth_id), synth_id

    def test_real_tool_call_id_passed_through_untouched(self):
        msgs = [
            {"role": "user", "content": "q"},
            _tool(tcid="abc123def"),  # valid 9-char id
        ]
        out, _ = normalize_kit_messages(msgs)
        assert out[1]["tool_calls"][0]["id"] == "abc123def"
        assert out[2]["tool_call_id"] == "abc123def"

    def test_orphan_tool_run_shares_one_parent(self):
        msgs = [
            {"role": "user", "content": "q"},
            _tool(tcid="x"),
            _tool(tcid="y"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool", "tool"]
        ids = {tc["id"] for tc in out[1]["tool_calls"]}
        assert ids == {"x", "y"}


# ---------------------------------------------------------------------------
# Repair: trailing assistant message (mistral add_generation_prompt 400)
# ---------------------------------------------------------------------------

class TestTrailingAssistantRepair:
    def test_trailing_empty_assistant_dropped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": ""},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == [{"role": "user", "content": "q"}]
        assert cont is False

    def test_trailing_whitespace_assistant_dropped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "   \n"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user"]
        assert cont is False

    def test_multiple_trailing_empty_assistants_all_dropped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": None},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user"]

    def test_trailing_content_assistant_untouched_for_lenient_models(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a real partial answer"},
        ]
        # Family tokens plus a live KIT id: the remedy is keyed on the family
        # substring, so a concrete catalog id is only worth naming to prove the
        # ``kit.``-prefixed spelling also lands in the lenient branch.
        for model in ("", "qwen", "gpt-oss", "kit.deepseek-v4-flash"):
            out, cont = normalize_kit_messages(msgs, model_name=model)
            assert out == msgs
            assert cont is False

    def test_trailing_content_assistant_triggers_continue_final_mistral(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a real partial answer"},
        ]
        out, cont = normalize_kit_messages(
            msgs, model_name="kit.mistral-small-4-119b-a8b")
        assert out == msgs
        assert cont is True


# ---------------------------------------------------------------------------
# Repair: trailing assistant carrying unanswered tool_calls
# ---------------------------------------------------------------------------

class TestTrailingAssistantWithToolCalls:
    def test_trailing_handoff_toolcall_gets_synthetic_tool_response(self):
        msgs = [
            {"role": "user", "content": "plan the job shop"},
            _assistant_tc(tcid="abc123def", name="transfer_to_supervisor",
                          content="handing off"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool"]
        assert out[2]["tool_call_id"] == "abc123def"
        assert out[2]["name"] == "transfer_to_supervisor"
        assert cont is False

    def test_trailing_parallel_toolcalls_each_get_a_response(self):
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": "a1b2c3d4e", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}},
                {"id": "z9y8x7w6v", "type": "function",
                 "function": {"name": "g", "arguments": "{}"}},
            ],
        }
        msgs = [{"role": "user", "content": "q"}, assistant]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool", "tool"]
        assert {out[2]["tool_call_id"], out[3]["tool_call_id"]} == {
            "a1b2c3d4e", "z9y8x7w6v"}
        assert cont is False

    def test_trailing_toolcall_missing_id_synthesized_9char(self):
        import re
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"type": "function",
                 "function": {"name": "transfer", "arguments": "{}"}},
            ],
        }
        msgs = [{"role": "user", "content": "q"}, assistant]
        out, _ = normalize_kit_messages(msgs)
        synth_id = out[1]["tool_calls"][0]["id"]
        assert re.fullmatch(r"[a-zA-Z0-9]{9}", synth_id), synth_id
        assert out[2]["tool_call_id"] == synth_id

    def test_idempotent_on_closed_handoff(self):
        msgs = [
            {"role": "user", "content": "q"},
            _assistant_tc(tcid="abc123def", name="transfer"),
        ]
        once, c1 = normalize_kit_messages(msgs)
        twice, c2 = normalize_kit_messages(once)
        assert once == twice
        assert c1 == c2 is False


# ---------------------------------------------------------------------------
# Idempotence
# ---------------------------------------------------------------------------

class TestIdempotence:
    @pytest.mark.parametrize("msgs", [
        [{"role": "user", "content": "q"}, _tool(tcid="x")],
        [{"role": "user", "content": "q"},
         {"role": "assistant", "content": ""}],
        [{"role": "user", "content": "q"}, _assistant_tc(), _tool()],
        [{"role": "user", "content": "q"},
         {"role": "assistant", "content": "partial"}],
    ])
    def test_second_pass_is_stable(self, msgs):
        once, cont1 = normalize_kit_messages(msgs)
        twice, cont2 = normalize_kit_messages(once)
        assert once == twice
        assert cont1 == cont2


# ---------------------------------------------------------------------------
# ChatKIT wiring: the normalizer is actually applied at the payload chokepoint
# ---------------------------------------------------------------------------

class TestChatKITPayloadWiring:
    @pytest.fixture
    def model(self):
        ChatKIT = make_chat_kit_class()
        # No network is touched by _get_request_payload; a dummy key is fine.
        return ChatKIT(
            api_key="sk-test", base_url="https://example.invalid/v1",
            model="kit.mistral-small-4-119b-a8b",
        )

    def test_orphan_tool_repaired_in_payload(self, model):
        from langchain_core.messages import HumanMessage, ToolMessage
        payload = model._get_request_payload([
            HumanMessage(content="q"),
            ToolMessage(content="result", tool_call_id="x"),
        ])
        roles = [m["role"] for m in payload["messages"]]
        assert roles == ["user", "assistant", "tool"]
        assert "continue_final_message" not in (payload.get("extra_body") or {})

    def test_trailing_content_assistant_sets_extra_body(self, model):
        from langchain_core.messages import HumanMessage, AIMessage
        payload = model._get_request_payload([
            HumanMessage(content="q"),
            AIMessage(content="a real partial answer"),
        ])
        eb = payload.get("extra_body") or {}
        assert eb.get("continue_final_message") is True
        assert eb.get("add_generation_prompt") is False

    def test_valid_sequence_payload_untouched(self, model):
        from langchain_core.messages import HumanMessage
        payload = model._get_request_payload([HumanMessage(content="hi")])
        assert [m["role"] for m in payload["messages"]] == ["user"]

    def test_minimax_trailing_content_appends_user_no_extra_body(self):
        ChatKIT = make_chat_kit_class()
        # Bare family token: the remedy is selected by name substring, so this
        # is what the test is actually about (see the module's other minimax
        # cases), not whichever minimax id the KIT catalog carries today.
        model = ChatKIT(
            api_key="sk-test", base_url="https://example.invalid/v1",
            model="minimax",
        )
        from langchain_core.messages import HumanMessage, AIMessage
        payload = model._get_request_payload([
            HumanMessage(content="q"),
            AIMessage(content="a real partial answer"),
        ])
        assert [m["role"] for m in payload["messages"]] == [
            "user", "assistant", "user"]
        assert "continue_final_message" not in (payload.get("extra_body") or {})


# ---------------------------------------------------------------------------
# Repair: INTERIOR assistant tool_call imbalance
# ---------------------------------------------------------------------------

class TestInteriorToolImbalance:
    def test_interior_handoff_toolcall_gets_synthetic_response(self):
        msgs = [
            {"role": "user", "content": "plan the job shop"},
            _assistant_tc(tcid="realcall1", name="get_layout"),
            _tool(tcid="realcall1", content="layout data"),
            _assistant_tc(tcid="handoff01", name="transfer_to_supervisor",
                          content="handing off"),
            {"role": "assistant", "content": "supervisor thinking"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == [
            "user", "assistant", "tool", "assistant", "tool", "assistant"]
        assert out[4]["tool_call_id"] == "handoff01"
        assert out[2]["tool_call_id"] == "realcall1"
        assert cont is False

    def test_interior_partial_parallel_calls_filled(self):
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": "aaaaaaaa1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}},
                {"id": "bbbbbbbb2", "type": "function",
                 "function": {"name": "g", "arguments": "{}"}},
            ],
        }
        msgs = [
            {"role": "user", "content": "q"},
            assistant,
            _tool(tcid="aaaaaaaa1", content="only this one"),
            {"role": "user", "content": "next"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == [
            "user", "assistant", "tool", "tool", "user"]
        assert {out[2]["tool_call_id"], out[3]["tool_call_id"]} == {
            "aaaaaaaa1", "bbbbbbbb2"}
        assert cont is False

    def test_balanced_interior_run_untouched(self):
        msgs = [
            {"role": "user", "content": "q"},
            _assistant_tc(tcid="cccccccc3", name="f"),
            _tool(tcid="cccccccc3"),
            {"role": "user", "content": "again"},
            _assistant_tc(tcid="dddddddd4", name="g"),
            _tool(tcid="dddddddd4"),
        ]
        out, cont = normalize_kit_messages(msgs)
        assert out == msgs
        assert cont is False

    def test_stray_tool_with_unmatched_id_dropped(self):
        msgs = [
            {"role": "user", "content": "q"},
            _assistant_tc(tcid="match0000", name="f"),
            _tool(tcid="match0000", content="real"),
            _tool(tcid="ghost0000", content="stray"),
            {"role": "user", "content": "next"},
        ]
        out, cont = normalize_kit_messages(msgs)
        assert [m["role"] for m in out] == ["user", "assistant", "tool", "user"]
        assert out[2]["tool_call_id"] == "match0000"

    def test_idempotent_on_interior_imbalance(self):
        msgs = [
            {"role": "user", "content": "q"},
            _assistant_tc(tcid="handoff01", name="transfer"),
            {"role": "assistant", "content": "next agent"},
        ]
        once, c1 = normalize_kit_messages(msgs)
        twice, c2 = normalize_kit_messages(once)
        assert once == twice
        assert c1 == c2


# ---------------------------------------------------------------------------
# Model-aware trailing assistant
# ---------------------------------------------------------------------------

class TestModelAwareTrailingAssistant:
    """Family tokens, not catalog ids.

    ``normalize_kit_messages`` selects the remedy by lowercase substring, so the
    family token is the whole subject of these tests; a concrete id is named
    only where one is actually in the catalog (``kit.mistral-small-4-119b-a8b``,
    2026-09-20).
    """

    def test_minimax_trailing_content_gets_user_nudge_not_continue_final(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a real partial answer"},
        ]
        out, cont = normalize_kit_messages(msgs, model_name="minimax")
        assert [m["role"] for m in out] == ["user", "assistant", "user"]
        assert out[1]["content"] == "a real partial answer"  # preserved
        assert cont is False

    def test_mistral_trailing_content_still_uses_continue_final(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a real partial answer"},
        ]
        out, cont = normalize_kit_messages(
            msgs, model_name="kit.mistral-small-4-119b-a8b")
        assert out == msgs
        assert cont is True

    def test_unknown_model_defaults_to_no_remedy(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "partial"},
        ]
        out, cont = normalize_kit_messages(msgs)  # no model_name
        assert out == msgs
        assert cont is False

    def test_minimax_trailing_empty_assistant_still_dropped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": ""},
        ]
        out, cont = normalize_kit_messages(msgs, model_name="minimax")
        assert out == [{"role": "user", "content": "q"}]
        assert cont is False

    def test_minimax_nudge_is_idempotent(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "partial"},
        ]
        once, c1 = normalize_kit_messages(msgs, model_name="minimax")
        twice, c2 = normalize_kit_messages(once, model_name="minimax")
        assert once == twice
        assert c1 == c2 is False
