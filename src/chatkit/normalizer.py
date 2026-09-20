"""Repair message sequences that strict vLLM chat templates reject.

Some model FAMILIES the KIT endpoint serves ship strict Jinja chat templates
that enforce OpenAI's canonical message ordering: ``mistral`` (in the catalog as
``kit.mistral-small-4-119b-a8b`` on 2026-09-20) and ``minimax`` (observed as
``kit.minimax-m2.7-229b``, since retired from the catalog — the remedy stays,
because families are matched by name substring rather than by catalog id, so a
future minimax id resolves without a code change). The lenient templates
(gpt-oss, gemma, qwen) tolerate the sequences multi-step / multi-agent
processors emit; the strict ones 400 with one of these complaints:

  * "Message has tool role, but there was no previous assistant message with a
    tool call!" — a ``tool`` message whose parent assistant (the one that
    announced the ``tool_call``) got sliced out when per-agent state was
    projected into this model call.
  * "Not the same number of function calls and responses" (mistral) — an
    assistant message *anywhere* in the list announces N ``tool_calls`` but the
    contiguous run of ``tool`` messages that answers it is not exactly those N
    ids. The langgraph-swarm handoff is the canonical source: the departing
    agent's handoff ``tool_call`` is replayed into the next agent's view but its
    ``tool`` result lives in ``message_archive``, so an *interior* assistant is
    left with an unanswered tool_call.
  * "Cannot set ``add_generation_prompt`` to True when the last message is from
    the assistant." — the list ends on an assistant turn while a new generation
    is requested.

:func:`normalize_kit_messages` operates on the post-conversion OpenAI message
dicts and is **idempotent and a strict no-op on already-valid sequences**, so
the models that work today see byte-identical input.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

logger = logging.getLogger("chatkit")


# Models whose strict vLLM chat template rejects a request ending on an
# assistant turn (add_generation_prompt 400) and therefore need a trailing-
# assistant remedy AT ALL. Lenient templates (qwen, gpt-oss, gemma, …) accept
# a trailing assistant turn as-is and MUST be left alone: forcing
# continue_final_message on them makes the model *continue the previous
# agent's finished text*, which empirically returns an empty completion and
# suppresses tool calling entirely (kit.qwen3.5-397b-A17b, 2026-07-12:
# finish=stop, content="", no tool_calls — the identical request without
# continue_final emits the tool call). That silently killed every downstream
# agent in multi-agent handoffs. Matched as a lowercase substring.
_TRAILING_ASSISTANT_STRICT = ("mistral", "minimax")

# Among the strict models: those whose template does NOT honour
# `continue_final_message`. minimax-m2 is a reasoning model: its template
# strips/transforms the trailing assistant turn, so vLLM raises
# "continue_final_message is set but the final message does not appear in the
# chat after applying the chat template". For these we keep the trailing
# assistant content as context but end the list on a synthetic `user` turn
# instead (a plain generation prompt every template accepts).
_CONTINUE_FINAL_UNSUPPORTED = ("minimax",)

# Neutral nudge appended after a trailing assistant turn for models that can't
# use continue_final_message — just enough to make the template emit a
# generation prompt without ending on an assistant.
_GENERATION_NUDGE = "Please continue."


def _needs_trailing_assistant_remedy(model_name: str) -> bool:
    name = (model_name or "").lower()
    return any(tok in name for tok in _TRAILING_ASSISTANT_STRICT)


def _supports_continue_final(model_name: str) -> bool:
    name = (model_name or "").lower()
    return not any(tok in name for tok in _CONTINUE_FINAL_UNSUPPORTED)


def _synthetic_tool_response(tc: dict, fallback_idx: int) -> tuple:
    """Build a synthetic `tool` response for an unanswered tool_call.

    Returns ``(tool_call_id, tool_message)``. A synthesized id satisfies the
    strictest backend we target: mistral requires `tool_call_id` to be exactly
    9 chars of [a-zA-Z0-9] ("… must be a-z, A-Z, 0-9, with a length of 9.");
    `syn` + 6 digits = 9 chars. Model-emitted ids are passed through untouched.
    """
    tcid = tc.get("id") or f"syn{fallback_idx % 1000000:06d}"
    tc["id"] = tcid
    return tcid, {
        "role": "tool",
        "tool_call_id": tcid,
        "name": (tc.get("function") or {}).get("name") or "tool",
        "content": "",
    }


def normalize_kit_messages(message_dicts: list, model_name: str = "") -> Tuple[list, bool]:
    """Repair message sequences that strict vLLM chat templates reject.

    Operates on post-conversion OpenAI message dicts. Idempotent and a strict
    no-op on already-valid sequences. Acts in three passes:

      1. An orphaned ``tool`` run (no announcing assistant) gets a preceding
         assistant with matching ``tool_calls`` — attached to an existing
         trailing assistant when there is one (to avoid two consecutive
         assistant messages, which the strict templates also reject).
      2. For *every* assistant that carries ``tool_calls``, the following
         ``tool`` run is reconciled to answer exactly those ids, in order —
         synthesizing responses for unanswered calls and dropping stray tool
         messages. Already-balanced runs are left byte-identical.
      3. A trailing empty assistant is dropped. A trailing assistant with real
         content is preserved: for models that honour it we signal
         ``continue_final`` (vLLM's ``continue_final_message``); for models that
         do not (minimax) we instead append a neutral ``user`` nudge.

    Returns ``(messages, continue_final)``.
    """
    msgs = [dict(m) for m in message_dicts]

    # --- Pass 1: give orphaned tool runs a valid announcing assistant. ------
    out: list = []
    i, n = 0, len(msgs)
    while i < n:
        m = msgs[i]
        if m.get("role") == "tool":
            prev = out[-1] if out else None
            parent_ok = prev is not None and (
                (prev.get("role") == "assistant" and prev.get("tool_calls"))
                or prev.get("role") == "tool"
            )
            if not parent_ok:
                run = []
                j = i
                while j < n and msgs[j].get("role") == "tool":
                    run.append(msgs[j])
                    j += 1
                tool_calls = []
                for k, tm in enumerate(run):
                    tcid = tm.get("tool_call_id") or f"syn{(i * 100 + k) % 1000000:06d}"
                    tm["tool_call_id"] = tcid
                    tool_calls.append({
                        "id": tcid,
                        "type": "function",
                        "function": {"name": tm.get("name") or "tool",
                                     "arguments": "{}"},
                    })
                if prev is not None and prev.get("role") == "assistant" \
                        and not prev.get("tool_calls"):
                    prev["tool_calls"] = tool_calls
                else:
                    out.append({"role": "assistant", "content": "",
                                "tool_calls": tool_calls})
                out.extend(run)
                logger.warning(
                    "[ChatKIT] Reparented %d orphaned tool message(s) "
                    "to satisfy a strict chat template", len(run))
                i = j
                continue
        out.append(m)
        i += 1

    # --- Pass 2: reconcile every assistant's tool_calls with its tool run. --
    # mistral counts function calls vs responses across the WHOLE list, so an
    # interior assistant with an unanswered tool_call (swarm handoff) 400s just
    # like a trailing one. For each assistant with tool_calls, ensure exactly
    # its ids are answered, in order. No-op when the run already matches.
    balanced: list = []
    k, m2 = 0, len(out)
    while k < m2:
        msg = out[k]
        balanced.append(msg)
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            run = []
            j = k + 1
            while j < m2 and out[j].get("role") == "tool":
                run.append(out[j])
                j += 1
            tcs = msg["tool_calls"]
            tc_ids = [tc.get("id") for tc in tcs]
            run_ids = [t.get("tool_call_id") for t in run]
            already_ok = (
                len(run) == len(tcs)
                and None not in run_ids
                and set(run_ids) == set(tc_ids)
            )
            if already_ok:
                balanced.extend(run)
            else:
                by_id = {}
                for t in run:
                    by_id.setdefault(t.get("tool_call_id"), t)
                new_run = []
                synth_n = 0
                for idx, tc in enumerate(tcs):
                    tcid, synth_tm = _synthetic_tool_response(tc, idx)
                    if tcid in by_id:
                        matched = by_id[tcid]
                        matched["tool_call_id"] = tcid
                        new_run.append(matched)
                    else:
                        new_run.append(synth_tm)
                        synth_n += 1
                balanced.extend(new_run)
                dropped = len(run) - (len(new_run) - synth_n)
                logger.warning(
                    "[ChatKIT] Reconciled tool run for an assistant with "
                    "%d tool_call(s): synthesized %d, dropped %d stray tool "
                    "message(s) to satisfy a strict chat template",
                    len(tcs), synth_n, max(dropped, 0))
            k = j
            continue
        k += 1
    out = balanced

    # --- Pass 3: don't end on an assistant turn. ----------------------------
    continue_final = False
    while out and out[-1].get("role") == "assistant" \
            and not out[-1].get("tool_calls"):
        content = out[-1].get("content")
        if content and str(content).strip():
            if not _needs_trailing_assistant_remedy(model_name):
                # Lenient template: a trailing assistant turn is valid as-is.
                # Do NOT request continuation — it suppresses tool calls and
                # yields empty completions on agent handoffs (see
                # _TRAILING_ASSISTANT_STRICT).
                break
            if _supports_continue_final(model_name):
                continue_final = True
                logger.warning(
                    "[ChatKIT] Trailing assistant message kept; requesting "
                    "continue_final_message to avoid add_generation_prompt 400")
            else:
                out.append({"role": "user", "content": _GENERATION_NUDGE})
                logger.warning(
                    "[ChatKIT] Model %r does not honour continue_final_message; "
                    "appended a neutral user turn after the trailing assistant "
                    "to satisfy a strict chat template", model_name)
            break
        out.pop()
        logger.warning(
            "[ChatKIT] Dropped trailing empty assistant message "
            "to satisfy a strict chat template")
    return out, continue_final
