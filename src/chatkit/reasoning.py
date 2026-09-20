"""Reasoning-model handling for the KIT endpoint: budget defaults + response repair.

Some models the KIT endpoint serves emit their chain of thought on a **separate
``reasoning_content`` channel** rather than inside ``content``. That channel is
invisible to ``langchain-openai`` — neither ``_convert_dict_to_message`` nor
``_convert_delta_to_message_chunk`` reads it (verified against
``langchain-openai`` 1.1.0) — and, worse, it is billed against the *same*
``max_tokens`` budget as the answer. Two failure modes follow:

* **Budget starvation (the common one).** The model reasons past ``max_tokens``
  and the request ends with ``finish_reason="length"`` before a single token of
  ``content`` is emitted. The caller gets an ``AIMessage`` with ``content=""``
  and no indication why. Measured on ``kit.glm-5.3`` (2026-09-07, 6-15 KB judge
  prompts, ``max_tokens=3000``, ``temperature=0.1``): 3 of 4 prompts returned
  ``finish_reason="length"`` with ``output_token_details.reasoning`` at
  3013-3015 — i.e. **the reasoning consumed 100% of the completion budget**.
  Downstream this surfaced as ``json.JSONDecodeError: Expecting value: line 1
  column 1 (char 0)`` in an LLM-judge, which points nowhere near the cause.

* **Channel loss.** Even on a clean ``finish_reason="stop"`` the reasoning text
  is dropped on the floor, so a model that answers *inside* its reasoning
  channel looks like it returned nothing.

The remedies here are deliberately split by direction:

**Outbound** — ``reasoning_effort`` is the only thinking-budget knob the KIT
endpoint actually honours for these models. Probed on ``kit.glm-5.3``
(2026-09-07): ``thinking={"type": "disabled"}``, ``enable_thinking=False``,
``chat_template_kwargs={"enable_thinking": False}`` and ``reasoning={"max_tokens":
0}`` are all accepted **without a 400 and without any effect** — silently
ignored, which is the worst kind of knob. ``reasoning_effort`` changes behaviour:
``"low"`` cut reasoning to 216-718 characters and fixed 4 of 4 judge prompts at
an unchanged ``max_tokens=3000``; ``"none"`` merges the reasoning back into
``content`` (an unhelpful shape for JSON-mode callers). Raising ``max_tokens``
instead was measured and **rejected**: at 16000 the same four prompts took
90-452 s and one hit the endpoint's 504 gateway timeout at 600 s.

**Inbound** — surface ``reasoning_content`` on ``additional_kwargs`` so it is at
least visible, promote it into ``content`` when the model finished normally but
left ``content`` empty, and log a pointed warning when the budget was starved so
the next reader is not left staring at a JSON parse error. Promotion is skipped
whenever the turn carries a **tool call**: ``content=""`` plus
``tool_calls=[...]`` plus ``finish_reason="tool_calls"`` is the shape of a
perfectly normal ReAct hop, not of a model answering inside its reasoning
channel — the tool call *is* the answer. Promoting there dumped the chain of
thought into ``content`` on *every* tool-calling turn of a reasoning model, and
in a multi-agent loop that monologue re-entered the message history on each hop
(token inflation, and traces an LLM judge later reads as if they were the
answer). The reasoning is still surfaced on ``additional_kwargs``; only the
promotion and its flag are withheld.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

logger = logging.getLogger("chatkit")

__all__ = [
    "REASONING_MODEL_MARKERS",
    "DEFAULT_REASONING_EFFORT",
    "REASONING_CONTENT_KEY",
    "REASONING_PROMOTED_KEY",
    "is_reasoning_model",
    "default_reasoning_effort",
    "extract_reasoning_content",
    "apply_reasoning_content",
]

#: Lowercase substrings of KIT model ids whose completions carry a separate
#: ``reasoning_content`` channel billed against ``max_tokens``.
#:
#: Established by probing **every** chat-capable model in the KIT catalog on
#: 2026-09-07 with an identical minimal prompt and recording
#: ``len(reasoning_content)``. Only the GLM family (served directly as
#: ``kit.glm-5.3`` and behind the ``alias.complex-local`` alias) came back with a
#: non-empty reasoning channel. ``kit.deepseek-v4-flash``,
#: ``kit.mistral-small-4-119b-a8b``, the ``azure.gpt-*`` and ``google.*`` routes
#: all returned ``reasoning_content=""`` and are therefore untouched by every
#: code path in this module.
#:
#: Matched as a lowercase substring of the model id, the same convention
#: :mod:`chatkit.normalizer` uses for its strict-template families.
REASONING_MODEL_MARKERS: tuple[str, ...] = ("glm", "complex-local")

#: Applied to reasoning models when the caller does not pass an explicit
#: ``reasoning_effort``. ``"low"`` is the measured sweet spot: it keeps a real
#: (if terse) chain of thought while leaving the answer room to be emitted.
DEFAULT_REASONING_EFFORT = "low"

#: ``additional_kwargs`` key carrying the raw reasoning channel.
REASONING_CONTENT_KEY = "reasoning_content"
#: ``additional_kwargs`` flag set when reasoning was promoted into ``content``.
REASONING_PROMOTED_KEY = "reasoning_promoted"


def is_reasoning_model(model_name: Optional[str]) -> bool:
    """True if ``model_name`` names a KIT model with a separate reasoning channel."""
    name = (model_name or "").lower()
    return any(marker in name for marker in REASONING_MODEL_MARKERS)


def default_reasoning_effort(model_name: Optional[str]) -> Optional[str]:
    """The ``reasoning_effort`` to default to for ``model_name``, or ``None``.

    ``None`` means "send no ``reasoning_effort`` at all", which is the right
    answer for every non-reasoning model: the KIT endpoint passes the parameter
    through to backends that may reject or misinterpret it.
    """
    return DEFAULT_REASONING_EFFORT if is_reasoning_model(model_name) else None


def extract_reasoning_content(obj: Any) -> str:
    """Pull ``reasoning_content`` out of an OpenAI message / streaming delta.

    Handles the three shapes the OpenAI SDK hands back for a field that is not in
    its own schema: a plain ``dict``, a pydantic model exposing the extra field as
    an attribute, and a pydantic model that parked it in ``model_extra``.
    Returns ``""`` when absent, so callers can treat the result as a plain string.
    """
    if obj is None:
        return ""
    value: Any = None
    if isinstance(obj, Mapping):
        value = obj.get(REASONING_CONTENT_KEY)
    else:
        value = getattr(obj, REASONING_CONTENT_KEY, None)
        if value is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, Mapping):
                value = extra.get(REASONING_CONTENT_KEY)
    return value if isinstance(value, str) else ""


def _has_tool_calls(msg: Any, finish_reason: Optional[str]) -> bool:
    """True if this turn's answer is a tool call rather than text.

    Checked across every shape the answer can arrive in, because the two call
    sites hand in different objects: a finished ``AIMessage`` exposes
    ``tool_calls`` / ``invalid_tool_calls``, a streaming ``AIMessageChunk``
    accumulator exposes ``tool_call_chunks``, and the legacy OpenAI shapes
    (``additional_kwargs["tool_calls"]``, ``additional_kwargs["function_call"]``)
    are what ``langchain-openai`` leaves behind for calls it could not parse into
    the typed lists. ``finish_reason`` is consulted last and on its own merit: it
    is the endpoint's own statement that the completion ended in a call.
    """
    if finish_reason in ("tool_calls", "function_call"):
        return True
    for attr in ("tool_calls", "tool_call_chunks", "invalid_tool_calls"):
        if getattr(msg, attr, None):
            return True
    kwargs = getattr(msg, "additional_kwargs", None)
    if isinstance(kwargs, Mapping):
        return bool(kwargs.get("tool_calls") or kwargs.get("function_call"))
    return False


def apply_reasoning_content(
    msg: Any,
    reasoning: str,
    finish_reason: Optional[str] = None,
    model_name: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> Optional[str]:
    """Attach ``reasoning`` to ``msg`` and decide whether it must become the answer.

    Always records the reasoning under ``additional_kwargs["reasoning_content"]``
    (langchain-openai drops it entirely), then applies the two repairs:

    * ``content`` empty on a *completed* generation → the model answered inside
      its reasoning channel. Promote the reasoning to ``content`` and flag it, so
      a caller that only reads ``.content`` still gets the answer instead of "".
      Deliberately **not** done for ``finish_reason == "length"``: a truncated
      chain of thought is not an answer, and handing back half a monologue would
      turn a loud failure into a plausible-looking wrong result.
    * ``content`` empty and ``finish_reason == "length"`` → budget starvation.
      Nothing can be recovered, so log the diagnosis pointing at the real cause.

    Never promotes when the turn carries a **tool call** (in any of the shapes
    :func:`_has_tool_calls` knows). ``content=""`` with ``tool_calls=[...]`` and
    ``finish_reason="tool_calls"`` is what every ordinary ReAct hop looks like:
    the model did not answer inside its reasoning channel, it called a tool, and
    the call is the answer. The reasoning is still recorded on
    ``additional_kwargs``; the promotion, the flag and the "promoting" log line
    are all withheld. A tool call cut off by ``finish_reason == "length"`` gets
    its own warning — its arguments may be truncated, which is a real failure,
    but not the budget-starvation one and not one a monologue can stand in for.

    Returns the text promoted into ``content``, or ``None`` if nothing was
    promoted. Mutates ``msg`` in place. Safe to call with ``reasoning=""``.
    """
    content = getattr(msg, "content", "")
    has_content = bool(content.strip()) if isinstance(content, str) else bool(content)

    if reasoning:
        kwargs = getattr(msg, "additional_kwargs", None)
        if isinstance(kwargs, dict):
            kwargs[REASONING_CONTENT_KEY] = reasoning

    if has_content:
        return None

    if _has_tool_calls(msg, finish_reason):
        if finish_reason == "length":
            logger.warning(
                "[ChatKIT] %s hit max_tokens (%s) while emitting a tool call: the "
                "call is truncated and its arguments may be incomplete (%d chars of "
                "reasoning_content came with it). Raise max_tokens or lower "
                "reasoning_effort — the reasoning channel is not a substitute for "
                "the call, so nothing is promoted.",
                model_name or "the model",
                max_tokens if max_tokens is not None else "unset",
                len(reasoning),
            )
        # An ordinary tool-calling turn: empty content is correct here, and it
        # happens on every hop, so it is deliberately not logged.
        return None

    if finish_reason == "length":
        logger.warning(
            "[ChatKIT] %s returned an EMPTY content with finish_reason='length': the "
            "reasoning channel consumed the whole max_tokens budget (%s) before the "
            "answer began (%d chars of reasoning_content). Pass a lower "
            "reasoning_effort (chatkit defaults reasoning models to %r) or raise "
            "max_tokens.",
            model_name or "the model",
            max_tokens if max_tokens is not None else "unset",
            len(reasoning),
            DEFAULT_REASONING_EFFORT,
        )
        return None

    if not reasoning:
        return None

    logger.info(
        "[ChatKIT] %s left content empty (finish_reason=%r) but produced %d chars of "
        "reasoning_content — promoting the reasoning channel to content.",
        model_name or "the model", finish_reason, len(reasoning),
    )
    kwargs = getattr(msg, "additional_kwargs", None)
    if isinstance(kwargs, dict):
        kwargs[REASONING_PROMOTED_KEY] = True
    try:
        msg.content = reasoning
    except Exception:  # pragma: no cover - defensive: frozen/validated message models
        return None
    return reasoning
