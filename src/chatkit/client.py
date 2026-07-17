"""The :class:`ChatKIT` LangChain chat model for the KIT ki-toolbox endpoint.

``ChatKIT`` is a thin :class:`~langchain_openai.ChatOpenAI` subclass that folds
in every hard-won lesson about serving open models through KIT's vLLM
OpenAI-compatible endpoint:

* **Outbound** — a strict-template message normalizer runs at the single payload
  chokepoint (:meth:`_get_request_payload`), so mistral/minimax stop 400'ing on
  the message shapes multi-agent processors emit. No-op on valid sequences.
  See :mod:`chatkit.normalizer`.
* **Inbound** — inline tool-call salvage runs on both the non-streaming
  (:meth:`_create_chat_result`) and streaming (:meth:`_stream`/:meth:`_astream`)
  paths, reconstructing structured ``tool_calls`` if a model leaks them as text.
  Defensive: KIT's vLLM parses tool calls server-side, so this is dormant for
  the KIT models observed to date. See :mod:`chatkit.tool_call_parsers`.
* **Transport** — ``streaming=True`` by default (prevents "peer closed
  connection" on long responses), a conservative ``timeout``, and a fail-fast
  VPN preflight in :func:`get_kit_model`.
"""
from __future__ import annotations

import json
import logging
import os
import socket
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel

from .normalizer import normalize_kit_messages
from .tool_call_parsers import salvage_tool_calls

logger = logging.getLogger("chatkit")

#: Default base URL for the KIT ki-toolbox OpenAI-compatible endpoint.
KIT_BASE_URL = "https://ki-toolbox.scc.kit.edu/api/v1"
#: Host used for the fail-fast VPN reachability preflight.
KIT_VPN_HOST = "ki-toolbox.scc.kit.edu"
#: Environment variable read for the API key when one isn't passed explicitly.
KIT_API_KEY_ENV = "KIT_API_KEY"


def _salvage_into_message(model_name: str, msg) -> None:
    """Mutate an ``AIMessage`` in place: fill empty ``tool_calls`` from inline
    markup in ``content`` if a known family grammar is present. No-op otherwise.
    """
    if getattr(msg, "tool_calls", None):
        return  # model already produced a structured tool call — don't double-parse
    salvaged, cleaned = salvage_tool_calls(model_name, msg.content)
    if not salvaged:
        return
    msg.tool_calls = list(salvaged)
    msg.content = cleaned if isinstance(cleaned, str) else msg.content
    logger.info(
        "[ChatKIT] Salvaged %d tool call(s) from inline markup for model=%s: %s",
        len(salvaged), model_name, [c["name"] for c in salvaged],
    )


def make_chat_kit_class():
    """Build the :class:`ChatKIT` subclass lazily.

    Keeps ``langchain_openai`` an optional-at-import dependency and mirrors the
    per-provider import style used by higher-level model factories.
    """
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from langchain_openai import ChatOpenAI

    class ChatKIT(ChatOpenAI):
        """``ChatOpenAI`` for the KIT endpoint with strict-template + salvage guards.

        Normalizes the outbound message list at the single payload chokepoint
        (``_get_request_payload``, which feeds sync/async/stream alike) and
        salvages inline tool-call markup on the way back in. Both passes are
        no-ops on well-behaved traffic, so models that work today are unaffected.
        """

        # --- Outbound: strict-template message normalization ----------------
        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            msgs = payload.get("messages")
            if isinstance(msgs, list) and msgs:
                new_msgs, continue_final = normalize_kit_messages(
                    msgs, model_name=getattr(self, "model_name", "") or "")
                payload["messages"] = new_msgs
                if continue_final:
                    extra_body = dict(payload.get("extra_body") or {})
                    extra_body["continue_final_message"] = True
                    extra_body["add_generation_prompt"] = False
                    payload["extra_body"] = extra_body
            return payload

        # --- Inbound (non-streaming): salvage on _create_chat_result --------
        def _create_chat_result(self, response, generation_info=None):
            result = super()._create_chat_result(response, generation_info)
            for gen in result.generations:
                msg = getattr(gen, "message", None)
                if isinstance(msg, AIMessage):
                    _salvage_into_message(self.model_name, msg)
            return result

        # --- Inbound (streaming): salvage via a tail chunk ------------------
        # Under ``streaming=True`` LangChain assembles the message from streamed
        # chunks via ``generate_from_stream`` and never calls
        # ``_create_chat_result``. We accumulate the stream, and if the finished
        # message has empty ``tool_calls`` but salvageable inline markup, emit
        # one extra chunk carrying the reconstructed calls. The leftover markup
        # stays in ``content`` (already-streamed text can't be retracted), but
        # the ReAct loop now sees the structured calls and routes correctly.
        def _salvage_tail_chunk(self, acc):
            if acc is None:
                return None
            msg = getattr(acc, "message", None)
            if msg is None:
                return None
            if getattr(msg, "tool_calls", None) or getattr(msg, "tool_call_chunks", None):
                return None  # structured calls already present
            salvaged, _cleaned = salvage_tool_calls(self.model_name, msg.content)
            if not salvaged:
                return None
            tool_call_chunks = [
                {
                    "name": c["name"],
                    "args": json.dumps(c["args"]),
                    "id": c["id"],
                    "index": idx,
                    "type": "tool_call_chunk",
                }
                for idx, c in enumerate(salvaged)
            ]
            logger.info(
                "[ChatKIT] Salvaged %d tool call(s) from streamed inline markup "
                "for model=%s: %s",
                len(salvaged), self.model_name, [c["name"] for c in salvaged],
            )
            return ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_call_chunks=tool_call_chunks)
            )

        def _stream(self, *args, **kwargs):
            acc = None
            for chunk in super()._stream(*args, **kwargs):
                acc = chunk if acc is None else acc + chunk
                yield chunk
            tail = self._salvage_tail_chunk(acc)
            if tail is not None:
                yield tail

        async def _astream(self, *args, **kwargs):
            acc = None
            async for chunk in super()._astream(*args, **kwargs):
                acc = chunk if acc is None else acc + chunk
                yield chunk
            tail = self._salvage_tail_chunk(acc)
            if tail is not None:
                yield tail

    return ChatKIT


# Module-level cache so `make_chat_kit_class()` builds the class only once.
_CHAT_KIT_CLASS = None


def _get_chat_kit_class():
    global _CHAT_KIT_CLASS
    if _CHAT_KIT_CLASS is None:
        _CHAT_KIT_CLASS = make_chat_kit_class()
    return _CHAT_KIT_CLASS


def _vpn_preflight(host: str = KIT_VPN_HOST, port: int = 443, timeout: float = 5.0) -> None:
    """Fail fast with a clear message if the KIT endpoint is unreachable.

    A liveness check only — it does NOT verify the per-user KIT budget, which is
    metered separately and can be exhausted while the host is perfectly
    reachable. Preflight a budget check before long benchmark runs.
    """
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.close()
    except (socket.timeout, OSError):
        raise ConnectionError(
            f"Cannot reach {host} — are you connected to the KIT VPN?"
        )


def get_kit_model(
    model: str,
    *,
    api_key: Optional[str] = None,
    base_url: str = KIT_BASE_URL,
    temperature: float = 0.2,
    max_tokens: int = 10000,
    max_retries: int = 1,
    timeout: float = 120,
    streaming: bool = True,
    preflight: bool = True,
    **kwargs: Any,
) -> BaseChatModel:
    """Construct a :class:`ChatKIT` model with the KIT defaults baked in.

    Args:
        model: KIT model id, e.g. ``"kit.qwen3.5-397b-A17b"``.
        api_key: KIT API key. Defaults to the ``KIT_API_KEY`` environment var.
        base_url: KIT OpenAI-compatible base URL.
        temperature, max_tokens, max_retries, timeout: standard generation /
            transport knobs (defaults chosen for KIT's long-response behaviour).
        streaming: keep ``True`` (default) to avoid "peer closed connection" on
            long responses. Inline tool-call salvage is wired for both the
            streaming and non-streaming paths.
        preflight: run a fail-fast VPN reachability check before constructing
            the client. Set ``False`` in environments where the socket probe is
            unwanted (tests, non-KIT base URLs).
        **kwargs: forwarded to :class:`ChatKIT` / ``ChatOpenAI``.

    Returns:
        A ready-to-use :class:`ChatKIT` instance.
    """
    if preflight:
        _vpn_preflight()
    ChatKIT = _get_chat_kit_class()
    return ChatKIT(
        api_key=api_key or os.environ.get(KIT_API_KEY_ENV),
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        timeout=timeout,
        streaming=streaming,
        **kwargs,
    )
