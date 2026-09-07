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
* **Reasoning models** — models with a separate ``reasoning_content`` channel
  (the GLM family on KIT today) get a ``reasoning_effort`` default so their chain
  of thought cannot eat the whole ``max_tokens`` budget and leave ``content``
  empty, and their reasoning is surfaced on ``additional_kwargs`` instead of
  being dropped by ``langchain-openai``. See :mod:`chatkit.reasoning`.
* **Transport** — ``streaming=True`` by default (prevents "peer closed
  connection" on long responses), a conservative ``timeout``, and a fail-fast
  VPN preflight in :func:`get_kit_model`.
* **Resilience** — every model call runs under :class:`chatkit.retry.TransientRetry`,
  the same stepped-backoff core the raw surface uses (:mod:`chatkit.raw`), so a
  flaky endpoint is waited out rather than surfaced as a failed agent turn. The
  OpenAI SDK's own ``max_retries`` defaults to ``0`` here for exactly the reason
  given in :mod:`chatkit.raw` — stacking two retry layers doubles the backoff and
  hides the failure.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import socket
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel

from .constants import KIT_API_KEY_ENV, KIT_BASE_URL, KIT_VPN_HOST
from .normalizer import normalize_kit_messages
from .reasoning import (
    apply_reasoning_content,
    default_reasoning_effort,
    extract_reasoning_content,
)
from .retry import SHARED_RETRY
from .tool_call_parsers import salvage_tool_calls

logger = logging.getLogger("chatkit")

# Re-entrancy guard. ``ChatOpenAI._generate`` delegates to ``self._stream`` when
# ``streaming=True``, so a naive wrapper on both would nest one retry ladder inside
# the other and multiply the attempt budget. Whichever entry point is reached first
# owns the retry; inner ones pass straight through. A ContextVar (not an instance
# flag) because ORCA-style callers share one model instance across concurrently
# running agents, where an instance flag would leak between coroutines.
_IN_RETRY = contextvars.ContextVar("chatkit_in_retry", default=False)

# Sentinel: "the stream ended before yielding anything".
_NO_CHUNK = object()

# Sentinel distinguishing "caller said nothing about reasoning_effort" (apply the
# per-model default) from "caller explicitly asked for none" (send no parameter).
_UNSET = object()


def _reasoning_from_response(response) -> tuple[str, Optional[str]]:
    """``(reasoning_content, finish_reason)`` from a non-streaming chat completion.

    Accepts both the pydantic ``ChatCompletion`` the OpenAI SDK returns and the
    plain dict some transports hand to ``_create_chat_result``.
    """
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        return "", None
    choice = choices[0]
    if isinstance(choice, dict):
        return extract_reasoning_content(choice.get("message")), choice.get("finish_reason")
    return extract_reasoning_content(getattr(choice, "message", None)), getattr(
        choice, "finish_reason", None)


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
    from pydantic import PrivateAttr

    class ChatKIT(ChatOpenAI):
        """``ChatOpenAI`` for the KIT endpoint with strict-template + salvage guards.

        Normalizes the outbound message list at the single payload chokepoint
        (``_get_request_payload``, which feeds sync/async/stream alike) and
        salvages inline tool-call markup on the way back in. Both passes are
        no-ops on well-behaved traffic, so models that work today are unaffected.
        """

        # --- Transient-error retry -------------------------------------------
        # ``None`` (the default) means "use the process-wide SHARED_RETRY";
        # ``False`` disables retry for this instance; a TransientRetry instance
        # uses that ladder. Set via ``get_kit_model(retry=...)``.
        _retry: Any = PrivateAttr(default=None)

        def _effective_retry(self):
            if self._retry is False:
                return None
            return self._retry or SHARED_RETRY

        def _on_retry(self, exc, attempt, wait):
            logger.warning(
                "[ChatKIT] transient error from KIT (attempt %d, retry in %.0fs) "
                "model=%s: %s",
                attempt, wait, getattr(self, "model_name", "?"), exc,
            )

        # Non-streaming: the whole response is produced inside the retried call,
        # so a transient failure re-runs cleanly with nothing already emitted.
        def _generate(self, *args, **kwargs):
            call = super()._generate
            retry = self._effective_retry()
            if retry is None or _IN_RETRY.get():
                return call(*args, **kwargs)
            token = _IN_RETRY.set(True)
            try:
                return retry.run(lambda: call(*args, **kwargs), on_retry=self._on_retry)
            finally:
                _IN_RETRY.reset(token)

        async def _agenerate(self, *args, **kwargs):
            call = super()._agenerate
            retry = self._effective_retry()
            if retry is None or _IN_RETRY.get():
                return await call(*args, **kwargs)
            token = _IN_RETRY.set(True)
            try:
                return await retry.arun(
                    lambda: call(*args, **kwargs), on_retry=self._on_retry)
            finally:
                _IN_RETRY.reset(token)

        # Streaming: retry only covers opening the stream — i.e. up to and
        # including the FIRST chunk, which is what forces the request. Once a
        # chunk has been handed to the caller the response is partially consumed
        # and re-running would duplicate emitted text, so mid-stream failures
        # propagate. This is the common KIT case anyway: connection refused / VPN
        # down / "Open WebUI: Server Connection Error" all land before byte one.
        def _stream(self, *args, **kwargs):
            call = super()._stream
            retry = self._effective_retry()

            def _open():
                iterator = call(*args, **kwargs)
                return iterator, next(iterator, _NO_CHUNK)

            if retry is None or _IN_RETRY.get():
                iterator, first = _open()
            else:
                token = _IN_RETRY.set(True)
                try:
                    iterator, first = retry.run(_open, on_retry=self._on_retry)
                finally:
                    _IN_RETRY.reset(token)

            acc = None
            if first is not _NO_CHUNK:
                acc = first
                yield first
            for chunk in iterator:
                acc = chunk if acc is None else acc + chunk
                yield chunk
            reasoning_tail = self._reasoning_tail_chunk(acc)
            if reasoning_tail is not None:
                yield reasoning_tail
            tail = self._salvage_tail_chunk(acc)
            if tail is not None:
                yield tail

        async def _astream(self, *args, **kwargs):
            call = super()._astream
            retry = self._effective_retry()

            async def _open():
                iterator = call(*args, **kwargs).__aiter__()
                try:
                    return iterator, await iterator.__anext__()
                except StopAsyncIteration:
                    return iterator, _NO_CHUNK

            if retry is None or _IN_RETRY.get():
                iterator, first = await _open()
            else:
                token = _IN_RETRY.set(True)
                try:
                    iterator, first = await retry.arun(_open, on_retry=self._on_retry)
                finally:
                    _IN_RETRY.reset(token)

            acc = None
            if first is not _NO_CHUNK:
                acc = first
                yield first
            async for chunk in iterator:
                acc = chunk if acc is None else acc + chunk
                yield chunk
            reasoning_tail = self._reasoning_tail_chunk(acc)
            if reasoning_tail is not None:
                yield reasoning_tail
            tail = self._salvage_tail_chunk(acc)
            if tail is not None:
                yield tail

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
            reasoning, finish_reason = _reasoning_from_response(response)
            for gen in result.generations:
                msg = getattr(gen, "message", None)
                if isinstance(msg, AIMessage):
                    # Reasoning first: a promoted answer is still eligible for
                    # tool-call salvage, and salvage must see the final content.
                    apply_reasoning_content(
                        msg, reasoning, finish_reason,
                        model_name=self.model_name, max_tokens=self.max_tokens,
                    )
                    _salvage_into_message(self.model_name, msg)
            return result

        # --- Inbound (streaming): keep the reasoning channel alive ----------
        # ``langchain-openai`` builds each chunk with ``_convert_delta_to_message_chunk``,
        # which reads only content/function_call/tool_calls — ``reasoning_content``
        # never leaves the raw delta. This is the single chokepoint every streamed
        # chunk passes through, so re-attaching it here means LangChain's own
        # ``additional_kwargs`` merge (which concatenates strings) reassembles the
        # full reasoning text across chunks for free.
        def _convert_chunk_to_generation_chunk(
            self, chunk, default_chunk_class, base_generation_info,
        ):
            gen_chunk = super()._convert_chunk_to_generation_chunk(
                chunk, default_chunk_class, base_generation_info)
            if gen_chunk is None:
                return None
            choices = (chunk.get("choices") or []) if isinstance(chunk, dict) else []
            if choices:
                reasoning = extract_reasoning_content(choices[0].get("delta"))
                if reasoning:
                    msg = getattr(gen_chunk, "message", None)
                    kwargs = getattr(msg, "additional_kwargs", None)
                    if isinstance(kwargs, dict):
                        kwargs["reasoning_content"] = reasoning
            return gen_chunk

        # --- Inbound (streaming): salvage via a tail chunk ------------------
        # Under ``streaming=True`` LangChain assembles the message from streamed
        # chunks via ``generate_from_stream`` and never calls
        # ``_create_chat_result``. We accumulate the stream, and if the finished
        # message has empty ``tool_calls`` but salvageable inline markup, emit
        # one extra chunk carrying the reconstructed calls. The leftover markup
        # stays in ``content`` (already-streamed text can't be retracted), but
        # the ReAct loop now sees the structured calls and routes correctly.
        # Streaming twin of the ``_create_chat_result`` reasoning repair. Under
        # ``streaming=True`` LangChain assembles the final message from the chunks
        # we yield, so a promotion cannot be done by mutating anything — the
        # reasoning has to be emitted as one extra chunk of content, exactly as
        # the tool-call salvage below emits its reconstructed calls.
        def _reasoning_tail_chunk(self, acc):
            if acc is None:
                return None
            msg = getattr(acc, "message", None)
            if msg is None:
                return None
            reasoning = (getattr(msg, "additional_kwargs", None) or {}).get(
                "reasoning_content") or ""
            finish_reason = (getattr(acc, "generation_info", None) or {}).get(
                "finish_reason")
            # Mutates the accumulator too, so the salvage pass below sees the
            # promoted content rather than the empty string it replaced.
            promoted = apply_reasoning_content(
                msg, reasoning, finish_reason,
                model_name=self.model_name, max_tokens=self.max_tokens,
            )
            if not promoted:
                return None
            return ChatGenerationChunk(message=AIMessageChunk(content=promoted))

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
    max_retries: int = 0,
    timeout: float = 120,
    streaming: bool = True,
    preflight: bool = True,
    retry: Any = None,
    reasoning_effort: Any = _UNSET,
    **kwargs: Any,
) -> BaseChatModel:
    """Construct a :class:`ChatKIT` model with the KIT defaults baked in.

    Args:
        model: KIT model id, e.g. ``"kit.qwen3.5-397b-A17b"``.
        api_key: KIT API key. Defaults to the ``KIT_API_KEY`` environment var.
        base_url: KIT OpenAI-compatible base URL.
        temperature, max_tokens, timeout: standard generation / transport knobs
            (defaults chosen for KIT's long-response behaviour).
        max_retries: the OpenAI SDK's own retry count. Defaults to ``0`` because
            :class:`chatkit.retry.TransientRetry` owns retries here — stacking both
            doubles the backoff and hides the failure (same rationale as
            :mod:`chatkit.raw`). Raise it only if you also pass ``retry=False``.
        reasoning_effort: thinking budget for models with a separate
            ``reasoning_content`` channel. Left unset (the default) chatkit applies
            :data:`chatkit.reasoning.DEFAULT_REASONING_EFFORT` to the reasoning
            families in :data:`chatkit.reasoning.REASONING_MODEL_MARKERS` and sends
            nothing for every other model. Pass ``None`` to send nothing even for a
            reasoning model — note that an unbounded chain of thought is billed
            against ``max_tokens`` and can consume it entirely, returning
            ``content=""`` with ``finish_reason="length"``. Pass ``"medium"`` /
            ``"high"`` to trade latency for depth (budget accordingly).
        retry: transient-error policy. ``None`` (default) uses the process-wide
            :data:`chatkit.retry.SHARED_RETRY`; pass a :class:`TransientRetry` for
            an independent ladder, or ``False`` to disable retry entirely and fall
            back to whatever ``max_retries`` the SDK is given.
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
    if reasoning_effort is _UNSET:
        reasoning_effort = default_reasoning_effort(model)
        if reasoning_effort is not None:
            logger.info(
                "[ChatKIT] %s has a separate reasoning channel billed against "
                "max_tokens; defaulting reasoning_effort=%r so the answer is not "
                "starved of budget. Pass reasoning_effort=None to opt out.",
                model, reasoning_effort,
            )
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    ChatKIT = _get_chat_kit_class()
    model = ChatKIT(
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
    if retry is not None:
        model._retry = retry
    return model
