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
  connection" on long responses), a ``timeout`` of 600 s (the endpoint's own
  gateway limit; the old 120 s lost whole benchmark cells — see
  :func:`get_kit_model`), and a fail-fast reachability preflight against the
  host the model will actually talk to, in :func:`get_kit_model`.
* **Endpoint identity** — the KIT base URL and the ``KIT_API_KEY`` key are
  resolved on the model itself, so a ``ChatKIT`` can neither be built against
  ``api.openai.com`` nor send an ``OPENAI_API_KEY`` to KIT.
* **Resilience** — every model call runs under :class:`chatkit.retry.TransientRetry`,
  the same stepped-backoff core the raw surface uses (:mod:`chatkit.raw`), so a
  flaky endpoint is waited out rather than surfaced as a failed agent turn. The
  OpenAI SDK's own ``max_retries`` defaults to ``0`` here for exactly the reason
  given in :mod:`chatkit.raw` — stacking two retry layers doubles the backoff and
  hides the failure. How much of a call the retry covers depends on the entry
  point, and ``ChatKIT`` routes the entry points deliberately — see
  ``_should_stream`` in :func:`make_chat_kit_class`:

  * ``invoke()`` / ``ainvoke()`` (and therefore every LangGraph node that returns
    a message rather than streaming one) get **whole-call** retry: the response is
    buffered before the caller sees any of it, so a failure *anywhere* in the
    call — including a mid-stream ``httpx.RemoteProtocolError: peer closed
    connection`` on a long answer — is re-run cleanly.
  * ``.stream()`` / ``.astream()`` and live token consumers (LangGraph
    ``stream_mode="messages"``, ``astream_events``) get **open-only** retry:
    everything up to the first chunk is retried, and mid-stream failures
    propagate, because re-running a partly-delivered response would duplicate
    tokens the caller has already seen.
"""
from __future__ import annotations

import contextvars
import json
import logging
import socket
import time
from typing import Any, Optional
from urllib.parse import urlparse

from langchain_core.language_models import BaseChatModel

from .constants import KIT_BASE_URL, KIT_VPN_HOST, kit_api_key
from .normalizer import normalize_kit_messages
from .reasoning import (
    apply_reasoning_content,
    default_reasoning_effort,
    extract_reasoning_content,
)
from .retry import SHARED_RETRY
from .tool_call_parsers import salvage_tool_calls
from .usage import record_usage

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


def _reasoning_by_choice(response) -> list[tuple[str, Optional[str]]]:
    """``(reasoning_content, finish_reason)`` per choice of a chat completion.

    One entry per ``choices[i]``, in order. Reading ``choices[0]`` alone was
    wrong for ``n > 1``: every choice carries its own reasoning channel and its
    own ``finish_reason``, so choice 0's chain of thought was promoted into every
    sibling generation whose ``content`` happened to be empty, and choice 0's
    ``finish_reason="length"`` suppressed promotion for siblings that had
    finished cleanly.

    Accepts both the pydantic ``ChatCompletion`` the OpenAI SDK returns and the
    plain dict some transports hand to ``_create_chat_result``.
    """
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    pairs: list[tuple[str, Optional[str]]] = []
    for choice in choices or ():
        if isinstance(choice, dict):
            pairs.append(
                (extract_reasoning_content(choice.get("message")), choice.get("finish_reason")))
        else:
            pairs.append(
                (extract_reasoning_content(getattr(choice, "message", None)),
                 getattr(choice, "finish_reason", None)))
    return pairs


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
    from langchain_core.language_models.chat_models import (
        agenerate_from_stream,
        generate_from_stream,
    )
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from langchain_openai import ChatOpenAI
    from pydantic import PrivateAttr, model_validator

    # The marker LangGraph's ``stream_mode="messages"`` and ``astream_events``
    # attach to the run manager; ``BaseChatModel._should_stream`` reads it as
    # "someone is consuming tokens live". Private to langchain-core, so import it
    # defensively: if a future release moves or renames it we fall back to the
    # inherited routing (open-only retry everywhere, i.e. today's behaviour)
    # rather than failing to import chatkit at all.
    try:
        from langchain_core.tracers._streaming import _StreamingCallbackHandler
    except ImportError:  # pragma: no cover — depends on langchain-core internals
        _StreamingCallbackHandler = None

    class ChatKIT(ChatOpenAI):
        """``ChatOpenAI`` for the KIT endpoint with strict-template + salvage guards.

        Normalizes the outbound message list at the single payload chokepoint
        (``_get_request_payload``, which feeds sync/async/stream alike) and
        salvages inline tool-call markup on the way back in. Both passes are
        no-ops on well-behaved traffic, so models that work today are unaffected.

        Also routes the public entry points so the transient-error retry covers as
        much of each call as is safe: buffered callers (``invoke``/``ainvoke``) get
        whole-call retry via ``_generate``/``_agenerate``, live token consumers
        (``.stream()``, ``astream_events``, LangGraph ``stream_mode="messages"``)
        keep open-only retry via ``_stream``/``_astream``. See ``_should_stream``.
        """

        # --- Endpoint identity: the KIT key, the KIT base URL, nothing else ---
        # ``ChatOpenAI`` fills both from the OpenAI environment when they are not
        # passed: ``openai_api_key`` is a ``default_factory`` reading
        # ``OPENAI_API_KEY``, and ``openai_api_base`` falls back to
        # ``OPENAI_API_BASE`` (and, once it is still ``None``, to ``OPENAI_BASE_URL``
        # inside the SDK client). Inherited unchanged that gives two silent
        # failures: ``ChatKIT(model=...)`` talks to api.openai.com on the user's
        # OpenAI credential, and ``get_kit_model()`` with ``KIT_API_KEY`` unset
        # SENDS that credential to KIT — probed: ``root_async_client`` came out with
        # ``base_url=https://ki-toolbox.scc.kit.edu/api/v1/`` and the OpenAI
        # ``sk-`` key, while the sync path failed only at the first call with the
        # unrelated-looking "Sync client is not available".
        #
        # ``mode="before"`` is the hook that can fix it: field defaults (that
        # ``default_factory``) have not run yet, so an absent key is still absent
        # and distinguishable from an explicit one — a ``mode="after"`` validator
        # would already be holding the OpenAI key and could not tell. Both
        # spellings of each alias are accepted and explicit arguments win, so this
        # only ever decides what happens when the caller said nothing.
        @model_validator(mode="before")
        @classmethod
        def _resolve_kit_endpoint(cls, values):
            if not isinstance(values, dict):
                return values
            api_key = values.pop("api_key", None)
            openai_api_key = values.pop("openai_api_key", None)
            # explicit > KIT_API_KEY > KeyError naming both, at construction time
            # and identically to the raw surface (:func:`chatkit.constants.kit_api_key`).
            values["api_key"] = kit_api_key(api_key or openai_api_key)
            base_url = values.pop("base_url", None)
            openai_api_base = values.pop("openai_api_base", None)
            values["base_url"] = base_url or openai_api_base or KIT_BASE_URL
            # Ask for token usage on streamed calls. ``ChatOpenAI`` turns
            # ``stream_usage`` on by itself only for api.openai.com; with any
            # custom ``base_url`` it stays off, so every streamed KIT call — the
            # default here — came back with no usage at all. KIT meters tokens
            # (per minute, hour and month) and counts prompt-cache hits at 10%,
            # so usage is the only way to see what a call cost. vLLM/LiteLLM
            # honour ``stream_options.include_usage``. An explicit value wins.
            values.setdefault("stream_usage", True)
            return values

        # --- Transient-error retry -------------------------------------------
        # ``None`` (the default) means "use the process-wide SHARED_RETRY";
        # ``False`` disables retry for this instance; a TransientRetry instance
        # uses that ladder. Set via ``get_kit_model(retry=...)``.
        _retry: Any = PrivateAttr(default=None)

        def _effective_retry(self):
            if self._retry is False:
                return None
            return self._retry or SHARED_RETRY

        def _record_usage(self, msg) -> None:
            # Accounting must never break a model call.
            try:
                record_usage(getattr(self, "model_name", "") or "",
                             getattr(msg, "usage_metadata", None))
            except Exception:  # pragma: no cover - defensive
                logger.debug("[ChatKIT] usage accounting failed", exc_info=True)

        def _on_retry(self, exc, attempt, wait):
            logger.warning(
                "[ChatKIT] transient error from KIT (attempt %d, retry in %.0fs) "
                "model=%s: %s",
                attempt, wait, getattr(self, "model_name", "?"), exc,
            )

        # --- Entry-point routing: who gets whole-call retry ------------------
        # ``BaseChatModel._should_stream`` returns True as soon as ``streaming`` is
        # in ``model_fields_set`` — which ``get_kit_model`` always makes true, since
        # it passes ``streaming=True`` explicitly. So ``_generate_with_cache`` used
        # to iterate ``self._stream`` directly for EVERY entry point, and the only
        # retry production ever got was the open-only one below: a KIT connection
        # dropped halfway through a long answer ("peer closed connection ...
        # incomplete chunked read") was never retried at all.
        #
        # The rule now: retry the whole call exactly when nobody can have observed
        # partial output.
        #   * explicit ``stream=`` kwarg — what ``.stream()``/``.astream()`` pass —
        #     means the caller is iterating chunks itself: defer to the inherited
        #     routing and keep open-only semantics.
        #   * a ``_StreamingCallbackHandler`` on the run manager means LangGraph
        #     ``stream_mode="messages"`` / ``astream_events`` is tapping the tokens
        #     live: same deal — a whole-call retry would re-emit what it delivered.
        #   * anything else is a buffered caller (``invoke``/``ainvoke``): route to
        #     ``_generate``, which owns the whole call and can safely re-run it.
        def _should_stream(self, *, async_api: bool, run_manager=None, **kwargs) -> bool:
            inherited = super()._should_stream
            if kwargs.get("stream") or _StreamingCallbackHandler is None:
                return inherited(async_api=async_api, run_manager=run_manager, **kwargs)
            handlers = getattr(run_manager, "handlers", None) or []
            if any(isinstance(h, _StreamingCallbackHandler) for h in handlers):
                return inherited(async_api=async_api, run_manager=run_manager, **kwargs)
            return False

        # Buffered: the whole response is assembled inside the retried call and
        # returned in one piece, so a transient failure anywhere in it — including
        # mid-stream — re-runs cleanly with nothing already emitted.
        #
        # ``self.streaming`` still has to reach the wire, because the streaming
        # transport is what prevents "peer closed connection" on long responses in
        # the first place. It does NOT happen for free: langchain-openai 1.x dropped
        # the old ``if self.streaming: return generate_from_stream(self._stream(...))``
        # branch from ``_generate``, but ``_default_params`` still puts
        # ``"stream": self.streaming`` in the payload — so ``super()._generate()``
        # would post a streaming request and then hand the SDK ``Stream`` object to
        # ``_create_chat_result``, which dies on ``.model_dump()``. We therefore fold
        # the stream ourselves. ``_IN_RETRY`` makes the inner ``self._stream`` pass
        # straight through, so there is exactly one ladder, and the reasoning/salvage
        # tail chunks still run because ``self._stream`` is ChatKIT's.
        def _generate(self, *args, **kwargs):
            inner = super()._generate

            def call():
                if self.streaming:
                    return generate_from_stream(self._stream(*args, **kwargs))
                return inner(*args, **kwargs)

            retry = self._effective_retry()
            if retry is None or _IN_RETRY.get():
                return call()
            token = _IN_RETRY.set(True)
            try:
                return retry.run(call, on_retry=self._on_retry)
            finally:
                _IN_RETRY.reset(token)

        async def _agenerate(self, *args, **kwargs):
            inner = super()._agenerate

            async def call():
                if self.streaming:
                    return await agenerate_from_stream(self._astream(*args, **kwargs))
                return await inner(*args, **kwargs)

            retry = self._effective_retry()
            if retry is None or _IN_RETRY.get():
                return await call()
            token = _IN_RETRY.set(True)
            try:
                return await retry.arun(call, on_retry=self._on_retry)
            finally:
                _IN_RETRY.reset(token)

        # Streaming: retry only covers opening the stream — i.e. up to and
        # including the FIRST chunk, which is what forces the request. Once a
        # chunk has been handed to the caller the response is partially consumed
        # and re-running would duplicate emitted text, so mid-stream failures
        # propagate. That is a real gap, not a rare one — KIT's production failures
        # were mid-stream ("Response payload is not completed", "incomplete chunked
        # read") — which is why buffered callers are routed away from here.
        # Reached directly by ``.stream()``/``.astream()`` and by live token
        # consumers (``_should_stream`` above keeps them here), and re-entrantly
        # from ``_generate``/``_agenerate``, where the outer ladder already owns
        # the call and this one passes through.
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
            if acc is not None:
                self._record_usage(getattr(acc, "message", None))
            reasoning_tail = self._reasoning_tail_chunk(acc)
            if reasoning_tail is not None:
                # Merge rather than mutate: the salvage pass below must see the
                # promoted content, but ``acc`` may be the very chunk yielded
                # above (a one-chunk stream), which is no longer ours to edit.
                acc = acc + reasoning_tail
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
            if acc is not None:
                self._record_usage(getattr(acc, "message", None))
            reasoning_tail = self._reasoning_tail_chunk(acc)
            if reasoning_tail is not None:
                acc = acc + reasoning_tail  # see the sync twin: merge, never mutate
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
            # Generation i belongs to choice i — ``super()._create_chat_result``
            # builds the generations by walking the choices in order. A length
            # mismatch is tolerated rather than trusted: a generation with no
            # matching choice is left exactly as langchain-openai produced it.
            # One response = one call: every generation carries the same
            # response-level usage, so record it once.
            if result.generations:
                self._record_usage(getattr(result.generations[0], "message", None))
            by_choice = _reasoning_by_choice(response)
            for index, gen in enumerate(result.generations):
                msg = getattr(gen, "message", None)
                if not isinstance(msg, AIMessage):
                    continue
                reasoning, finish_reason = (
                    by_choice[index] if index < len(by_choice) else ("", None))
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

        # --- Inbound (streaming): reasoning promotion via a tail chunk -------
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
            # Promote on a copy, never on ``acc.message``. ``apply_reasoning_content``
            # rewrites the message it is handed, and when the stream carried
            # exactly one chunk the accumulator IS that chunk — the object already
            # yielded to the caller. Mutating it rewrote delivered output after the
            # fact and, because the same text also left here as the tail chunk, a
            # consumer that accumulates chunks saw the promoted answer twice.
            # ``_stream``/``_astream`` merge this tail back into their accumulator
            # instead, which is what the salvage pass below then reads.
            # ``additional_kwargs`` is copied too, or the promotion flag would land
            # in the delivered chunk's dict.
            probe = msg.model_copy(update={
                "additional_kwargs": dict(getattr(msg, "additional_kwargs", None) or {}),
            })
            promoted = apply_reasoning_content(
                probe, reasoning, finish_reason,
                model_name=self.model_name, max_tokens=self.max_tokens,
            )
            if not promoted:
                return None
            return ChatGenerationChunk(message=AIMessageChunk(content=promoted))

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

    return ChatKIT


# Module-level cache so `make_chat_kit_class()` builds the class only once.
_CHAT_KIT_CLASS = None


def _get_chat_kit_class():
    global _CHAT_KIT_CLASS
    if _CHAT_KIT_CLASS is None:
        _CHAT_KIT_CLASS = make_chat_kit_class()
    return _CHAT_KIT_CLASS


# Successful probes only, keyed by ``(host, port)`` -> monotonic expiry. The
# probe is a blocking connect and a multi-agent app builds many models against
# the same host, so N constructions used to cost N connects on the hot path.
# Failures are deliberately NOT cached: a network that comes back up must be
# usable at once, and a cached failure would keep raising for the rest of the TTL.
_PREFLIGHT_OK: dict[tuple[str, int], float] = {}
_PREFLIGHT_TTL_S = 60.0
# One dropped SYN used to be fatal: the preflight runs at construction time,
# outside every retry ladder, so a transient blip ended a long run with a
# "are you connected to the KIT VPN?" message that was simply untrue (the KIT
# endpoint is public and needs no VPN, only the API key). A few
# quick attempts ride that out while a genuinely unreachable host still fails in
# seconds — the whole point of a fail-fast check.
_PREFLIGHT_ATTEMPTS = 3
_PREFLIGHT_PAUSE_S = 1.0


def _preflight_target(base_url: str) -> tuple[str, int]:
    """``(host, port)`` to probe for ``base_url``; port defaults by scheme."""
    parsed = urlparse(base_url)
    return parsed.hostname or KIT_VPN_HOST, parsed.port or (
        80 if parsed.scheme == "http" else 443)


def _vpn_preflight(
    base_url: str = KIT_BASE_URL,
    *,
    timeout: float = 5.0,
    attempts: int = _PREFLIGHT_ATTEMPTS,
    pause: float = _PREFLIGHT_PAUSE_S,
    sleep=None,
) -> None:
    """Fail fast with a clear message if the endpoint host is unreachable.

    Probes the host and port of ``base_url`` itself. Probing the hardcoded KIT
    host instead was wrong twice over for an overridden ``base_url`` (argument or
    ``KIT_BASE_URL`` env): the host the request will actually go to was never
    checked, and a perfectly healthy mirror was refused whenever KIT was down.

    A liveness check only — it does NOT verify the per-user KIT budget, which is
    metered separately and can be exhausted while the host is perfectly
    reachable. Preflight a budget check before long benchmark runs.

    ``sleep`` is an injected clock (``None`` resolves :func:`time.sleep` at call
    time), the same seam :class:`chatkit.retry.TransientRetry` offers.
    """
    host, port = _preflight_target(base_url)
    sleep = sleep or time.sleep
    if _PREFLIGHT_OK.get((host, port), 0.0) > time.monotonic():
        return
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            socket.create_connection((host, port), timeout=timeout).close()
        except (socket.timeout, OSError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                sleep(pause)
            continue
        _PREFLIGHT_OK[(host, port)] = time.monotonic() + _PREFLIGHT_TTL_S
        return
    # Name the host and the error that came back. For KIT's own host, add that
    # no VPN is needed (the endpoint is public, access goes by the API key), so
    # nobody goes hunting for one.
    detail = f": {last_error}"
    if host == KIT_VPN_HOST:
        detail += " (the KIT endpoint needs no VPN: check the network and the KIT service status)"

    raise ConnectionError(
        f"Cannot reach {host}:{port} after {attempts} attempt(s){detail}"
    ) from last_error


def get_kit_model(
    model: str,
    *,
    api_key: Optional[str] = None,
    base_url: str = KIT_BASE_URL,
    temperature: float = 0.2,
    max_tokens: int = 10000,
    max_retries: int = 0,
    timeout: float = 600,
    streaming: bool = True,
    preflight: bool = True,
    retry: Any = None,
    reasoning_effort: Any = _UNSET,
    **kwargs: Any,
) -> BaseChatModel:
    """Construct a :class:`ChatKIT` model with the KIT defaults baked in.

    Args:
        model: KIT model id, e.g. ``"kit.deepseek-v4-flash"``.
        api_key: KIT API key. Defaults to the ``KIT_API_KEY`` environment var and
            raises at construction when neither is set — never falls back to
            ``OPENAI_API_KEY``, which would ship an OpenAI credential to the KIT
            host (see :func:`chatkit.constants.kit_api_key`).
        base_url: KIT OpenAI-compatible base URL. Also the host the preflight
            probes, and the reason ``OPENAI_API_BASE`` / ``OPENAI_BASE_URL`` can
            never redirect a ``ChatKIT``.
        temperature, max_tokens: generation knobs (defaults chosen for KIT's
            long-response behaviour).
        timeout: transport budget in seconds. ``600`` because the old ``120`` was
            a default nobody chose and it destroyed real runs: downstream (ORCA
            ADR-035, 2026-08-27) a ~148k-prompt-token supervisor workload exceeded
            120 s on 30 of 30 questions and then on three full retry rounds —
            ~11 h of wall clock producing no data, logged only as "Request timed
            out." ``600`` is also where the endpoint's own gateway gives up (a 504
            at 600 s, see the :mod:`chatkit.reasoning` module docstring), so a
            larger value buys nothing; the raw surface uses the same number for
            its ``read`` budget (:mod:`chatkit.raw`).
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
        preflight: run a fail-fast reachability check against ``base_url``'s host
            before constructing the client. A successful probe is memoised per
            host for a minute, so building many models costs one connect. Set
            ``False`` where the socket probe is unwanted (tests, sandboxes).
        **kwargs: forwarded to :class:`ChatKIT` / ``ChatOpenAI``.

    Returns:
        A ready-to-use :class:`ChatKIT` instance.
    """
    if preflight:
        _vpn_preflight(base_url)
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
        api_key=api_key,  # ChatKIT itself resolves explicit > KIT_API_KEY > raise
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
