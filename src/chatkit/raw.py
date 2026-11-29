"""Raw ``openai`` SDK surface for the KIT ki-toolbox endpoint — no LangChain.

The KIT endpoint is OpenAI-compatible, so this is deliberately thin — it bakes in
the base URL, the ``KIT_API_KEY`` lookup, a structured socket timeout, and
(crucially) KIT's transient-error handling from :mod:`chatkit.retry`. KIT's "Open
WebUI: Server Connection Error" arrives with a non-5xx status, so the OpenAI SDK's
own retries miss it; :class:`~chatkit.retry.TransientRetry` catches it by message.

This module (plus :mod:`chatkit.constants` and :mod:`chatkit.retry`) only needs
``openai`` + ``httpx`` — chatkit's core install deps. It is what non-LangChain
consumers (e.g. code built directly on the OpenAI SDK) import; the LangChain
``ChatKIT`` model in :mod:`chatkit.client` (the ``chatkit[langchain]`` extra) is a
second surface over this same retry core.
"""

from __future__ import annotations

from typing import Optional

import httpx
from openai import OpenAI

from .constants import DEFAULT_KIT_MODEL, KIT_BASE_URL, kit_api_key
from .retry import TransientRetry, create_with_retry
from .usage import record_openai_usage

__all__ = ["kit_client", "kit_chat_create"]


def kit_client(api_key: Optional[str] = None, base_url: Optional[str] = None, **openai_kwargs) -> OpenAI:
    """A configured ``openai.OpenAI`` pointed at KIT.

    ``max_retries=0`` because :class:`~chatkit.retry.TransientRetry` owns retries —
    layering the SDK's own retries on top would double the backoff and hide the
    KIT-specific transient.

    Any ``**openai_kwargs`` override the defaults, so a caller who wants a
    different budget passes e.g. ``timeout=30.0`` (or an ``httpx.Timeout``).
    """
    kwargs = {
        "base_url": base_url or KIT_BASE_URL,
        "api_key": kit_api_key(api_key),
        # Structured timeout so a socket hang trips connect/read/write/pool budgets
        # individually rather than blocking on a single bulk value: connect/write/pool
        # stay short because they are what catches a dead socket (a dropped connection) fast.
        #
        # ``read`` is the odd one out. This surface is non-streaming, so read is a hard
        # ceiling on *total generation time*, not on an idle socket — and a non-streamed
        # KIT completion legitimately takes minutes. The old read=60.0 silently capped
        # that. ORCA (ADR-035) measured even 120 s on the LangChain surface failing a
        # whole benchmark cell 30/30 with "Request timed out." and standardised on 600 s,
        # which is also where the endpoint's own gateway gives up (a 504 at 600 s — see
        # the :mod:`chatkit.reasoning` module docstring).
        "timeout": httpx.Timeout(connect=20.0, read=600.0, write=10.0, pool=5.0),
        "max_retries": 0,
    }
    kwargs.update(openai_kwargs)
    return OpenAI(**kwargs)


def kit_chat_create(
    client=None,
    *,
    retry: Optional[TransientRetry] = None,
    on_retry=None,
    **create_kwargs,
):
    """One ``chat.completions.create`` against KIT with stepped-backoff retry.

    Builds a default client/model if not supplied. Pass a shared ``retry`` to keep the
    backoff level persistent across a sequence of calls.
    """
    client = client or kit_client()
    create_kwargs.setdefault("model", DEFAULT_KIT_MODEL)
    response = create_with_retry(client, retry=retry, on_retry=on_retry, **create_kwargs)
    # Token accounting (:mod:`chatkit.usage`). A streamed response has no usage
    # block on the object itself and is skipped; pass
    # ``stream_options={"include_usage": True}`` and read the last chunk if needed.
    if not create_kwargs.get("stream"):
        try:
            record_openai_usage(create_kwargs.get("model", ""), response)
        except Exception:  # pragma: no cover - accounting must never break a call
            pass
    return response
