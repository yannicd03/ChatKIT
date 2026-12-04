"""ChatKIT — the KIT ki-toolbox endpoint, two surfaces over one retry core.

    from chatkit import kit_client, kit_chat_create   # raw OpenAI SDK, core install
    from chatkit import get_kit_model                 # LangChain/LangGraph, chatkit[langchain]

Core surface (always installed — depends only on ``openai`` + ``httpx``):
  * :mod:`chatkit.constants` — shared KIT_BASE_URL / KIT_API_KEY_ENV / model default.
  * :mod:`chatkit.retry` — provider-agnostic ``TransientRetry`` stepped backoff
    (sync ``run`` + async ``arun``), plus the process-wide ``SHARED_RETRY``.
  * :mod:`chatkit.raw` — ``kit_client()`` / ``kit_chat_create()``, the raw
    ``openai.OpenAI`` path used by non-LangChain consumers.
  * :mod:`chatkit.quota` — KIT quota 429s by window (minute/hour/day/month):
    short resets waited out exactly, daily/monthly ones fail fast with a
    process-wide circuit breaker; ``CHATKIT_MAX_QUOTA_WAIT`` sets the cut-off.
  * :mod:`chatkit.usage` — process-wide token accounting per model (input,
    output, prompt-cache hits, quota-weighted cost), optional JSONL log via
    ``CHATKIT_USAGE_LOG``. Both surfaces record every completed call into it.
  * :mod:`chatkit.reasoning` — which KIT models carry a separate
    ``reasoning_content`` channel, the ``reasoning_effort`` default that stops it
    from eating ``max_tokens``, and the response repair the LangChain surface
    applies. Pure stdlib, so raw-SDK callers can use it too.

LangChain surface (the ``chatkit[langchain]`` extra — install
``chatkit[langchain]`` to use these; accessed lazily via module ``__getattr__`` so
importing plain ``chatkit`` never requires ``langchain-core``/``langchain-openai``):
  * :mod:`chatkit.normalizer` — strict vLLM chat-template message repair.
  * :mod:`chatkit.tool_call_parsers` — inline tool-call salvage.
  * :mod:`chatkit.client` — the ``ChatKIT`` model + ``get_kit_model`` factory.
"""

from __future__ import annotations

from .constants import (
    DEFAULT_KIT_MODEL,
    KIT_API_KEY_ENV,
    KIT_BASE_URL,
    KIT_VPN_HOST,
    kit_api_key,
)
from .raw import kit_chat_create, kit_client
from .reasoning import (
    DEFAULT_REASONING_EFFORT,
    REASONING_MODEL_MARKERS,
    default_reasoning_effort,
    extract_reasoning_content,
    is_reasoning_model,
)
from .quota import (
    DEFAULT_MAX_QUOTA_WAIT,
    MAX_QUOTA_WAIT_ENV,
    KitQuota,
    KitQuotaBlocked,
    clear_quota_block,
    parse_kit_quota,
    quota_block,
    quota_from_exception,
)
from .usage import (
    USAGE,
    USAGE_LOG_ENV,
    ModelUsage,
    UsageTracker,
    reset_usage,
    usage_summary,
)
from .retry import (
    DEFAULT_BACKOFF_STEPS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_TIMEOUT_ATTEMPTS,
    NON_TRANSIENT_MARKERS,
    SHARED_RETRY,
    TRANSIENT_MARKERS,
    TransientRetry,
    create_with_retry,
    is_timeout_error,
    is_transient_error,
    is_transient_message,
)

__version__ = "1.4.0"

# Names that require the `chatkit[langchain]` extra. Resolved lazily via
# __getattr__ below so `import chatkit` never pulls in langchain-core/-openai.
_LANGCHAIN_NAMES = frozenset(
    {
        "get_kit_model",
        "make_chat_kit_class",
        "normalize_kit_messages",
        "salvage_tool_calls",
        "ChatKIT",
    }
)

__all__ = [
    # --- core (eager) — raw OpenAI SDK + retry, no langchain required ---------
    "kit_client",
    "kit_chat_create",
    "kit_api_key",
    "TransientRetry",
    "SHARED_RETRY",
    "create_with_retry",
    "is_transient_error",
    "is_transient_message",
    "is_timeout_error",
    "DEFAULT_BACKOFF_STEPS",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_TIMEOUT_ATTEMPTS",
    "TRANSIENT_MARKERS",
    "NON_TRANSIENT_MARKERS",
    "KIT_BASE_URL",
    "KIT_VPN_HOST",
    "KIT_API_KEY_ENV",
    "DEFAULT_KIT_MODEL",
    "REASONING_MODEL_MARKERS",
    "DEFAULT_REASONING_EFFORT",
    "is_reasoning_model",
    "default_reasoning_effort",
    "extract_reasoning_content",
    "KitQuota",
    "KitQuotaBlocked",
    "parse_kit_quota",
    "quota_from_exception",
    "quota_block",
    "clear_quota_block",
    "DEFAULT_MAX_QUOTA_WAIT",
    "MAX_QUOTA_WAIT_ENV",
    "USAGE",
    "USAGE_LOG_ENV",
    "ModelUsage",
    "UsageTracker",
    "usage_summary",
    "reset_usage",
    # --- langchain (lazy) — require `chatkit[langchain]` -----------------------
    "get_kit_model",
    "make_chat_kit_class",
    "normalize_kit_messages",
    "salvage_tool_calls",
    "ChatKIT",
]


def __getattr__(name: str):
    if name not in _LANGCHAIN_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from . import client as _client
    except ImportError as exc:
        raise ImportError(
            f"chatkit.{name} requires the LangChain integration, which is not "
            "installed. Install it with `pip install \"chatkit[langchain]\"` "
            "(or `uv add \"chatkit[langchain]\"`). The langchain-free raw-SDK "
            "surface (kit_client, kit_chat_create, TransientRetry, is_transient_error, "
            "...) does not require this extra."
        ) from exc
    if name == "ChatKIT":
        return _client._get_chat_kit_class()
    return getattr(_client, name)
