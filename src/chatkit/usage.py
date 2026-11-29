"""Token accounting for the KIT endpoint, including prompt-cache hits.

Why this exists. KIT meters every key against token quotas as well as the
2,000-requests/day cap — 600k tokens per minute, 6M per hour and 400M per
calendar month (the monthly one was first hit on 2026-11-27 and stopped an ORCA
benchmark campaign for four days). The quota texts define the unit:

    "Free tokens = fresh tokens + 10% of cached tokens
     (prompt-cache hits are 10x cheaper)"

so a prompt-cache hit costs a tenth of a fresh prompt token. KIT has no usage
endpoint and sends no rate-limit headers; the only place a caller can see what a
call cost is the ``usage`` block of the response. Before this module nobody
looked: :class:`~chatkit.client.ChatKIT` streams by default against a custom
``base_url``, and for that combination ``langchain-openai`` leaves
``stream_usage`` off — so streamed calls came back with **no** token usage at
all, and downstream counters undercounted by an order of magnitude. ChatKIT now
asks for streamed usage (``stream_usage=True``) and records every call here.

What is recorded, per model, process-wide and thread-safe:

* ``calls`` — completed calls that reported usage;
* ``input_tokens`` / ``output_tokens`` — as the endpoint reported them;
* ``cache_read_tokens`` — the cached part of ``input_tokens``
  (``usage.prompt_tokens_details.cached_tokens``), summed over the calls that
  reported it;
* ``calls_with_cache_info`` — how many calls reported a cache figure at all.
  ``0`` means the endpoint does not expose cache hits (not that there were none);
* :meth:`ModelUsage.quota_tokens` — the quota-weighted cost,
  ``fresh input + 0.1 × cached input + output``. Whether KIT counts output
  tokens in "free tokens" is not documented; they are included, so this is an
  upper bound.

Opt-in JSONL log. Set ``CHATKIT_USAGE_LOG=/path/to/usage.jsonl`` and every
recorded call is appended as one JSON line (timestamp, model, the four token
figures). Works across processes (append-only, one ``write`` per line) and needs
no code change in the consuming project.

Only completed calls are counted: a call that fails, or a stream that breaks
before the final usage chunk, reports nothing — so failed retry attempts are
invisible here even though KIT may have billed them. Treat the totals as a
lower bound on what the key spent.

Pure stdlib, so the raw-SDK surface (:mod:`chatkit.raw`) records through it too.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

__all__ = [
    "CACHED_TOKEN_WEIGHT",
    "USAGE_LOG_ENV",
    "ModelUsage",
    "UsageTracker",
    "USAGE",
    "record_usage",
    "record_openai_usage",
    "usage_summary",
    "reset_usage",
]

logger = logging.getLogger("chatkit.usage")

#: KIT's weight for a prompt-cache hit in "free tokens" (from the quota text).
CACHED_TOKEN_WEIGHT = 0.1

#: Environment variable naming an optional JSONL file every call is appended to.
USAGE_LOG_ENV = "CHATKIT_USAGE_LOG"


@dataclass
class ModelUsage:
    """Running token totals for one model."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    calls_with_cache_info: int = 0

    @property
    def fresh_input_tokens(self) -> int:
        return max(self.input_tokens - self.cache_read_tokens, 0)

    @property
    def cache_hit_ratio(self) -> Optional[float]:
        """Cached share of the input tokens, or ``None`` if never reported."""
        if self.calls_with_cache_info == 0 or self.input_tokens == 0:
            return None
        return self.cache_read_tokens / self.input_tokens

    def quota_tokens(self) -> float:
        """Quota-weighted cost: fresh input + 0.1 × cached input + output."""
        return (self.fresh_input_tokens
                + CACHED_TOKEN_WEIGHT * self.cache_read_tokens
                + self.output_tokens)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fresh_input_tokens"] = self.fresh_input_tokens
        d["cache_hit_ratio"] = self.cache_hit_ratio
        d["quota_tokens"] = self.quota_tokens()
        return d


class UsageTracker:
    """Thread-safe per-model token totals. One process-wide instance: :data:`USAGE`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_model: dict[str, ModelUsage] = {}

    def record(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: Optional[int] = None,
    ) -> None:
        """Add one completed call. ``cache_read_tokens=None`` = not reported."""
        model = model or "unknown"
        with self._lock:
            u = self._by_model.setdefault(model, ModelUsage())
            u.calls += 1
            u.input_tokens += int(input_tokens or 0)
            u.output_tokens += int(output_tokens or 0)
            if cache_read_tokens is not None:
                u.calls_with_cache_info += 1
                u.cache_read_tokens += int(cache_read_tokens or 0)
        _append_log(model, input_tokens, output_tokens, cache_read_tokens)

    def snapshot(self) -> dict[str, ModelUsage]:
        """A copy of the per-model totals."""
        with self._lock:
            return {m: ModelUsage(**asdict(u)) for m, u in self._by_model.items()}

    def total(self) -> ModelUsage:
        """All models summed."""
        t = ModelUsage()
        for u in self.snapshot().values():
            t.calls += u.calls
            t.input_tokens += u.input_tokens
            t.output_tokens += u.output_tokens
            t.cache_read_tokens += u.cache_read_tokens
            t.calls_with_cache_info += u.calls_with_cache_info
        return t

    def reset(self) -> None:
        with self._lock:
            self._by_model.clear()


#: The process-wide tracker every ChatKIT call records into.
USAGE = UsageTracker()


def _append_log(model, input_tokens, output_tokens, cache_read_tokens) -> None:
    path = os.environ.get(USAGE_LOG_ENV)
    if not path:
        return
    line = json.dumps({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "input_tokens": int(input_tokens or 0),
        "cache_read_tokens": cache_read_tokens,
        "output_tokens": int(output_tokens or 0),
        "pid": os.getpid(),
    })
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:  # accounting must never break a model call
        logger.warning("[ChatKIT] could not append usage to %s: %s", path, exc)


def record_usage(model: str, usage_metadata: Optional[Mapping[str, Any]]) -> bool:
    """Record a LangChain ``usage_metadata`` dict. Returns ``False`` if there was none.

    ``input_token_details.cache_read`` is what ``langchain-openai`` maps
    ``prompt_tokens_details.cached_tokens`` to; it is absent (not ``0``) when the
    endpoint did not report cache hits, and that distinction is kept.
    """
    if not usage_metadata:
        return False
    details = usage_metadata.get("input_token_details") or {}
    cache_read = details.get("cache_read") if isinstance(details, Mapping) else None
    USAGE.record(
        model,
        input_tokens=usage_metadata.get("input_tokens") or 0,
        output_tokens=usage_metadata.get("output_tokens") or 0,
        cache_read_tokens=cache_read,
    )
    return True


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def record_openai_usage(model: str, response: Any) -> bool:
    """Record the ``usage`` block of a raw OpenAI-SDK chat completion (object or dict)."""
    usage = _get(response, "usage")
    if usage is None:
        return False
    details = _get(usage, "prompt_tokens_details")
    USAGE.record(
        model or _get(response, "model") or "unknown",
        input_tokens=_get(usage, "prompt_tokens") or 0,
        output_tokens=_get(usage, "completion_tokens") or 0,
        cache_read_tokens=_get(details, "cached_tokens"),
    )
    return True


def usage_summary() -> dict[str, dict[str, Any]]:
    """Per-model totals plus ``"_total"``, as plain dicts (JSON-serialisable)."""
    out = {m: u.as_dict() for m, u in USAGE.snapshot().items()}
    out["_total"] = USAGE.total().as_dict()
    return out


def reset_usage() -> None:
    """Clear the process-wide totals (e.g. between benchmark cells)."""
    USAGE.reset()
