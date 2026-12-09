"""KIT quota 429s: recognise the window, wait out short ones, fail fast on long ones.

KIT enforces several quotas per API key, all reported as HTTP 429 with a message
that names the window and, usually, the time to reset. Texts seen so far:

* ``Requests-per-minute limit exceeded (60 req/min). Try again at 2026-12-03
  08:26 UTC (in 4s).``  (first seen 2026-12-03)
* ``Per-minute token quota exceeded: 608,386 / 600,000 free tokens used. Free
  tokens = fresh tokens + 10% of cached tokens``  (2026-11-20)
* an hourly token quota of 6M (noted 2026-11-22; its exact text is unverified)
* ``Daily request quota exceeded: 2,001 / 2,000 requests today. Quota resets at
  2026-12-03 00:00 UTC (in 34317s).``  (2026-11-10)
* ``Monthly token quota exceeded: 400,045,262 / 400,000,000 free tokens used. ...
  Quota resets at 2026-12-01 00:00 UTC (in 332573s).``  (2026-11-27)

Before this module all of them were plain "429 → transient" to
:mod:`chatkit.retry`, which treats them like a network blip: the stepped ladder
(2 s … 300 s) is far too slow for a per-minute limit that clears in seconds, and
pointless for a daily or monthly quota that clears in hours or days — there every
retry is one more refused request (KIT counts them: "2,003 / 2,000"), and a
benchmark question spent ~90 min retrying before it recorded an error answer.

Policy, applied by :class:`chatkit.retry.TransientRetry`:

* **reset within** ``max_quota_wait`` (default :data:`DEFAULT_MAX_QUOTA_WAIT` =
  900 s, env ``CHATKIT_MAX_QUOTA_WAIT``): sleep exactly until the reset (plus a
  1 s margin) and try again. Does not climb the shared backoff ladder — the
  endpoint is healthy, the key is just metered.
* **reset further away**, or a daily/monthly window with no reset time: give up
  at once and re-raise the ORIGINAL error (callers and ORCA's result files keep
  classifying it by its text), annotated with the window and reset time. A
  ``[ChatKIT] KIT quota exhausted`` warning is logged once per window and reset,
  a stable marker for log-watching tools such as ORCA's quota guard.
* **circuit breaker**: after a long-window exhaustion, further calls in the same
  process fail fast *without* contacting KIT until the stated reset time, so
  concurrent agents stop spending refused requests. :func:`clear_quota_block`
  lifts it early.

Raising ``CHATKIT_MAX_QUOTA_WAIT`` (e.g. to 90000 for an unattended batch
runner) makes a daily-quota hit wait until midnight UTC instead of failing.
Pure stdlib, part of chatkit's core surface.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from typing import Optional

__all__ = [
    "DEFAULT_MAX_QUOTA_WAIT",
    "MAX_QUOTA_WAIT_ENV",
    "KitQuota",
    "KitQuotaBlocked",
    "parse_kit_quota",
    "quota_from_exception",
    "max_quota_wait",
    "quota_block",
    "clear_quota_block",
]

logger = logging.getLogger("chatkit")

#: Longest quota reset (seconds) waited out inside a call; longer ones fail fast.
DEFAULT_MAX_QUOTA_WAIT = 900.0
MAX_QUOTA_WAIT_ENV = "CHATKIT_MAX_QUOTA_WAIT"
#: Added to every parsed reset so the retry lands after the window rolls over.
RESET_MARGIN = 1.0

_LONG_WINDOWS = frozenset({"day", "month"})

#: Wall clock used for reset deadlines (a module attribute so tests can fake it).
_wall = time.time

_IN_SECONDS_RE = re.compile(r"\(in\s+(\d+(?:\.\d+)?)\s*s\)", re.I)
_RESETS_AT_RE = re.compile(
    r"(?:resets at|try again at)\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?)\s*UTC", re.I)
_RPM_RE = re.compile(r"\(\s*(\d+)\s*req/min\s*\)", re.I)


@dataclass(frozen=True)
class KitQuota:
    """One parsed KIT quota error."""

    window: str            # "minute" | "hour" | "day" | "month" | "unknown"
    unit: str              # "requests" | "tokens" | "unknown"
    reset_in: Optional[float]   # seconds until reset, from "(in Ns)" or the timestamp
    resets_at: Optional[str]    # "YYYY-MM-DD HH:MM UTC" as KIT printed it
    message: str
    #: Wall-clock time (``time.time()`` scale) of the reset, fixed when the 429 was
    #: parsed. ``reset_in`` is relative to that moment and goes stale; this does not.
    reset_epoch: Optional[float] = None

    @property
    def is_long(self) -> bool:
        return self.window in _LONG_WINDOWS

    def remaining(self, now: Optional[float] = None) -> Optional[float]:
        """Seconds from ``now`` (default: the wall clock) until the reset."""
        if self.reset_epoch is None:
            return self.reset_in
        return max(self.reset_epoch - (_wall() if now is None else now), 0.0)


class KitQuotaBlocked(RuntimeError):
    """Raised instead of calling KIT while a known long-window exhaustion is in force.

    The message keeps KIT's own words ("quota exceeded", "429") so text-based
    classifiers downstream still treat it as a rate limit.
    """

    def __init__(self, quota: KitQuota):
        self.quota = quota
        super().__init__(
            f"Error code: 429 - KIT {quota.window} {quota.unit} quota exceeded "
            f"(blocked locally by chatkit until {quota.resets_at or 'reset'}): "
            f"{quota.message}")


def _window(m: str) -> tuple[str, str]:
    if "per-minute" in m or "req/min" in m or "per minute" in m:
        unit = "requests" if ("request" in m or "req/min" in m) else "tokens"
        return "minute", unit
    if "hourly" in m or "per-hour" in m or "per hour" in m:
        return "hour", "requests" if "request" in m else "tokens"
    if "daily" in m or "today" in m:
        return "day", "requests" if "request" in m else "tokens"
    if "monthly" in m:
        return "month", "tokens" if "token" in m else "requests"
    return "unknown", "unknown"


def parse_kit_quota(text: object, now: Optional[float] = None) -> Optional[KitQuota]:
    """Parse a KIT quota/limit message; ``None`` if ``text`` is not one."""
    s = str(text or "")
    m = s.lower()
    if not (("quota" in m or "limit" in m) and "exceeded" in m):
        return None
    if now is None:
        now = _wall()
    window, unit = _window(m)
    reset_in: Optional[float] = None
    found = _IN_SECONDS_RE.search(s)
    if found:
        reset_in = float(found.group(1))
    at = _RESETS_AT_RE.search(s)
    resets_at = f"{at.group(1)} UTC" if at else None
    if reset_in is None and at:
        fmt = "%Y-%m-%d %H:%M:%S" if at.group(1).count(":") == 2 else "%Y-%m-%d %H:%M"
        try:
            ts = dt.datetime.strptime(at.group(1), fmt).replace(tzinfo=dt.timezone.utc).timestamp()
            reset_in = max(ts - now, 0.0)
        except ValueError:
            pass
    if reset_in is None and window == "minute":
        reset_in = 60.0 - (now % 60.0)
    reset_epoch = now + reset_in if reset_in is not None else None
    return KitQuota(window, unit, reset_in, resets_at, s.strip()[:500], reset_epoch)


def quota_from_exception(exc: BaseException) -> Optional[KitQuota]:
    """The KIT quota behind ``exc`` (or anything in its cause/context chain).

    For :class:`KitQuotaBlocked` the stored quota is returned with ``reset_in``
    recomputed from its fixed ``reset_epoch``: the blocked call's text still
    carries KIT's original "(in Ns)", and treating that as fresh re-armed the
    breaker for another full N seconds on every blocked call (1.4.0 bug: an
    ORCA API calling every 5 min stayed blocked for days after the daily reset).
    """
    seen = 0
    cur: Optional[BaseException] = exc
    while cur is not None and seen < 10:
        if isinstance(cur, KitQuotaBlocked):
            return replace(cur.quota, reset_in=cur.quota.remaining())
        q = parse_kit_quota(cur)
        if q is not None:
            return q
        seen += 1
        cur = cur.__cause__ or cur.__context__
    return None


def max_quota_wait() -> float:
    """``CHATKIT_MAX_QUOTA_WAIT`` in seconds, else :data:`DEFAULT_MAX_QUOTA_WAIT`."""
    raw = os.environ.get(MAX_QUOTA_WAIT_ENV)
    if raw:
        try:
            return max(float(raw), 0.0)
        except ValueError:
            logger.warning("[ChatKIT] ignoring non-numeric %s=%r", MAX_QUOTA_WAIT_ENV, raw)
    return DEFAULT_MAX_QUOTA_WAIT


# --- process-wide circuit breaker for long-window exhaustion ------------------
_lock = threading.Lock()
_blocked: Optional[tuple[float, KitQuota]] = None  # (wall-clock deadline, quota)
_announced: set[tuple[str, Optional[str]]] = set()


def note_exhausted(quota: KitQuota) -> None:
    """Record a quota that will not be waited out; log the marker once per window/reset."""
    global _blocked
    key = (quota.window, quota.resets_at)
    with _lock:
        if quota.is_long and quota.reset_in:
            # The deadline is the reset's fixed wall-clock time, never "now + reset_in":
            # noting the same quota again (e.g. from a blocked call) cannot extend it.
            deadline = quota.reset_epoch if quota.reset_epoch is not None else _wall() + quota.reset_in
            if _blocked is None or _blocked[0] != deadline:
                _blocked = (deadline, quota)
        first = key not in _announced
        _announced.add(key)
    if first:
        logger.warning(
            "[ChatKIT] KIT quota exhausted: window=%s unit=%s resets_at=%s (in %ss) — "
            "failing fast instead of retrying. %s",
            quota.window, quota.unit, quota.resets_at or "?",
            int(quota.reset_in) if quota.reset_in is not None else "?", quota.message[:200])


def quota_block() -> Optional[KitQuota]:
    """The long-window exhaustion currently in force in this process, if any."""
    global _blocked
    with _lock:
        if _blocked is None:
            return None
        deadline, quota = _blocked
        if _wall() >= deadline:
            _blocked = None
            return None
        return quota


def check_quota_block() -> None:
    """Raise :class:`KitQuotaBlocked` while a long-window exhaustion is in force."""
    q = quota_block()
    if q is not None:
        raise KitQuotaBlocked(q)


def clear_quota_block() -> None:
    """Lift the circuit breaker (e.g. after switching to another key)."""
    global _blocked
    with _lock:
        _blocked = None
