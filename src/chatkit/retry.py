"""Provider-agnostic transient-error retry with stepped, self-resetting backoff.

One implementation shared by every surface (raw OpenAI SDK via :mod:`chatkit.raw`,
the LangChain ``ChatKIT`` model, and any caller's own retry loop) so the resilience
behaviour is identical everywhere. Pure stdlib — no ``openai``, ``httpx``, or
``langchain`` import — so it is part of chatkit's core (always-installed) surface.
:func:`is_transient_error` therefore classifies by duck-typing: HTTP status by
attribute or message prefix, exception types by class NAME across the MRO, phrases
last. :func:`is_transient_message` applies the same rules to a bare error string,
for consumers that read errors back from result files instead of catching them.

:meth:`TransientRetry.run` and its async twin :meth:`TransientRetry.arun` share one
instance's backoff level, so a model driven through both sync and async LangChain
entry points ramps and resets as a single endpoint-wide view. ``arun`` sleeps with
:func:`asyncio.sleep`; never call ``run`` from a coroutine — its :func:`time.sleep`
blocks the whole event loop, which on a 300 s step stalls every other in-flight agent.

The backoff level lives on the :class:`TransientRetry` instance: it climbs one step
per outage WAVE (not per failing caller) and resets to 0 on the first success. An
attempt remembers the level it started at, waits that step, and raises the shared
level to just past it — so eight concurrent callers hitting one endpoint blip all
wait 2 s and leave the level at 1, while one caller failing eight times in a row
still walks 2, 5, 10, … up the ladder across calls. Shared instances also jitter
each wait (see ``SHARED_RETRY``) so a herd that failed together does not wake
together and re-hit the endpoint in lockstep.

Two budgets bound a single call: ``max_attempts`` overall, and the much smaller
``max_timeout_attempts`` for timeout-classified failures — every timed-out attempt
burns the full client timeout (600 s against KIT), where a refused connection fails
in milliseconds, so a request that times out three times is slow, not flaky.
``max_elapsed`` optionally caps the whole call by wall clock.
"""

from __future__ import annotations

import asyncio
import random
import re
import time
from typing import Awaitable, Callable, Optional, Sequence, TypeVar

from .quota import (
    RESET_MARGIN,
    check_quota_block,
    max_quota_wait as _env_max_quota_wait,
    note_exhausted,
    quota_from_exception,
)

T = TypeVar("T")

# Phrases marking a gateway/upstream CONNECTION failure. KIT fronts its models with
# Open WebUI, which wraps an upstream blip in an error BODY under a non-5xx status
# ("Error code: 400 - {'detail': 'Open WebUI: Server Connection Error'}") instead of
# a clean 5xx, so the OpenAI SDK's built-in retries miss it — the reason this layer
# exists. These phrases are what makes an otherwise-deterministic 4xx retryable.
_GATEWAY_MARKERS: tuple[str, ...] = (
    "server connection error", "open webui", "apiconnectionerror", "connection error",
    "connection reset", "connection aborted", "connection refused", "remote end closed",
    "peer closed connection", "response payload is not completed",
    "incomplete chunked read", "server disconnected", "upstream connect error",
    "upstream request timeout", "upstream", "bad gateway", "gateway timeout",
    "service unavailable", "temporarily unavailable",
    # KIT's load-balanced Azure pool intermittently answers 400 "Key based
    # authentication is disabled for this resource" from one backend while the rest
    # of the pool serves the same request: a config blip upstream, not a dead token.
    "authentication is disabled for this resource",
)
# Phrases marking a RETRYABLE provider hiccup, checked when neither an HTTP status nor
# the exception type settles it. Phrases only — bare status numbers live in
# _TRANSIENT_STATUS_RE, which matches them as whole tokens ("150000" is not a 500).
TRANSIENT_MARKERS: tuple[str, ...] = _GATEWAY_MARKERS + (
    "timeout", "timed out", "read timed out", "internal server error", "server error",
    "overloaded", "rate limit", "too many requests", "network error", "broken pipe",
)
# Phrases marking a DETERMINISTIC failure — retrying is futile, re-raise at once.
# Kept narrow on purpose: a bare "authentication" over-matches KIT's transient
# backend-config 400 above, which would abandon a recoverable request.
NON_TRANSIENT_MARKERS: tuple[str, ...] = (
    "invalid api key", "invalid_api_key", "unauthorized", "permission",
    "authentication failed", "token is invalid", "session has expired",
)
# Status numbers as whole tokens, for messages that carry no parseable status prefix.
_TRANSIENT_STATUS_RE = re.compile(r"\b(?:408|425|429|50[0234])\b")
_NON_TRANSIENT_STATUS_RE = re.compile(r"\b(?:401|403)\b")
# The status prefix the OpenAI SDK puts on every APIStatusError message.
_STATUS_PREFIX_RE = re.compile(r"\berror code:\s*(\d{3})\b")

# Exception class names, matched across the MRO by NAME so this module keeps its
# stdlib-only import surface (openai wraps httpx; neither may be imported here).
# httpx note: the transient base is NetworkError (Connect/Read/Write/CloseError) plus
# TimeoutException and RemoteProtocolError — NOT their shared TransportError parent,
# which also covers LocalProtocolError and UnsupportedProtocol (our bug, not theirs).
_TRANSIENT_EXC_NAMES = frozenset({
    # openai
    "apiconnectionerror", "apitimeouterror", "internalservererror", "ratelimiterror",
    # httpx
    "networkerror", "connecterror", "readerror", "writeerror", "closeerror",
    "remoteprotocolerror", "proxyerror", "timeoutexception", "connecttimeout",
    "readtimeout", "writetimeout", "pooltimeout",
    # aiohttp
    "clientpayloaderror", "serverdisconnectederror", "clientconnectionerror",
    "clientconnectorerror", "clientoserror", "servertimeouterror",
    # builtins / asyncio (ConnectionError covers reset/aborted/refused/broken pipe;
    # asyncio.TimeoutError is named TimeoutError on every supported Python)
    "connectionerror", "timeouterror",
})
_NON_TRANSIENT_EXC_NAMES = frozenset({"authenticationerror", "permissiondeniederror"})

# Timeout is a SUBSET of transient, singled out because it is the expensive kind:
# each timed-out attempt costs the full client timeout (600 s downstream) while a
# refused connection fails in milliseconds. Same three signals as the classifier
# above — type names across the MRO, then status, then phrase — so there is only one
# matcher to keep current. 504 is KIT's gateway reporting its own 600 s limit; 408 is
# the client-side/request-timeout status.
_TIMEOUT_EXC_NAMES = frozenset({
    # openai
    "apitimeouterror",
    # httpx
    "timeoutexception", "connecttimeout", "readtimeout", "writetimeout", "pooltimeout",
    # aiohttp
    "servertimeouterror", "sockettimeouterror",
    # builtins / asyncio (asyncio.TimeoutError is TimeoutError on every supported
    # Python; socket.timeout is an alias of OSError-derived TimeoutError too)
    "timeouterror",
})
_TIMEOUT_STATUSES = frozenset({408, 504})
_TIMEOUT_MARKERS: tuple[str, ...] = ("timed out", "timeout")

_NOT_DECIDED = object()  # _decide_quota: "not a quota case I settle, carry on"

_MAX_CHAIN = 10  # exception-chain links inspected; guards pathological wrapping

DEFAULT_BACKOFF_STEPS: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0)
DEFAULT_MAX_ATTEMPTS = 10
# Timeout-classified failures allowed per call, counted within max_attempts. Three
# because ORCA's evidence (ADR-035) is that a workload which times out keeps timing
# out: 30/30 questions timed out and three full retry rounds produced zero data in
# ~11 h. At timeout=600 s, ten timeout attempts is ~115 min for one call; three is 30.
DEFAULT_MAX_TIMEOUT_ATTEMPTS = 3
# KIT quota 429s whose reset is close are waited out exactly (see chatkit.quota);
# this caps how many such waits one call may take, so a key pinned at its
# per-minute limit cannot keep a call alive forever.
DEFAULT_MAX_QUOTA_WAITS = 20
# Jitter fraction for the process-wide SHARED_RETRY: waits are scaled by
# U[0.75, 1.25] so concurrent callers that failed in the same wave do not wake in
# lockstep and re-herd onto the recovering endpoint.
SHARED_RETRY_JITTER = 0.25


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """``exc`` plus its ``__cause__``/``__context__`` ancestors — bounded, cycle-safe.

    The OpenAI SDK wraps httpx transport errors, so the decisive signal is often one
    or two links down rather than on the exception the caller catches.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and len(chain) < _MAX_CHAIN and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    return chain


def _status_from_text(m: str) -> Optional[int]:
    """HTTP status from an SDK ``Error code: NNN`` message prefix, if present."""
    hit = _STATUS_PREFIX_RE.search(m)
    return int(hit.group(1)) if hit else None


def _status_code(exc: BaseException) -> Optional[int]:
    """HTTP status carried by ``exc``: by duck-typing first, then by message."""
    for candidate in (
        getattr(exc, "status_code", None),          # openai.APIStatusError, most SDKs
        getattr(getattr(exc, "response", None), "status_code", None),  # httpx response
        getattr(exc, "status", None),               # aiohttp.ClientResponseError
    ):
        if isinstance(candidate, int) and 100 <= candidate <= 599:
            return candidate
    return _status_from_text(str(exc).lower())


def _classify_status(status: int, m: str) -> Optional[bool]:
    """Verdict from an HTTP status, or None when the status decides nothing."""
    if status in (401, 403):
        return False
    if status in (408, 425, 429) or 500 <= status <= 599:
        return True
    if 400 <= status <= 499:
        # Every other 4xx is deterministic — a context overflow, an unknown model, a
        # malformed tool-call sequence — and retrying it burns the whole backoff
        # ladder. The one exception is a gateway that put an upstream connection
        # failure in the body of a 4xx, which is KIT's characteristic hiccup.
        return any(s in m for s in _GATEWAY_MARKERS)
    return None  # 1xx/2xx/3xx: no verdict, let the phrase markers speak


def _classify_type(exc: BaseException) -> Optional[bool]:
    """Verdict from the exception's class names, or None when no name is known."""
    names = {base.__name__.lower() for base in type(exc).__mro__}
    if names & _NON_TRANSIENT_EXC_NAMES:
        return False
    if names & _TRANSIENT_EXC_NAMES:
        return True
    return None


def _classify_message(m: str) -> Optional[bool]:
    """Verdict from phrase/status-token markers in a lowercased message, or None."""
    if any(s in m for s in NON_TRANSIENT_MARKERS) or _NON_TRANSIENT_STATUS_RE.search(m):
        return False
    if any(s in m for s in TRANSIENT_MARKERS) or _TRANSIENT_STATUS_RE.search(m):
        return True
    return None


def is_transient_error(exc: BaseException) -> bool:
    """True for provider hiccups worth retrying, False for deterministic failures.

    Walks the exception chain and takes the first decisive verdict from three layers:

    1. **HTTP status**, when one is known (attribute, ``response.status_code``, or the
       SDK's ``Error code: NNN`` prefix): 401/403 never retry; 408/425/429 and 5xx
       always do; any other 4xx only with a gateway/upstream connection phrase in the
       body, so ``400 ... maximum context length is 150000 tokens`` stays fatal.
    2. **Exception type**, matched by class name across the MRO (no imports).
    3. **Message markers**, with status numbers matched as whole tokens — a request id
       like ``a401f`` is not a 401.

    Auth/permission still wins over a transient-looking token in the same message.
    """
    for link in _exception_chain(exc):
        m = str(link).lower()
        status = _status_code(link)
        if status is not None:
            verdict = _classify_status(status, m)
            if verdict is not None:
                return verdict
        verdict = _classify_type(link)
        if verdict is None:
            verdict = _classify_message(m)
        if verdict is not None:
            return verdict
    return False


def _looks_like_timeout(exc: BaseException) -> bool:
    """Timeout verdict for ONE exception: type name, then status, then phrase."""
    if {base.__name__.lower() for base in type(exc).__mro__} & _TIMEOUT_EXC_NAMES:
        return True
    if _status_code(exc) in _TIMEOUT_STATUSES:
        return True
    m = str(exc).lower()
    return any(s in m for s in _TIMEOUT_MARKERS)


def is_timeout_error(exc: BaseException) -> bool:
    """True when ``exc`` — or anything in its chain — is a request TIMEOUT.

    Reuses :func:`is_transient_error`'s machinery (:func:`_exception_chain`,
    :func:`_status_code`) rather than adding a second ad-hoc matcher, and recognises
    the same three kinds of signal: timeout exception TYPES by class name across the
    MRO (``openai.APITimeoutError``, the httpx ``TimeoutException`` family, builtin
    ``TimeoutError``/``asyncio.TimeoutError``, aiohttp ``ServerTimeoutError``),
    statuses 408 and 504, and the phrases ``"timed out"``/``"timeout"``.

    Unlike the transient classifier this is one-sided — there is no "definitely not a
    timeout" signal — so ANY link that looks like a timeout decides it. That is
    deliberate: KIT's gateway reports an upstream timeout inside a non-5xx body, and
    the OpenAI SDK wraps httpx's ``ReadTimeout`` one or two links down.

    Used by :class:`TransientRetry` to spend the separate ``max_timeout_attempts``
    budget, and only for failures the transient classifier already accepted.
    """
    return any(_looks_like_timeout(link) for link in _exception_chain(exc))


def is_transient_message(text: str) -> bool:
    """String-level twin of :func:`is_transient_error`, for callers without the object.

    Consumers that classify errors read back from logs or result files (ORCA's
    benchmark driver reads an ``error`` field out of a batch result JSON) have a
    message, not a live exception. Same status and phrase rules; only the
    exception-type layer is unavailable, so the phrase markers carry those cases.
    """
    m = str(text).lower()
    status = _status_from_text(m)
    if status is not None:
        verdict = _classify_status(status, m)
        if verdict is not None:
            return verdict
    return _classify_message(m) is True


def _note(exc: BaseException, text: str) -> None:
    """Record WHY the retry gave up, on the exception itself, without wrapping it.

    What the retry re-raises must stay the ORIGINAL error: callers dispatch on its
    type and :func:`is_transient_error` re-classifies it downstream (ORCA reads the
    message back out of result JSON), so wrapping it in a RetryError would break
    both. ``add_note`` is the least invasive carrier — it changes neither type nor
    message, prints under the traceback, and is readable as ``exc.__notes__``. It
    landed in 3.11 and the package supports >=3.10, hence the ``getattr`` guard; on
    3.10 the reason is simply absent, which nothing depends on. An ``on_giveup``
    hook was the alternative, but it would have to be threaded through every caller
    (``create_with_retry``, ChatKIT's four transport methods) to be seen at all.
    """
    add_note = getattr(exc, "add_note", None)
    if add_note is not None:
        add_note(text)


class _CallState:
    """Per-call counters for one :meth:`TransientRetry.run`/:meth:`arun` invocation.

    Deliberately NOT on the instance: attempt and timeout budgets are per call, while
    ``level`` is shared endpoint-wide state — the distinction the concurrency fix
    turns on.
    """

    __slots__ = ("attempts", "timeouts", "quota_waits", "started")

    def __init__(self, started: Optional[float]):
        self.attempts = 0
        self.timeouts = 0
        self.quota_waits = 0
        self.started = started  # monotonic stamp, only taken when max_elapsed is set


class TransientRetry:
    """Stepped-backoff retry wrapper with a persistent, self-resetting level.

    Provider-agnostic: :meth:`run` wraps any zero-arg callable performing one attempt.

    Args:
        steps: backoff ladder, in seconds; the last step repeats once reached.
        max_attempts: total attempts allowed per call.
        is_transient: predicate deciding whether a failure is worth retrying.
        sleep / asleep: injected clocks (``None`` resolves ``time.sleep`` /
            ``asyncio.sleep`` at call time, so monkeypatching still works).
        jitter: fraction of multiplicative jitter, e.g. ``0.25`` scales each wait by
            ``U[0.75, 1.25]``. Defaults to ``0.0`` — exact, reproducible waits for
            explicit instances and tests; the process-wide :data:`SHARED_RETRY`,
            which is the instance concurrent callers actually share, sets it.
        rng: zero-arg source of floats in ``[0, 1)`` for the jitter (``random.random``).
        max_timeout_attempts: timeout-classified failures allowed per call, counted
            within ``max_attempts``. Its own, smaller budget because a timeout costs
            the full client timeout per attempt where a refused connection costs
            milliseconds; see :data:`DEFAULT_MAX_TIMEOUT_ATTEMPTS`.
        is_timeout: predicate splitting timeouts out of the transient failures. Its
            own injectable hook rather than something derived from ``is_transient``:
            a custom ``is_transient`` keeps full control of WHETHER to retry, and
            timeout budgeting keeps working underneath it unchanged (a custom
            predicate that accepts timeouts still spends this budget). Pass
            ``is_timeout=lambda exc: False`` to opt out of the timeout budget
            entirely and let ``max_attempts`` govern alone.
        max_elapsed: optional wall-clock budget for the whole call, in seconds. When
            the NEXT sleep would push past it, the last error is re-raised instead.
        monotonic: injected clock for ``max_elapsed`` (``time.monotonic``).
        quota_aware: handle KIT quota 429s by their window (:mod:`chatkit.quota`):
            wait out a reset within ``max_quota_wait`` exactly, fail fast on longer
            ones (daily/monthly), and refuse to call while a known long-window
            exhaustion is in force. ``False`` treats them as plain transients.
        max_quota_wait: longest quota reset, in seconds, waited out inside one call.
            ``None`` reads ``CHATKIT_MAX_QUOTA_WAIT`` at call time (default 900 s).
        max_quota_waits: quota waits allowed per call, NOT counted in
            ``max_attempts`` (a per-minute wait is not a failure of the endpoint).
    """

    def __init__(
        self,
        steps: Sequence[float] = DEFAULT_BACKOFF_STEPS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        is_transient: Callable[[BaseException], bool] = is_transient_error,
        sleep: Optional[Callable[[float], None]] = None,
        asleep: Optional[Callable[[float], Awaitable[None]]] = None,
        jitter: float = 0.0,
        rng: Optional[Callable[[], float]] = None,
        max_timeout_attempts: int = DEFAULT_MAX_TIMEOUT_ATTEMPTS,
        is_timeout: Callable[[BaseException], bool] = is_timeout_error,
        max_elapsed: Optional[float] = None,
        monotonic: Optional[Callable[[], float]] = None,
        quota_aware: bool = True,
        max_quota_wait: Optional[float] = None,
        max_quota_waits: int = DEFAULT_MAX_QUOTA_WAITS,
    ):
        self.quota_aware = quota_aware
        self.max_quota_wait = max_quota_wait
        self.max_quota_waits = max_quota_waits
        self.steps = tuple(steps)
        self.max_attempts = max_attempts
        self.max_timeout_attempts = max_timeout_attempts
        self.max_elapsed = max_elapsed
        self.jitter = jitter
        self._is_transient = is_transient
        self._is_timeout = is_timeout
        # Resolve time.sleep lazily at call time (None) so tests can monkeypatch it;
        # pass an explicit callable to inject a fake clock. Same for rng/monotonic.
        self._sleep = sleep
        self._asleep = asleep
        self._rng = rng
        self._monotonic = monotonic
        self.level = 0  # persists across run()/arun() calls; resets on any success

    # --- shared decision machinery (run/arun must never drift) ---------------

    def _jittered(self, wait: float) -> float:
        """``wait`` scaled by ``U[1-jitter, 1+jitter]``; exactly ``wait`` when jitter is 0."""
        if not self.jitter:
            return wait
        rng = self._rng or random.random
        return wait * (1.0 + self.jitter * (2.0 * rng() - 1.0))

    def _new_state(self) -> _CallState:
        if self.max_elapsed is None:
            return _CallState(None)
        return _CallState((self._monotonic or time.monotonic)())

    def _decide(
        self, exc: BaseException, state: _CallState, start_level: int
    ) -> Optional[float]:
        """The whole retry decision for one failure: seconds to sleep, or None to stop.

        The single source of truth for :meth:`run` and :meth:`arun`, which differ only
        in how they call ``fn`` and how they sleep. Mutates ``state`` (per call) and
        ``self.level`` (shared). ``None`` means the caller re-raises the original
        exception — annotated with the reason via :func:`_note`. In order:

        1. not transient -> give up, and leave the ramp alone: a deterministic failure
           says nothing about the endpoint's health.
        2. timeout budget, then overall attempt budget.
        3. the wait for THIS attempt's wave, jittered; then the wall-clock budget,
           checked against the sleep we are about to take.
        4. only once we have committed to sleeping, raise the shared level to just
           past the level this attempt STARTED at. ``max`` rather than ``+= 1``:
           every caller failing in one outage wave observes the same outage, so the
           wave costs one step, not one step per caller. Escalating only when we
           actually back off also keeps a give-up from stealing a rung, which is what
           makes consecutive single-caller calls walk 2, 5, 10, … exactly as before.
        """
        if self.quota_aware:
            quota = quota_from_exception(exc)
            if quota is not None:
                verdict = self._decide_quota(exc, quota, state)
                if verdict is not _NOT_DECIDED:
                    return verdict
        state.attempts += 1
        if not self._is_transient(exc):
            return None
        if self._is_timeout(exc):
            state.timeouts += 1
            if state.timeouts >= self.max_timeout_attempts:
                _note(
                    exc,
                    f"chatkit.TransientRetry gave up: {state.timeouts} timed-out "
                    f"attempt(s) of max_timeout_attempts={self.max_timeout_attempts} "
                    f"(attempt {state.attempts}). A request that times out repeatedly "
                    f"is slow, not flaky — retrying it burns the full client timeout "
                    f"each time.",
                )
                return None
        if state.attempts >= self.max_attempts:
            _note(
                exc,
                f"chatkit.TransientRetry gave up after {state.attempts} attempt(s) "
                f"(max_attempts={self.max_attempts}).",
            )
            return None
        wait = self._jittered(self.steps[min(start_level, len(self.steps) - 1)])
        if state.started is not None and self.max_elapsed is not None:
            elapsed = (self._monotonic or time.monotonic)() - state.started
            if elapsed + wait > self.max_elapsed:
                _note(
                    exc,
                    f"chatkit.TransientRetry gave up after {elapsed:.1f}s and "
                    f"{state.attempts} attempt(s): the next backoff ({wait:.1f}s) "
                    f"would exceed max_elapsed={self.max_elapsed}s.",
                )
                return None
        self.level = max(self.level, start_level + 1)
        return wait

    def _decide_quota(self, exc: BaseException, quota, state: _CallState):
        """Quota branch of :meth:`_decide`: a wait, ``None`` (give up) or _NOT_DECIDED.

        A quota wait is the exact time to reset, never climbs the shared ladder
        (the endpoint is healthy, the key is metered) and does not spend
        ``max_attempts``. Anything not waited out is final for this call.
        """
        limit = self.max_quota_wait
        if limit is None:
            limit = _env_max_quota_wait()
        if quota.reset_in is None and not quota.is_long:
            return _NOT_DECIDED  # unknown window, no reset time: ordinary transient
        if quota.reset_in is not None and quota.reset_in <= limit:
            if state.quota_waits >= self.max_quota_waits:
                _note(exc, f"chatkit.TransientRetry gave up: {state.quota_waits} KIT "
                           f"quota wait(s) of max_quota_waits={self.max_quota_waits}.")
                return None
            wait = quota.reset_in + RESET_MARGIN
            if state.started is not None and self.max_elapsed is not None:
                elapsed = (self._monotonic or time.monotonic)() - state.started
                if elapsed + wait > self.max_elapsed:
                    _note(exc, f"chatkit.TransientRetry gave up: waiting {wait:.0f}s for "
                               f"the KIT {quota.window} quota would exceed "
                               f"max_elapsed={self.max_elapsed}s.")
                    return None
            state.quota_waits += 1
            return wait
        note_exhausted(quota)
        _note(exc, f"chatkit: KIT {quota.window} {quota.unit} quota exhausted, resets "
                   f"{quota.resets_at or '?'} (in {quota.reset_in if quota.reset_in is not None else '?'}s); "
                   f"not retried (max_quota_wait={limit:.0f}s, env CHATKIT_MAX_QUOTA_WAIT).")
        return None

    def run(
        self,
        fn: Callable[[], T],
        on_retry: Optional[Callable[[BaseException, int, float], None]] = None,
    ) -> T:
        """Call ``fn`` with retry. ``on_retry(exc, attempt, wait)`` fires before each sleep."""
        sleep = self._sleep or time.sleep
        state = self._new_state()
        while True:
            start_level = self.level  # the wave this attempt belongs to
            try:
                if self.quota_aware:
                    check_quota_block()
                out = fn()
                self.level = 0  # endpoint alive: reset the ramp
                return out
            except Exception as exc:
                wait = self._decide(exc, state, start_level)
                if wait is None:
                    raise
                if on_retry is not None:
                    on_retry(exc, state.attempts, wait)
                sleep(wait)

    async def arun(
        self,
        fn: Callable[[], Awaitable[T]],
        on_retry: Optional[Callable[[BaseException, int, float], None]] = None,
    ) -> T:
        """Async twin of :meth:`run`: awaits ``fn()`` and sleeps with ``asyncio.sleep``.

        Shares ``self.level`` and :meth:`_decide` with :meth:`run`, so sync and async
        calls on one instance escalate and reset the same ramp under the same rules.
        ``on_retry(exc, attempt, wait)`` fires before each sleep.
        """
        sleep = self._asleep or asyncio.sleep
        state = self._new_state()
        while True:
            start_level = self.level  # the wave this attempt belongs to
            try:
                if self.quota_aware:
                    check_quota_block()
                out = await fn()
                self.level = 0  # endpoint alive: reset the ramp
                return out
            except Exception as exc:
                wait = self._decide(exc, state, start_level)
                if wait is None:
                    raise
                if on_retry is not None:
                    on_retry(exc, state.attempts, wait)
                await sleep(wait)


def create_with_retry(
    client,
    retry: Optional[TransientRetry] = None,
    on_retry: Optional[Callable[[BaseException, int, float], None]] = None,
    **create_kwargs,
):
    """``client.chat.completions.create(**kwargs)`` wrapped in stepped-backoff retry.

    Convenience for the raw OpenAI-SDK surface. Pass a shared :class:`TransientRetry`
    to keep the backoff level persistent across many calls.
    """
    retry = retry or TransientRetry()
    return retry.run(lambda: client.chat.completions.create(**create_kwargs), on_retry=on_retry)


# Process-wide default instance. KIT's characteristic failure is endpoint-wide (network
# drop, vLLM restart, "Open WebUI: Server Connection Error", per-user budget window),
# not per-model — so one shared ramp means the second caller to hit a dead endpoint
# waits the escalated interval instead of restarting the ladder at 2 s. The ramp
# advances once per outage WAVE, not once per caller in it. Any success on any caller
# resets it. This is the instance concurrent production callers share, so it is the
# one that needs jitter: without it the whole herd wakes on the same instant and
# re-hits the recovering endpoint together. Pass an explicit ``TransientRetry`` (whose
# jitter defaults to 0) to opt out of both the sharing and the randomness.
SHARED_RETRY = TransientRetry(jitter=SHARED_RETRY_JITTER)
