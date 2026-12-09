# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases are consumed as **git tags** (`uv add "chatkit @ git+https://github.com/yannicd03/ChatKIT.git@v1.4.0"`),
not from PyPI — see the note at the bottom of the README.

## [1.4.1] — 2026-12-09

### Fixed

- **The quota circuit breaker re-armed itself on every blocked call.** A call the
  breaker refused (`KitQuotaBlocked`) went through the retry decision as a fresh
  quota 429, with the stale "(in Ns)" from KIT's original message, so the breaker
  was set again for another full N seconds. Any process that keeps calling (ORCA's
  API checks something every 5 min) stayed blocked indefinitely after the daily
  reset — on 2026-12-06 it stalled an unattended run for three days until the API
  was restarted. The deadline is now the reset's fixed wall-clock time
  (`KitQuota.reset_epoch`, set when the 429 is parsed); noting the same quota again
  cannot move it, `quota_from_exception` reports a blocked quota's *remaining*
  time, and a blocked call within `max_quota_wait` of the reset waits it out
  instead of failing. New `KitQuota.remaining()`.

## [1.4.0] — 2026-12-04

### Behaviour changes — read before upgrading

- **KIT quota 429s are handled by their window** (`chatkit.quota`, used by
  `TransientRetry`, so both surfaces). Until now every quota 429 was a plain
  transient on the 2 s … 300 s ladder: too slow for a per-minute limit, and
  pointless for a daily or monthly quota, where every retry is one more refused
  request that KIT counts ("2,003 / 2,000") and a benchmark question spent ~90 min
  retrying before it recorded an error answer. Now:
  - a reset within `max_quota_wait` (default 900 s; env `CHATKIT_MAX_QUOTA_WAIT`,
    or `TransientRetry(max_quota_wait=...)`) is **waited out exactly** (reset + 1 s).
    This covers the per-minute request limit (60 req/min, first seen 2026-12-03)
    and the per-minute token quota (600k). Quota waits neither climb the shared
    backoff ladder nor spend `max_attempts`; `max_quota_waits` (20) bounds them.
  - a longer reset — the **daily** request quota and the **monthly** 400M-token
    quota — **fails fast**: the original error is re-raised with a note, and a
    `[ChatKIT] KIT quota exhausted: window=… resets_at=…` warning is logged once
    per window. A process-wide circuit breaker then raises `KitQuotaBlocked`
    (message keeps "429 … quota exceeded") without contacting KIT until the reset;
    `clear_quota_block()` lifts it.
  - Unattended batch runners that would rather sleep through a daily reset can set
    `CHATKIT_MAX_QUOTA_WAIT=90000`. `TransientRetry(quota_aware=False)` restores
    the old treatment.

### Added

- **Token usage and prompt-cache accounting** (`chatkit.usage`). Every completed
  call on both surfaces is recorded per model: input, output and cached input
  tokens, plus a quota-weighted cost (`fresh + 0.1 × cached + output`, KIT counts
  prompt-cache hits at 10%). `usage_summary()` / `reset_usage()`, and an opt-in
  JSONL log via `CHATKIT_USAGE_LOG`. Motivation: KIT's monthly 400M-token quota
  ran out on 2026-11-27, and no consumer could see what its calls cost.

### Changed

- **`ChatKIT` now requests streamed usage (`stream_usage=True`) by default.**
  `ChatOpenAI` enables it only for api.openai.com, so streamed calls against KIT
  (ChatKIT's default mode) returned no `usage_metadata` at all. Requests now carry
  `stream_options={"include_usage": true}`. Pass `stream_usage=False` to opt out.
  Verified live on 2026-12-04: KIT accepts `stream_options` and reports
  `prompt_tokens_details.cached_tokens`. Cache hits depend on which backend
  serves the request: of three identical-prefix calls, one read 3,840 of 4,024
  prompt tokens from cache and two read none.

## [1.3.1] — 2026-11-27

### Fixed

- The reachability preflight no longer asks *"are you connected to the KIT
  VPN?"* when the KIT host does not answer. The KIT endpoint is public and needs
  no VPN, only the API key (verified 2026-11-27 over IPv4 and IPv6 from outside
  the KIT network). The error now names the host and the underlying error and,
  for KIT's own host, says that no VPN is needed. README and comments no longer
  say the VPN is required. `KIT_VPN_HOST` keeps its name for compatibility.

## [1.3.0] — 2026-09-20

### Behaviour changes — read before upgrading

These change what existing code does. Nothing below is opt-in.

- **`invoke()` / `ainvoke()` now get whole-call retry; `.stream()` / `.astream()`
  do not.** Retry coverage is chosen by entry point (`ChatKIT._should_stream`):
  a buffered caller is routed to `_generate`/`_agenerate`, which owns the entire
  call and can safely re-run it, so a failure *mid-answer* — the "peer closed
  connection … incomplete chunked read" shape — is retried. `.stream()`,
  `.astream()` and live token consumers (LangGraph `stream_mode="messages"`,
  `astream_events`) keep **open-only** retry: everything up to the first chunk
  is retried and mid-stream failures propagate, because re-running a
  partly-delivered response would duplicate tokens the caller already has.

  **Consequence for downstream applications.** An application that runs its
  graph with `stream_mode="messages"` for *every* call — including batch or
  benchmark runs that collect the final state and throw the tokens away — gets
  **no whole-call retry on any of those calls**. Requesting token streaming is
  how ChatKIT is told someone is watching the tokens; it cannot tell that
  nobody is. Ask for `"updates"` (or any non-token mode) wherever the tokens are
  not actually consumed.

  A second consequence: on the `invoke()`/`ainvoke()` path a plain
  `BaseCallbackHandler.on_llm_new_token` **no longer fires per token**. The
  buffered path folds the stream inside `ChatKIT._generate`, and
  `BaseChatModel._generate_with_cache` only emits per-token callbacks on the
  branch that iterates `_stream` itself. `.stream()`/`.astream()` still deliver
  the tokens, and so do handlers LangGraph attaches for `stream_mode="messages"`
  / `astream_events` (they are `_StreamingCallbackHandler`s, which keep the call
  on the streaming route).

- **A call that keeps timing out is abandoned after 3 attempts, not 10.**
  Timeout-classified failures spend their own, much smaller budget
  (`max_timeout_attempts`, default `DEFAULT_MAX_TIMEOUT_ATTEMPTS = 3`) counted
  within `max_attempts`, because every timed-out attempt burns the full client
  timeout while a refused connection fails in milliseconds. At `timeout=600`
  and the default ladder, an always-timing-out call used to occupy a worker for
  10 × 600 s plus 917 s of backoff (~115 min); it now gives up after 3 × 600 s
  plus 7 s (~30 min). Pass `is_timeout=lambda exc: False` to opt out and let
  `max_attempts` govern alone.

- **Construction now fails loudly when no KIT key is available.** `ChatKIT(...)`
  and `get_kit_model(...)` resolve the key as *explicit argument > `KIT_API_KEY`
  > `KeyError`*, at construction time. `OPENAI_API_KEY`, `OPENAI_API_BASE` and
  `OPENAI_BASE_URL` are never read, and a bare `ChatKIT(model=...)` targets the
  KIT base URL instead of `api.openai.com`. Code that relied on the inherited
  `ChatOpenAI` environment fallbacks now raises instead of silently talking to
  the wrong endpoint with the wrong credential.

- **Default timeouts raised to 600 s on both surfaces** — the LangChain surface
  from 120 s (`get_kit_model(timeout=...)`), the raw surface's `read` budget
  from 60 s (`kit_client()`). 600 s is where KIT's own gateway gives up (it
  answers 504 there), so a larger value buys nothing; the old values cut off
  legitimate long completions. A call that used to fail fast may now occupy a
  worker for up to ten minutes — pass an explicit `timeout=` where that matters.

- **`DEFAULT_KIT_MODEL` is now `kit.deepseek-v4-flash`.** The previous default,
  `kit.qwen3.5-397b-A17b`, was retired from the KIT catalog, so every
  `kit_chat_create()` without an explicit `model=` failed with "Model not
  found". Set `KIT_DEFAULT_MODEL` to pin a different one without waiting for a
  release.

- **Reasoning is never promoted into `content` on a turn that carries tool
  calls.** `content=""` with `tool_calls=[…]` and `finish_reason="tool_calls"`
  is an ordinary ReAct hop — the tool call *is* the answer. Promoting there put
  the model's monologue into `content` on every tool-calling turn of a reasoning
  model, and in a multi-agent loop that text re-entered the message history on
  each hop. The reasoning is still recorded on
  `additional_kwargs["reasoning_content"]`; only the promotion, its
  `reasoning_promoted` flag and the "promoting" log line are withheld.

- **Dependency floors and caps tightened.** `openai>=1.55.3` (earlier releases
  pass `proxies=` to `httpx.Client`, which httpx 0.28 removed — the unit tests
  stub `openai.OpenAI`, so only a real `kit_client()` hits it);
  `langchain-openai>=1.0.0,<2` (every `0.3.x` pins `langchain-core<1.0.0`, so
  the old `langchain-core>=1.0.0` + `langchain-openai>=0.3.35` pair could never
  co-install); `langchain-core>=1.0.0,<2`. The upper bounds are deliberate:
  chatkit overrides private `ChatOpenAI`/`BaseChatModel` API, so a 2.x major has
  to be an explicit, tested decision rather than a silent resolver upgrade.

### Security

- Before 1.3.0, with `KIT_API_KEY` unset, `ChatKIT` inherited `ChatOpenAI`'s
  `OPENAI_API_KEY` default factory, and the async client came out configured
  with the KIT base URL **and the OpenAI credential** — i.e. it would have sent
  an OpenAI key to the KIT host on the first async call. (The sync path failed
  separately, with an unrelated-looking "Sync client is not available".) Key
  resolution is now a `mode="before"` validator that runs before field defaults,
  so an absent key is still absent and raises instead.

### Fixed

- **Mid-stream failures were never retried in production.** `get_kit_model`
  passes `streaming=True` explicitly, which put `"streaming"` into pydantic's
  `model_fields_set`, which made `BaseChatModel._should_stream` route *every*
  entry point — `invoke()` included — through `_stream`, where retry only covers
  opening the stream. The whole-call ladder existed and was unreachable.
  `ChatKIT._should_stream` now routes buffered callers to `_generate`, which
  folds `self._stream` through `generate_from_stream` so the streaming
  transport still reaches the wire, while `_IN_RETRY` keeps the inner
  `_stream` from nesting a second ladder.
- **The transient classifier did not recognise the failures KIT actually
  produced.** It is rewritten around three ordered signals, taken from the first
  decisive link while walking `__cause__`/`__context__` (bounded at 10 links):
  HTTP status (attribute, `response.status_code`, or the SDK's `Error code: NNN`
  prefix), then exception type by class name across the MRO, then message
  phrases. 401/403 never retry; 408/425/429 and 5xx always do; any other 4xx
  only when the body carries a gateway/upstream connection phrase, so
  `400 … maximum context length is 150000 tokens` stays fatal while KIT's
  `400 {'detail': 'Open WebUI: Server Connection Error'}` does not. Status
  numbers in messages are matched as whole tokens, so a request id like `a401f`
  is no longer read as a 401. New phrases cover the production shapes:
  `peer closed connection`, `incomplete chunked read`,
  `response payload is not completed`, `apiconnectionerror`,
  `server disconnected`, `upstream …`, and KIT's transient
  `authentication is disabled for this resource` backend blip.
- **Reasoning promotion on a single-chunk stream rewrote a delivered chunk.**
  `_reasoning_tail_chunk` mutated the accumulator, which for a one-chunk stream
  *is* the object already yielded to the caller — so a consumer that accumulates
  chunks saw the promoted answer twice. Promotion now runs on a copy and the
  tail chunk is merged back into the accumulator, which is what the salvage pass
  reads.
- **`n > 1` mixed up the choices.** The non-streaming path read `choices[0]`'s
  `reasoning_content` and `finish_reason` and applied them to every generation:
  choice 0's chain of thought was promoted into any sibling whose `content`
  happened to be empty, and choice 0's `finish_reason="length"` suppressed
  promotion for siblings that had finished cleanly. Reasoning is now paired per
  choice, and a generation with no matching choice is left untouched.
- **The preflight probed the wrong host and died on one dropped packet.** It now
  probes the host and port of the **effective `base_url`** (so an overridden
  base URL is actually checked, and a healthy mirror is no longer refused
  because KIT is down), retries up to 3 times 1 s apart, and memoises a
  *success* for 60 s per `host:port` so building many models costs one connect.
  Failures are deliberately not memoised. The "are you connected to the KIT
  VPN?" wording is now used only when the host really is KIT's; any other host
  reports itself and the underlying error.
- **The raw surface capped generation at 60 s.** `kit_client()`'s `read` budget
  was a ceiling on *total* generation time on this non-streaming surface, not on
  an idle socket, so long completions died early.
- Dependency specifiers that could not resolve or could resolve to a broken
  combination (see *Behaviour changes* above).

### Added

- `is_transient_message(text)` — the string-level twin of `is_transient_error`,
  for consumers that read an error back out of a log or a result file instead of
  catching it. Same status and phrase rules; only the exception-type layer is
  unavailable.
- `is_timeout_error(exc)` — one-sided timeout detection over the same machinery
  (type names across the MRO, statuses 408/504, `"timed out"`/`"timeout"`),
  used to spend the timeout budget. Exported alongside
  `DEFAULT_MAX_TIMEOUT_ATTEMPTS`.
- `TransientRetry` gains `max_timeout_attempts`, `is_timeout`, `max_elapsed`
  (a wall-clock budget for the whole call — the last error is re-raised when the
  *next* sleep would exceed it), `jitter`, `rng` and `monotonic`.
- **Give-up notes.** When the retry stops, the reason (budget exhausted, timeout
  budget exhausted, `max_elapsed` reached) is attached to the original exception
  with `BaseException.add_note`, so the type and message callers dispatch on stay
  exactly what the provider raised. Python 3.11+; on 3.10 the note is simply
  absent.
- **Jitter on `SHARED_RETRY`.** The process-wide instance scales each wait by
  `U[0.75, 1.25]` (`SHARED_RETRY_JITTER = 0.25`) so a herd that failed together
  does not wake together and re-hit the recovering endpoint in lockstep. An
  explicit `TransientRetry()` still defaults to `jitter=0.0` — exact,
  reproducible waits.
- **A CI workflow** (`.github/workflows/ci.yml`): the committed lock across
  Python 3.10–3.13, the downstream ORCA pin, the declared floors via
  `--resolution lowest-direct`, an unlocked/upgraded "latest" leg, a
  core-only leg with no `langchain` extra, and a build-and-install-the-wheel
  leg. Also runs weekly, because the private upstream API chatkit overrides can
  break without anyone pushing.
- `Programming Language :: Python :: 3.13` classifier.

### Changed

- **The shared backoff ramp climbs once per outage WAVE, not once per failing
  caller.** An attempt remembers the level it started at, waits that step, and
  raises the shared level to just past it (`max`, not `+= 1`). Eight concurrent
  callers hitting one endpoint blip therefore all wait 2 s and leave the level
  at 1, while one caller failing eight times in a row still walks 2, 5, 10, …
  Giving up no longer steals a rung, and a non-transient failure leaves the ramp
  alone entirely — a deterministic error says nothing about endpoint health.
- Attempt and timeout budgets are per call and now live in a per-call state
  object; only `level` is shared instance state.
- `TransientRetry.run`/`arun` share one `_decide` implementation, so the sync
  and async paths cannot drift.
- Module docstrings and the README were swept for stale model ids: KIT retired
  `kit.qwen3.5-397b-A17b`, `kit.gpt-oss-120b`, `kit.gemma4-31b-it` and
  `kit.minimax-m2.7-229b`. Dated observations keep their ids and gained their
  date; present-tense claims about "the models KIT serves" were rewritten around
  model *families*, which is what the code matches on anyway.

## [1.2.0] — 2026-09-07

### Added

- `reasoning_effort="low"` is applied by default to KIT models with a separate
  `reasoning_content` channel (the GLM family), so an unbounded chain of thought
  can no longer consume the whole `max_tokens` budget and return `content=""`.
  Probing showed every other thinking knob is accepted and silently ignored.
- `reasoning_content` is surfaced on `additional_kwargs` on both the streaming
  and non-streaming paths (`langchain-openai` drops it), and promoted into
  `content` when the model finished normally but left `content` empty. A
  truncated chain of thought is not promoted, but logs a warning naming
  `max_tokens` and `reasoning_effort`.

## [1.1.0] — 2026-08-21

### Added

- `TransientRetry` wired into the LangChain `ChatKIT` surface, which previously
  had no retry coverage at all: `TransientRetry.arun()` (the async twin of
  `run()`, sharing one instance's backoff level), the process-wide
  `SHARED_RETRY`, and a `retry=` parameter on `get_kit_model()`
  (`None` → shared ladder, an instance → its own, `False` → disabled).

### Changed

- `get_kit_model()`'s `max_retries` default 1 → 0: stacking the OpenAI SDK's own
  retries on top of `TransientRetry` doubles the backoff and hides the failure.
- Streaming retry documented and implemented as covering only the opening of the
  stream, with a `contextvars` re-entrancy guard against nested ladders.

## [1.0.0] — 2026-07-18

### Changed

- Split into a langchain-free **core** (the raw OpenAI-SDK client plus
  `TransientRetry`) and the optional **`langchain` extra** holding the hardened
  `ChatKIT` model, resolved lazily so `import chatkit` never requires
  `langchain-core`/`langchain-openai`. Consumers of `get_kit_model`, `ChatKIT`,
  `make_chat_kit_class`, `normalize_kit_messages` or `salvage_tool_calls` must
  depend on `chatkit[langchain]`.
- Declared Production/Stable.

## [0.1.0] — 2026-07-17

### Added

- Initial release: the hardened LangChain chat model for the KIT ki-toolbox
  (vLLM) endpoint — strict chat-template message normalization with a
  model-family-aware trailing-assistant remedy, inline tool-call salvage on both
  transport paths (`kit.*` ids resolved by family), `streaming=True` and retry
  defaults, and a fail-fast VPN preflight.
