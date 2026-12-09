# ChatKIT

Client library for the **KIT ki-toolbox** endpoint (`ki-toolbox.scc.kit.edu`) —
the SCC's vLLM-backed, OpenAI-compatible gateway to open models. On 2026-09-20
the `kit.*` chat models it served were `kit.deepseek-v4-flash`, `kit.glm-5.3`
and `kit.mistral-small-4-119b-a8b`, alongside the server-side aliases
`alias.{simple,medium,complex}-{local,gpt,claude}`, `standard-local` and
`standard-extern`.

**The catalog churns**, and a retired id answers `Model not found` rather than
degrading gracefully — `kit.qwen3.5-397b-A17b`, `kit.gpt-oss-120b`,
`kit.gemma4-31b-it` and `kit.minimax-m2.7-229b` were all served earlier in 2026
and are gone. chatkit is built for that: the model-specific repairs match model
*families* by name substring rather than by catalog id, and `KIT_DEFAULT_MODEL`
re-pins the default for the raw surface without waiting for a release.

Two independent surfaces share one retry core:

* **Raw OpenAI SDK** (core install, no LangChain) — `kit_client()` /
  `kit_chat_create()` for code built directly on the `openai` package.
* **LangChain / LangGraph** (the `chatkit[langchain]` extra) — `get_kit_model()` /
  `ChatKIT`, a hardened `ChatOpenAI` subclass for LangGraph agents.

Both sit on the same `TransientRetry` stepped-backoff core and the same
`KIT_BASE_URL` / `KIT_API_KEY_ENV` constants, so the resilience behaviour and
endpoint configuration are identical regardless of which surface you use.

```python
# Raw SDK — no langchain required
from chatkit import kit_chat_create

resp = kit_chat_create(messages=[{"role": "user", "content": "Say hi in one word."}])
print(resp.choices[0].message.content)
```

```python
# LangChain / LangGraph — requires `chatkit[langchain]`
from chatkit import get_kit_model

llm = get_kit_model("kit.deepseek-v4-flash")   # reads KIT_API_KEY from env
print(llm.invoke("Say hi in one word.").content)
```

## Install

```bash
# Raw SDK surface only (openai + httpx, no langchain)
uv add "chatkit @ git+https://github.com/yannicd03/ChatKIT.git"

# LangChain / LangGraph surface (get_kit_model, ChatKIT, ...)
uv add "chatkit[langchain] @ git+https://github.com/yannicd03/ChatKIT.git"

# local development
uv pip install -e ".[langchain,test]"
```

Requires Python ≥ 3.10 and `openai ≥ 1.55.3` (earlier releases pass `proxies=`
to `httpx.Client`, which httpx 0.28 removed). The `chatkit[langchain]` extra
additionally requires `langchain-core ≥ 1.0, < 2` and
`langchain-openai ≥ 1.0, < 2`; the upper bounds are deliberate, since chatkit
overrides private `ChatOpenAI`/`BaseChatModel` API and a 2.x major has to be a
tested decision rather than a resolver surprise.

**A KIT key is a hard requirement.** Set `KIT_API_KEY` in your environment or
pass `api_key=...`: with neither, `ChatKIT(...)`, `get_kit_model(...)` and
`kit_client()` raise `KeyError` at construction time, naming the variable.
`OPENAI_API_KEY`, `OPENAI_API_BASE` and `OPENAI_BASE_URL` are **never read** —
so a bare `ChatKIT(model=...)` targets KIT, not `api.openai.com`, and an OpenAI
credential can never be shipped to the KIT host. No VPN is needed: the KIT
endpoint is public and access goes by the API key alone.

> **Upgrading from v0.1.0?** v0.1.0 declared `langchain-core`/`langchain-openai`
> as hard dependencies. Since v1.0.0 they live in the optional
> `langchain` extra — **consumers using `get_kit_model`, `ChatKIT`,
> `make_chat_kit_class`, `normalize_kit_messages`, or `salvage_tool_calls` must
> switch their dependency to `chatkit[langchain]`** when moving past the pinned
> `v0.1.0` tag, or `import chatkit` will still succeed but accessing those names
> will raise an `ImportError` if langchain isn't installed some other way. Names,
> signatures, and behavior of the LangChain surface are unchanged.

## Why this exists

KIT's vLLM serves many different open models, each with its own chat template
and tool-calling quirks, and its own way of surfacing transient failures. This
package collects the fixes so you don't rediscover them in every project.

### Raw SDK surface: `kit_client()` / `kit_chat_create()`

For code built directly on the `openai` package (no LangChain in the
dependency tree). `kit_client()` returns a preconfigured `openai.OpenAI` pointed
at KIT's base URL with a structured connect/read/write/pool timeout and
`max_retries=0` (retries are owned by `TransientRetry`, not the SDK, so they
aren't doubled up). `kit_chat_create()` wraps `client.chat.completions.create`
in the same stepped-backoff retry used by the LangChain path.

```python
from chatkit import kit_client, kit_chat_create, TransientRetry

client = kit_client()                 # or kit_client(api_key=..., base_url=...)
retry = TransientRetry()              # share one instance across calls to keep
                                       # the backoff level persistent
resp = kit_chat_create(client, retry=retry, model="kit.deepseek-v4-flash",
                        messages=[{"role": "user", "content": "hi"}])
```

### Retry core: `TransientRetry`

Stepped, self-resetting backoff shared by both surfaces. The backoff level lives
on the `TransientRetry` instance, climbs **once per outage wave** and resets to 0
on the first success — so a flaky endpoint is waited out with ever-longer pauses,
and a recovered endpoint is served promptly again.

Per *wave*, not per failure, is the part that matters under concurrency: an
attempt remembers the level it started at, waits that step, and raises the shared
level to just past it. Eight concurrent callers hitting one endpoint blip
therefore all wait 2 s and leave the level at 1, while one caller failing eight
times in a row still walks 2, 5, 10, … up the ladder across calls. Giving up
never steals a rung, and a *non-transient* failure leaves the ramp untouched — a
deterministic error says nothing about the endpoint's health.

Transient detection takes the **first decisive verdict** while walking the
exception chain (`__cause__`/`__context__`, bounded at 10 links, because the
OpenAI SDK wraps httpx errors one or two levels down):

1. **HTTP status**, when one is known — from a `status_code` attribute, a
   `response.status_code`, or the SDK's `Error code: NNN` message prefix.
   401/403 never retry; 408/425/429 and 5xx always do; **any other 4xx retries
   only when the body carries a gateway/upstream connection phrase**. That
   carve-out is the reason this layer exists: KIT's Open WebUI front end wraps an
   upstream blip in an error body under a non-5xx status
   (`Error code: 400 - {'detail': 'Open WebUI: Server Connection Error'}`), which
   the OpenAI SDK's own status-based retries miss entirely — while
   `400 … maximum context length is 150000 tokens` stays correctly fatal.
2. **Exception type**, matched by class name across the MRO (no imports, so the
   module stays pure stdlib): the openai, httpx, aiohttp and builtin
   connection/timeout families.
3. **Message phrases**, with bare status numbers matched as whole tokens — a
   request id like `a401f` is not a 401.

Auth/permission still wins over a transient-looking token in the same message.
`is_transient_message(text)` applies the same status and phrase rules to a bare
string, for consumers that read errors back out of logs or result files rather
than catching them.

```python
from chatkit import TransientRetry, is_transient_error, is_timeout_error

retry = TransientRetry(
    steps=(2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0),  # the default ladder
    max_attempts=10,           # total attempts per call
    max_timeout_attempts=3,    # TIMED-OUT attempts per call, counted within the above
    max_elapsed=None,          # optional wall-clock budget for the whole call
    jitter=0.0,                # 0.25 scales each wait by U[0.75, 1.25]
    rng=None,                  # source of floats in [0, 1) for the jitter
    is_transient=is_transient_error,  # whether to retry at all
    is_timeout=is_timeout_error,      # which failures spend the timeout budget
)
result = retry.run(lambda: some_call(), on_retry=lambda exc, attempt, wait: ...)
```

When the retry gives up it re-raises the **original** exception — callers
dispatch on its type and re-classify its message downstream — and attaches the
reason with `BaseException.add_note`, readable as `exc.__notes__` and printed
under the traceback. (Python 3.11+; on 3.10 the note is simply absent.)

**The timeout budget, and why it is separate.** Every retryable failure spends
`max_attempts`, but a *timeout* also spends the much smaller
`max_timeout_attempts` (default 3). A refused connection fails in milliseconds;
a timeout burns the full client timeout before it is even observed, so the two
cost wildly different amounts of wall clock. With `timeout=600` and the default
un-jittered ladder, a request that always times out costs
`10 × 600 s + 917 s` of backoff ≈ **115 min** under `max_attempts` alone, versus
`3 × 600 s + 7 s` ≈ **30 min** with the timeout budget — and the evidence
downstream (ORCA, ADR-035) is that a workload which times out keeps timing out,
so the extra seven attempts buy nothing. Pass `is_timeout=lambda exc: False` to
opt out and let `max_attempts` govern alone.

### LangChain surface: `get_kit_model()` / `ChatKIT`

`ChatKIT` is a thin `ChatOpenAI` subclass that folds in every hard-won lesson
about making multi-agent / multi-step workloads *just work* against KIT's
vLLM, so you don't rediscover the same 400s and silent failures in every
project.

#### 1. Strict chat-template message repair (outbound)

Some models (`mistral`, `minimax`) ship **strict** Jinja chat templates that
reject message orderings the lenient templates (`qwen`, `gpt-oss`, `gemma`)
tolerate. `normalize_kit_messages` runs at the single request chokepoint and
repairs three failure modes — **idempotently, and as a strict no-op on
already-valid sequences**, so models that work today see byte-identical input:

| vLLM 400 | Cause | Repair |
|---|---|---|
| *"tool role, but there was no previous assistant … tool call"* | a `tool` message whose announcing assistant got sliced out by per-agent state projection | reparent the orphaned `tool` run under a synthetic assistant |
| *"Not the same number of function calls and responses"* (mistral) | an **interior** assistant with an unanswered `tool_call` — the classic langgraph-swarm handoff, where the result lives in `message_archive` | reconcile each assistant's `tool_calls` with its `tool` run (synthesize missing, drop stray) |
| *"Cannot set `add_generation_prompt` … last message is from the assistant"* | the list ends on an assistant turn | model-aware trailing-assistant remedy (below) |

**Trailing-assistant remedy is model-family aware** — this is the subtle one:

- **Lenient** (`qwen`, `gpt-oss`, `gemma`, unknown): left **as-is**. Forcing
  `continue_final_message` on them makes the model *continue the previous
  agent's finished text*, which empirically returns an empty completion and
  suppresses tool calling — silently killing every downstream agent in a
  handoff.
- **mistral** (strict, honours it): sets `continue_final_message=True`.
- **minimax** (strict, does *not* honour it): appends a neutral `user` nudge
  instead, because its reasoning template transforms the trailing turn.

#### 2. Inline tool-call salvage (inbound)

If a model emits a tool call as **inline text** in `content` instead of the
structured `tool_calls` field, the ReAct loop sees "text, no tools" and stalls.
`salvage_tool_calls` detects known family grammars (Gemma's `<tool_code>` /
`<call:…>` / `call:NAME{…}`, the `<tool_call>{json}` tag used by qwen/minimax,
and DeepSeek's special-token block) and reconstructs the structured calls.

Wired into **both** the non-streaming (`_create_chat_result`) and streaming
(`_stream`/`_astream`) paths, and matched by **family** so both OpenRouter slugs
and `kit.*` ids resolve.

> **Honest scope:** on the KIT endpoint, vLLM parses tool calls **server-side**
> into the structured field. On the KIT models observed when this was written
> (2026-07, chatkit v0.1.0: `kit.qwen3.5-397b-A17b` and `kit.gpt-oss-120b`, both
> since retired from the catalog) this layer never fired — an observation with a
> date on it, not a standing property of today's catalog, which has not been
> re-probed for inline leakage. Treat it as **dormant defense-in-depth**.
> It's here so that pointing ChatKIT at a KIT-served model
> that *does* leak inline markup (gemma/minimax/mistral/deepseek remain
> unverified on KIT) just works. The verified inline-leak observations come from
> the OpenRouter serving path; the parsers are carried over unchanged.

#### 3. Transient-error retry

`ChatKIT` runs `_generate`, `_agenerate`, `_stream`, and `_astream` under the same
`TransientRetry` stepped-backoff core as the raw SDK surface, via the process-wide
`SHARED_RETRY` instance by default — KIT's characteristic failure is endpoint-wide
(network drop, vLLM restart), not per-model, so sharing one ramp means a caller that
hits an endpoint already known to be down waits the escalated interval instead of
restarting the ladder at 2 s. The ramp advances once per outage **wave**, not once
per caller in it, and `SHARED_RETRY` — the instance concurrent callers actually
share — jitters every wait by **±25 %** so a herd that failed together does not
wake together and re-hit the recovering endpoint in lockstep. An explicit
`retry=TransientRetry()` gives an independent, **un-jittered** ladder (exact,
reproducible waits); `retry=False` disables retry entirely (falling back to
whatever `max_retries` the SDK is given).

Because `TransientRetry` owns retries here, `get_kit_model()`'s own `max_retries`
defaults to **0** — layering the SDK's own retries on top would double the backoff
and hide the failure, the same rationale `kit_client()` already used.

**How much of a call is retried depends on the entry point.** The rule is: retry
the whole call exactly when nobody can have observed partial output.

| You call | Routed to | Retry scope |
|---|---|---|
| `invoke()` / `ainvoke()` — and every LangGraph node that returns a message | `_generate` / `_agenerate` | **whole call**: a failure *anywhere*, mid-stream included, re-runs cleanly |
| `.stream()` / `.astream()` (an explicit `stream=` kwarg) | `_stream` / `_astream` | **open only**: through the first chunk, which is what forces the request |
| LangGraph `stream_mode="messages"`, `astream_events` (a `_StreamingCallbackHandler` on the run manager) | `_stream` / `_astream` | **open only** |

Mid-stream failures on the open-only paths propagate as normal exceptions,
because re-running a partly-delivered response would duplicate tokens the caller
already has. On the buffered path there is nothing to duplicate — the response is
assembled inside the retried call — which is what makes retrying a dropped
connection *after* byte one safe there. That case is not exotic: the failures
that drove this were `httpx.RemoteProtocolError: peer closed connection without
sending complete message body (incomplete chunked read)` and
`APIConnectionError: … Response payload is not completed`, both of which arrive
**after** the endpoint has started answering.

> **If you stream every call, you opt out of whole-call retry.** Asking for
> `stream_mode="messages"` is how ChatKIT is told someone is consuming tokens
> live; it cannot tell that nobody is. A batch or benchmark driver that requests
> token streaming and then discards the tokens gets open-only retry on every
> call. Use `"updates"` (or any non-token mode) where the tokens are not read.
>
> On the buffered path, note also that a plain
> `BaseCallbackHandler.on_llm_new_token` does **not** fire per token: the stream
> is folded inside `ChatKIT._generate`, and langchain-core only emits per-token
> callbacks on the branch that iterates `_stream` itself. `.stream()` and the
> handlers LangGraph attaches for token modes are unaffected.

`self.streaming` still reaches the wire on the buffered path — the streaming
transport is what prevents "peer closed connection" on long responses in the
first place. That does not happen for free: langchain-openai 1.x **dropped** the
old `if self.streaming: return generate_from_stream(self._stream(...))` branch
from `_generate`, while `_default_params` still puts `"stream": self.streaming`
into the payload, so an inherited `_generate` would post a streaming request and
then hand the SDK `Stream` object to `_create_chat_result`, which dies on
`.model_dump()`. `ChatKIT._generate` therefore folds `self._stream` through
`generate_from_stream` itself, and a `contextvars`-based re-entrancy guard
(`_IN_RETRY`) keeps that inner `_stream` from starting a second retry ladder
inside the outer one.

#### 4. Reasoning models: budget defaults + `reasoning_content` repair

Some KIT models return their chain of thought on a **separate `reasoning_content`
channel** rather than inside `content`. That channel is billed against the *same*
`max_tokens` budget as the answer, and `langchain-openai` does not read it at all
(neither `_convert_dict_to_message` nor `_convert_delta_to_message_chunk` — checked
against 1.1.0 and 1.3.5). Two things break as a result:

| Symptom | What actually happened |
|---|---|
| `AIMessage(content="")`, `finish_reason="length"` | the reasoning ran past `max_tokens` and the answer never started |
| `AIMessage(content="")`, `finish_reason="stop"` | the model answered *inside* the reasoning channel and LangChain dropped it |
| `AIMessage(content="")`, `finish_reason="tool_calls"`, `tool_calls=[…]` | **nothing is wrong** — this is an ordinary ReAct hop and the tool call *is* the answer |

Measured on `kit.glm-5.3` (2026-09-07, 6-15 KB LLM-judge prompts,
`temperature=0.1`, `max_tokens=3000`): **3 of 4 prompts** came back with
`content=""`, `finish_reason="length"` and `output_token_details.reasoning` at
3013-3015 — the reasoning consumed *100% of the completion budget*. Downstream
this surfaced as `Expecting value: line 1 column 1 (char 0)`, which points
nowhere near the cause.

**Outbound — `reasoning_effort` is the only knob KIT honours.** Probed on
`kit.glm-5.3`: `thinking={"type": "disabled"}`, `enable_thinking=False`,
`chat_template_kwargs={"enable_thinking": False}` and `reasoning={"max_tokens": 0}`
are all accepted **without a 400 and without any effect** — silently ignored.
So `get_kit_model()` defaults reasoning models to `reasoning_effort="low"`:

| Setting | Judge prompts parsed | Wall time / prompt | Completion tokens |
|---|---|---|---|
| `max_tokens=3000` (before) | 1 / 4 | 74-196 s | 1369, else 3000 (truncated) |
| `max_tokens=16000` | 3 / 4 | 90-452 s, one **504 at 600 s** | 1275-6080 |
| `max_tokens=3000` + `reasoning_effort="low"` | **4 / 4** | **25-38 s** | 249-518 |

Raising `max_tokens` is *not* the fix: it trades a parse error for a gateway
timeout. Pass `reasoning_effort=None` to opt out, or `"medium"`/`"high"` to trade
latency for depth (and budget `max_tokens` accordingly).

**Inbound — the channel is surfaced, never silently swallowed.** On both the
streaming and non-streaming paths `reasoning_content` is attached to
`additional_kwargs["reasoning_content"]`. If `content` is empty on a *completed*
generation, the reasoning is promoted into `content`, so a caller reading only
`.content` still gets the answer. A **truncated** chain of thought
(`finish_reason="length"`) is deliberately *not* promoted — half a monologue is
not an answer — but it does log a warning naming `max_tokens` and
`reasoning_effort`, so the next reader is not left staring at a JSON parse error.

Two carve-outs, both load-bearing:

- **A turn carrying a tool call is never promoted.** `content=""` with
  `tool_calls=[…]` and `finish_reason="tool_calls"` is what every ordinary ReAct
  hop looks like: the model did not answer inside its reasoning channel, it
  called a tool. Promoting there dumped the monologue into `content` on *every*
  tool-calling turn of a reasoning model, and in a multi-agent loop that text
  re-entered the message history on each hop (token inflation, plus traces an
  LLM judge later reads as if they were the answer). The reasoning is still
  recorded on `additional_kwargs`; only the promotion and its flag are withheld.
  A tool call cut off by `finish_reason="length"` gets its own warning: its
  arguments may be truncated, which is a real failure — just not one a monologue
  can stand in for.
- **The `additional_kwargs["reasoning_promoted"]` flag is set only on the
  non-streaming path** (`streaming=False`, via `_create_chat_result`). Under the
  default `streaming=True` the final message is assembled from chunks, and the
  promotion is delivered as one extra content chunk — the text arrives, the flag
  does not. Detect promotion by comparing `.content` against
  `additional_kwargs["reasoning_content"]` if you need it under streaming.

Which models this applies to is a **measured list, not a guess**: every
chat-capable model in the KIT catalog was probed on 2026-09-07 and only the GLM
family (`kit.glm-5.3`, and `alias.complex-local` which routes to it) returned a
non-empty reasoning channel. `kit.deepseek-v4-flash`,
`kit.mistral-small-4-119b-a8b`, the `azure.gpt-*` and `google.*` routes all
returned `reasoning_content=""` and are byte-identical before and after.

#### 5. Transport defaults

- `streaming=True` by default — prevents `httpx.RemoteProtocolError: peer closed
  connection` on long responses.
- **`timeout` defaults to 600 s** (`get_kit_model`), and the raw surface uses the
  same number for its `read` budget. Not a round number picked for comfort: 600 s
  is where KIT's own gateway gives up (it answers a 504 there), so a larger value
  buys nothing, and the old defaults were measurably destructive — downstream
  (ORCA ADR-035, 2026-08-27) a ~148k-prompt-token supervisor workload exceeded
  120 s on 30 of 30 questions and then on three full retry rounds, ~11 h of wall
  clock producing no data, logged only as "Request timed out." On the raw
  surface `read` is a ceiling on *total generation time* (that surface does not
  stream), so its old 60 s silently capped every long completion.
  `max_retries` defaults to `0` — see "Transient-error retry" above.
- A **fail-fast reachability preflight**: a 5 s socket probe to the host and port
  of the **effective `base_url`** — the host the request will actually go to, so
  an overridden base URL is checked and a healthy mirror is not refused because
  KIT happens to be down. Up to **3 attempts 1 s apart** (one dropped SYN used to
  end a long run with a misleading "VPN?" message), and a **success
  is memoised for 60 s per `host:port`**, so building many models costs one
  connect. Failures are deliberately not cached — a network that comes back must
  be usable at once. The error names the unreachable host and the underlying
  error; for KIT's own host it adds that no VPN is needed (the endpoint is
  public), so check the network and the KIT service status. Note this is a *liveness* check only — it does **not** verify
  your per-user KIT budget, which is metered separately and can be exhausted
  while the host is perfectly reachable.

#### 6. Token usage and prompt-cache accounting

KIT meters every key against token quotas as well as the 2,000-requests/day cap:
600k tokens per minute, 6M per hour and **400M per calendar month** (first hit
2026-11-27). The quota counts *"fresh tokens + 10% of cached tokens"*, so a
prompt-cache hit costs a tenth of a fresh prompt token. KIT has no usage endpoint
and sends no rate-limit headers, so the `usage` block of each response is the only
place a caller can see what a call cost.

- **`stream_usage=True` by default.** `ChatOpenAI` enables streamed usage only for
  api.openai.com; with a custom `base_url` it stays off, so every streamed KIT call
  (ChatKIT's default) used to come back with **no** `usage_metadata`. ChatKIT now
  sends `stream_options={"include_usage": true}`. Pass `stream_usage=False` to opt out.
- **Every completed call is recorded** in `chatkit.USAGE`, per model and
  process-wide, on both surfaces (`ChatKIT` and `kit_chat_create`): input,
  output and cached input tokens (`prompt_tokens_details.cached_tokens`, which
  langchain-openai maps to `usage_metadata["input_token_details"]["cache_read"]`).
  A call that did not report a cache figure is counted separately, so "the endpoint
  does not report cache hits" is not shown as "0 % hit rate".
- **`usage_summary()`** returns per-model totals plus `"_total"`, including
  `cache_hit_ratio` and `quota_tokens` (fresh input + 0.1 × cached input + output;
  whether KIT counts output tokens is undocumented, so this is an upper bound).
  `reset_usage()` clears it, e.g. between benchmark cells.
- **`CHATKIT_USAGE_LOG=/path/usage.jsonl`** appends one JSON line per call, with
  no code change in the consuming project. Append-only, safe across processes.

Only completed calls are counted. Failed attempts and streams that break before the
final usage chunk report nothing, so treat the totals as a lower bound on what the
key spent.

Verified live on 2026-12-04: KIT reports `cached_tokens`, but a hit depends on
which backend of KIT's pool serves the request (one of three identical-prefix calls
hit the cache), so measure the hit rate rather than assuming it.

#### 7. Quota 429s by window

KIT reports each quota as a 429 that names the window and the time to reset.
`TransientRetry` (both surfaces) reads it (`chatkit.quota.parse_kit_quota`):

| Window | Example text | Default handling |
|---|---|---|
| minute, requests | `Requests-per-minute limit exceeded (60 req/min) … (in 4s)` | wait 5 s, retry |
| minute, tokens | `Per-minute token quota exceeded: 608,386 / 600,000 …` | wait to the next minute, retry |
| hour, tokens | (6M/h; text unverified) | wait if the reset is ≤ 900 s, else fail fast |
| day, requests | `Daily request quota exceeded: 2,001 / 2,000 … (in 34317s)` | fail fast |
| month, tokens | `Monthly token quota exceeded: 400,045,262 / 400,000,000 …` | fail fast |

- Resets within `max_quota_wait` (default **900 s**, env `CHATKIT_MAX_QUOTA_WAIT`)
  are waited out exactly; they do not climb the backoff ladder or spend
  `max_attempts` (at most `max_quota_waits=20` per call).
- Longer ones re-raise the original error at once, log
  `[ChatKIT] KIT quota exhausted: window=… resets_at=…` once (a stable marker for
  log watchers), and arm a process-wide circuit breaker: until the reset, calls raise
  `KitQuotaBlocked` without contacting KIT. `clear_quota_block()` lifts it.
- A batch runner that should sleep through the daily reset sets
  `CHATKIT_MAX_QUOTA_WAIT=90000`; `TransientRetry(quota_aware=False)` turns the
  whole feature off.

Prompt *layout* (static instructions and tool schemas first, per-call content last,
nothing per-call in the prefix) is decided by each application and cannot be fixed
here. Note that prefix caching is separate from KIT's response cache, which replays
an identical request body unless `seed` varies.

## API

```python
# Core (always installed — openai + httpx only)
from chatkit import (
    kit_client,             # raw openai.OpenAI preconfigured for KIT
    kit_chat_create,        # chat.completions.create() + stepped-backoff retry
    kit_api_key,            # resolve KIT_API_KEY (explicit arg > env), raises if unset
    TransientRetry,         # the stepped, self-resetting backoff core
    SHARED_RETRY,           # the process-wide instance ChatKIT uses by default
    create_with_retry,      # generic client.chat.completions.create() + retry
    is_transient_error,     # status -> type -> phrase classifier, over the exc chain
    is_transient_message,   # the same rules applied to a bare error STRING
    is_timeout_error,       # which transients spend the separate timeout budget
    DEFAULT_BACKOFF_STEPS, DEFAULT_MAX_ATTEMPTS, DEFAULT_MAX_TIMEOUT_ATTEMPTS,
    TRANSIENT_MARKERS, NON_TRANSIENT_MARKERS,
    KIT_BASE_URL, KIT_VPN_HOST, KIT_API_KEY_ENV, DEFAULT_KIT_MODEL,
)

# LangChain (requires `chatkit[langchain]`; resolved lazily, raises a clear
# ImportError naming the extra if langchain isn't installed)
from chatkit import (
    get_kit_model,          # factory: ChatKIT with KIT defaults + reachability preflight
    ChatKIT,                # the ChatOpenAI subclass itself
    make_chat_kit_class,    # build the ChatKIT class yourself
    normalize_kit_messages, # the outbound strict-template repair (pure function)
    salvage_tool_calls,     # the inbound inline tool-call salvage (pure function)
)

# Reasoning-model helpers (core — pure stdlib, usable from the raw SDK surface)
from chatkit import (
    is_reasoning_model,        # does this KIT model have a reasoning_content channel?
    default_reasoning_effort,  # the reasoning_effort chatkit would apply, or None
    extract_reasoning_content, # read reasoning_content off a message / delta
    REASONING_MODEL_MARKERS, DEFAULT_REASONING_EFFORT,
)

# Token accounting (core — pure stdlib; both surfaces record into it)
from chatkit import (
    USAGE,                  # process-wide UsageTracker
    usage_summary,          # per-model totals + "_total" as plain dicts
    reset_usage,            # clear the totals
    ModelUsage, UsageTracker,
    USAGE_LOG_ENV,          # "CHATKIT_USAGE_LOG": optional JSONL log path
)

# KIT quota windows (core — pure stdlib)
from chatkit import (
    parse_kit_quota,        # text -> KitQuota(window, unit, reset_in, resets_at) or None
    quota_from_exception,   # the same over an exception and its cause chain
    KitQuota, KitQuotaBlocked,
    quota_block, clear_quota_block,   # the circuit breaker
    DEFAULT_MAX_QUOTA_WAIT, MAX_QUOTA_WAIT_ENV,
)
```

`get_kit_model()` accepts `model`, `api_key`, `base_url`, `temperature`,
`max_tokens`, `max_retries` (SDK-level, defaults to `0`), `timeout`, `streaming`,
`preflight`, `retry` (`TransientRetry` policy — `None`/instance/`False`, see
"Transient-error retry" above), `reasoning_effort` (unset → the per-model default,
`None` → send nothing, see "Reasoning models" above), and forwards any extra
`**kwargs` to `ChatOpenAI`.

`kit_client()` accepts `api_key`, `base_url`, and forwards any extra
`**openai_kwargs` to `openai.OpenAI`. `kit_chat_create()` accepts an optional
client, a shared `retry` (`TransientRetry`) instance, an `on_retry` callback,
and forwards the rest to `chat.completions.create` (defaulting `model` to
`DEFAULT_KIT_MODEL` / `KIT_DEFAULT_MODEL` env if not given).

## Known limitations

- **Streaming salvage keeps leftover markup in `content`.** Already-streamed
  text can't be retracted, so when the streaming path salvages a leaked call the
  reconstructed `tool_calls` are added but the raw markup remains in `content`.
  The non-streaming path (`streaming=False`) strips it cleanly.
- Only the four model families above have salvage parsers. Unknown families are
  a safe no-op.
- **`reasoning_effort` is a coarse knob.** KIT ignores every finer thinking
  control, so the choice is effectively low/medium/high. `"low"` shortens the
  chain of thought, which for a scoring or judging task is a quality trade — not
  a free win. If you need deep reasoning, pass a higher effort *and* raise
  `max_tokens`, and expect minutes per call.
- **The token-streaming entry points keep open-only retry** — `.stream()`,
  `.astream()`, LangGraph `stream_mode="messages"` and `astream_events`. A
  transient failure after the first chunk propagates rather than being retried,
  to avoid duplicating already-emitted text. Buffered callers (`invoke()` /
  `ainvoke()`) get whole-call retry; see "Transient-error retry" above, including
  what that means for a driver that streams calls nobody reads.
- **A request that keeps timing out is abandoned after 3 attempts**, by design
  (`max_timeout_attempts`), not after `max_attempts`. If your workload is
  legitimately slow rather than flaky, raise `timeout` — raising the retry budget
  only multiplies the wait.
- **The streaming path does not surface `additional_kwargs["reasoning_promoted"]`.**
  The promotion itself happens (as an extra content chunk), but the flag is set
  only by the non-streaming `_create_chat_result`, so under the default
  `streaming=True` it never reaches the caller.
- **Model-family detection is name-substring based, so server-side aliases
  cannot be matched to a family.** `is_reasoning_model`, the normalizer's
  strict-template remedies and the salvage parsers all test lowercase substrings
  of the model id (`REASONING_MODEL_MARKERS` is `("glm", "complex-local")`; the
  normalizer keys on `mistral`/`minimax`; the salvage registry on
  `gemma`/`minimax`/`qwen`/`deepseek`). An id that names no family — `standard-local`,
  `standard-extern`, `alias.simple-local`, `alias.medium-local` — therefore gets
  none of those repairs, even when the alias routes server-side to a model that
  needs them. `alias.complex-local` is the one exception, and only because it was
  probed to route to GLM on 2026-09-07 and is hardcoded in
  `REASONING_MODEL_MARKERS`. If a family-specific fix matters to you, **pin a
  concrete model id** rather than an alias. This is an open limitation: nothing
  in the id tells chatkit what an alias routes to, and chatkit does not ask the
  endpoint.

## Development / CI

```bash
uv sync --extra langchain --extra test
uv run pytest
```

To verify the core (langchain-free) surface in isolation, e.g. before a
release:

```bash
uv venv --clear /tmp/chatkit-core-check
source /tmp/chatkit-core-check/bin/activate
uv pip install . pytest        # no `langchain` extra
python -c "import chatkit; chatkit.kit_client"      # OK
python -c "import chatkit; chatkit.get_kit_model"   # raises ImportError, clear message
```

**Why CI tests more than one resolution.** chatkit subclasses
`langchain_openai.ChatOpenAI` and overrides *private* API — `_generate`,
`_agenerate`, `_stream`, `_astream`, `_should_stream`, `_get_request_payload`,
`_create_chat_result`, `_convert_chunk_to_generation_chunk` — and imports
`langchain_core.tracers._streaming._StreamingCallbackHandler`. An upstream change
to any of those is a silent breakage here, so `.github/workflows/ci.yml` tests
the floor, the lock, the downstream pin and the bleeding edge. The suite is
hermetic (no network, no secrets) and runs in seconds; it fires on pushes to
`main`, on pull requests, on demand, and weekly, so upstream drift surfaces even
when nobody pushes.

| Job | What it pins |
|---|---|
| `locked` | the committed `uv.lock`, on Python 3.10 / 3.11 / 3.12 / 3.13 |
| `orca-pinned` | the downstream production stack: `langchain-core==1.1.0`, `langchain-openai==1.1.0`, `openai==2.6.1` on Python 3.12, asserted to have actually stuck |
| `lowest-direct` | the declared floors proven rather than asserted (`--resolution lowest-direct`, Python 3.10) |
| `latest` | highest Python, `--upgrade` resolution — expected to be the first job to go red |
| `core-only` | no `langchain` extra at all: `import chatkit` and the raw surface must work on `openai` + `httpx`, the lazy `__getattr__` gate must raise a helpful `ImportError`, and the five langchain-free test modules must pass |
| `build` | `uv build`, then install the built wheel and import it from site-packages |

`BaseChatModel._should_stream` differs between langchain-core 1.1.0 and the
version in the lock, which is exactly how a retry defect once hid for weeks —
so **`orca-pinned` must track the consumer's lock**. When ORCA bumps langchain,
bump the pins in the workflow first and make the change deliberate. The workflow
is also the reason the `langchain` extra carries `<2` upper bounds: moving to a
2.x major has to be a tested decision, not a resolver upgrade.

**On the package name.** `chatkit` on PyPI is a placeholder reserved by OpenAI
staff and is *not* this project; there is no PyPI release to install. Consume
releases as git tags:

```bash
uv add "chatkit[langchain] @ git+https://github.com/yannicd03/ChatKIT.git@v1.4.1"
```

Changes per release are listed in [CHANGELOG.md](./CHANGELOG.md).

## License

MIT — see [LICENSE](./LICENSE).
