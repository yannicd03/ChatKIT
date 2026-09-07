# ChatKIT

Client library for the **KIT ki-toolbox** endpoint (`ki-toolbox.scc.kit.edu`) —
the SCC's vLLM-backed, OpenAI-compatible gateway to open models like
`kit.qwen3.5-397b-A17b`, `kit.mistral-small-4-119b-a8b`, `kit.minimax-m2.7-229b`,
and `kit.gemma4-31b-it`.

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

llm = get_kit_model("kit.qwen3.5-397b-A17b")   # reads KIT_API_KEY from env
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

Requires Python ≥ 3.10. The `chatkit[langchain]` extra additionally requires
`langchain-core ≥ 1.0` and `langchain-openai ≥ 0.3.35`. Set `KIT_API_KEY` in your
environment (or pass `api_key=...`), and be on the KIT VPN.

> **Upgrading from v0.1.0?** v0.1.0 declared `langchain-core`/`langchain-openai`
> as hard dependencies. From the next release those move to the optional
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
resp = kit_chat_create(client, retry=retry, model="kit.qwen3.5-397b-A17b",
                        messages=[{"role": "user", "content": "hi"}])
```

### Retry core: `TransientRetry`

Stepped, self-resetting backoff shared by both surfaces. The backoff level
climbs on each consecutive transient failure (across calls, not just within
one) and resets to 0 on the first success — so a flaky endpoint is waited out
with ever-longer pauses, and a recovered endpoint is served promptly again.

Transient detection is message-marker based (not just HTTP status), because
KIT's `"Open WebUI: Server Connection Error"` arrives as a 200/400-with-error-body
rather than a clean 5xx — the OpenAI SDK's own status-code-based retries miss it
entirely, which is the reason this layer exists. Auth/permission errors
(`401`, `403`, invalid API key) short-circuit to non-transient even if a
transient-looking token also appears in the message.

```python
from chatkit import TransientRetry, is_transient_error

retry = TransientRetry()               # steps: 2s, 5s, 10s, 20s, 40s, 80s, 160s, 300s
result = retry.run(lambda: some_call(), on_retry=lambda exc, attempt, wait: ...)
```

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
> into the structured field, so for the KIT models observed to date
> (`kit.qwen3.5-397b-A17b`, `kit.gpt-oss-120b`) this layer is **dormant
> defense-in-depth**. It's here so that pointing ChatKIT at a KIT-served model
> that *does* leak inline markup (gemma/minimax/mistral/deepseek remain
> unverified on KIT) just works. The verified inline-leak observations come from
> the OpenRouter serving path; the parsers are carried over unchanged.

#### 3. Transient-error retry

`ChatKIT` runs `_generate`, `_agenerate`, `_stream`, and `_astream` under the same
`TransientRetry` stepped-backoff core as the raw SDK surface, via the process-wide
`SHARED_RETRY` instance by default — KIT's characteristic failure is endpoint-wide
(VPN drop, vLLM restart), not per-model, so sharing one ramp means a second caller
hitting a dead endpoint waits the already-escalated interval instead of restarting
at 2 s. Pass `retry=TransientRetry()` to `get_kit_model()` for an independent
ladder, or `retry=False` to disable it (falling back to whatever `max_retries` the
SDK is given).

Because `TransientRetry` owns retries here, `get_kit_model()`'s own `max_retries`
defaults to **0** — layering the SDK's own retries on top would double the backoff
and hide the failure, the same rationale `kit_client()` already used.

**Streaming retry is scoped to opening the stream** — up to and including the
first chunk, which is what forces the request. A transient failure *after* the
first chunk is not retried, since re-running would duplicate already-emitted text;
it propagates as a normal exception instead. This covers the common KIT failure
shape anyway — connection-refused / VPN-down / "Open WebUI: Server Connection
Error" all happen before byte one.

A `contextvars`-based re-entrancy guard prevents a nested retry ladder when
`_generate` delegates into `_stream` under `streaming=True`.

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
generation, the reasoning is promoted into `content` and flagged with
`additional_kwargs["reasoning_promoted"]`, so a caller reading only `.content`
still gets the answer. A **truncated** chain of thought (`finish_reason="length"`)
is deliberately *not* promoted — half a monologue is not an answer — but it does
log a warning naming `max_tokens` and `reasoning_effort`, so the next reader is
not left staring at a JSON parse error.

Which models this applies to is a **measured list, not a guess**: every
chat-capable model in the KIT catalog was probed on 2026-09-07 and only the GLM
family (`kit.glm-5.3`, and `alias.complex-local` which routes to it) returned a
non-empty reasoning channel. `kit.deepseek-v4-flash`,
`kit.mistral-small-4-119b-a8b`, the `azure.gpt-*` and `google.*` routes all
returned `reasoning_content=""` and are byte-identical before and after.

#### 5. Transport defaults

- `streaming=True` by default — prevents `httpx.RemoteProtocolError: peer closed
  connection` on long responses.
- Conservative `timeout`. `max_retries` defaults to `0` — see "Transient-error
  retry" above.
- A **fail-fast VPN preflight**: a 5 s socket probe to `ki-toolbox.scc.kit.edu`
  raises a clear *"are you connected to the KIT VPN?"* instead of a confusing
  hang. Note this is a *liveness* check only — it does **not** verify your
  per-user KIT budget, which is metered separately and can be exhausted while
  the host is perfectly reachable.

## API

```python
# Core (always installed — openai + httpx only)
from chatkit import (
    kit_client,             # raw openai.OpenAI preconfigured for KIT
    kit_chat_create,        # chat.completions.create() + stepped-backoff retry
    kit_api_key,            # resolve KIT_API_KEY (explicit arg > env), raises if unset
    TransientRetry,         # the stepped, self-resetting backoff core
    create_with_retry,      # generic client.chat.completions.create() + retry
    is_transient_error,     # message-marker transient-vs-deterministic classifier
    DEFAULT_BACKOFF_STEPS, DEFAULT_MAX_ATTEMPTS,
    TRANSIENT_MARKERS, NON_TRANSIENT_MARKERS,
    KIT_BASE_URL, KIT_VPN_HOST, KIT_API_KEY_ENV, DEFAULT_KIT_MODEL,
)

# LangChain (requires `chatkit[langchain]`; resolved lazily, raises a clear
# ImportError naming the extra if langchain isn't installed)
from chatkit import (
    get_kit_model,          # factory: ChatKIT with KIT defaults + VPN preflight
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
- `ChatKIT` streaming retry only covers opening the stream (through the first
  chunk); a transient failure after that point is not retried and propagates
  normally, to avoid duplicating already-emitted text — see "Transient-error
  retry" above.

## Development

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

## License

MIT — see [LICENSE](./LICENSE).
