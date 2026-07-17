# ChatKIT

A hardened [LangChain](https://python.langchain.com/) chat model for the **KIT
ki-toolbox** endpoint (`ki-toolbox.scc.kit.edu`) — the SCC's vLLM-backed,
OpenAI-compatible gateway to open models like `kit.qwen3.5-397b-A17b`,
`kit.mistral-small-4-119b-a8b`, `kit.minimax-m2.7-229b`, and `kit.gemma4-31b-it`.

`ChatKIT` is a thin `ChatOpenAI` subclass that folds in every hard-won lesson
about making multi-agent / multi-step workloads *just work* against KIT's vLLM,
so you don't rediscover the same 400s and silent failures in every project.

```python
from chatkit import get_kit_model

llm = get_kit_model("kit.qwen3.5-397b-A17b")   # reads KIT_API_KEY from env
print(llm.invoke("Say hi in one word.").content)
```

## Install

```bash
uv add "chatkit @ git+https://github.com/yannicd03/ChatKIT.git"
# or, for local development:
uv pip install -e .
```

Requires Python ≥ 3.10, `langchain-core ≥ 1.0`, and `langchain-openai ≥ 0.3.35`.
Set `KIT_API_KEY` in your environment (or pass `api_key=...`), and be on the KIT
VPN.

## Why this exists

KIT's vLLM serves many different open models, each with its own chat template
and tool-calling quirks. A blanket `ChatOpenAI(base_url=...)` breaks in subtle,
model-specific ways once you push multi-agent handoffs and long responses
through it. `ChatKIT` collects the fixes:

### 1. Strict chat-template message repair (outbound)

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

### 2. Inline tool-call salvage (inbound)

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

### 3. Transport defaults

- `streaming=True` by default — prevents `httpx.RemoteProtocolError: peer closed
  connection` on long responses.
- Conservative `timeout` and `max_retries` (KIT's SDK-level retry).
- A **fail-fast VPN preflight**: a 5 s socket probe to `ki-toolbox.scc.kit.edu`
  raises a clear *"are you connected to the KIT VPN?"* instead of a confusing
  hang. Note this is a *liveness* check only — it does **not** verify your
  per-user KIT budget, which is metered separately and can be exhausted while
  the host is perfectly reachable.

## API

```python
from chatkit import (
    get_kit_model,          # factory: ChatKIT with KIT defaults + VPN preflight
    make_chat_kit_class,    # build the ChatKIT class yourself
    normalize_kit_messages, # the outbound strict-template repair (pure function)
    salvage_tool_calls,     # the inbound inline tool-call salvage (pure function)
    KIT_BASE_URL, KIT_VPN_HOST, KIT_API_KEY_ENV,
)
```

`get_kit_model()` accepts `model`, `api_key`, `base_url`, `temperature`,
`max_tokens`, `max_retries`, `timeout`, `streaming`, `preflight`, and forwards
any extra `**kwargs` to `ChatOpenAI`.

## Known limitations

- **Streaming salvage keeps leftover markup in `content`.** Already-streamed
  text can't be retracted, so when the streaming path salvages a leaked call the
  reconstructed `tool_calls` are added but the raw markup remains in `content`.
  The non-streaming path (`streaming=False`) strips it cleanly.
- Only the four model families above have salvage parsers. Unknown families are
  a safe no-op.

## Development

```bash
uv sync --extra test
uv run pytest
```

## License

MIT — see [LICENSE](./LICENSE).
