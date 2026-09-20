"""Salvage inline tool-call markup that the OpenAI-compatible response parser
failed to convert into a structured ``tool_calls`` field.

When an upstream backend cannot parse a model's native tool-call grammar, the
markup leaks into ``AIMessage.content`` as plain text and ``tool_calls`` stays
empty. LangGraph's ``create_agent`` ReAct loop then sees "the model produced
text, no tools" and either stops or routes incorrectly.

This module provides a parser registry that detects such patterns and
reconstructs the structured tool-call list. Matching is **family-based** — a
lowercase substring of the model id — so the same parser handles a family
however the id is spelled: an OpenRouter slug (``google/gemma-4-31b-it``,
``qwen/qwen3.6-72b``) and a KIT id (``kit.deepseek-v4-flash``) each resolve to
their family. Family matching is also what makes KIT's catalog churn a non-event
here: a family token keeps matching after the concrete id it was written for is
retired.

### Verified vs defensive

| Family      | Status     | Observed failure?                              |
|-------------|------------|------------------------------------------------|
| ``gemma``   | VERIFIED   | yes, on OpenRouter (Chutes/Novita/Parasail)    |
| ``minimax`` | DEFENSIVE  | no — emits structured ``tool_calls`` in practice |
| ``qwen``    | DEFENSIVE  | no — KIT vLLM parses server-side (see note)    |
| ``deepseek``| DEFENSIVE  | no observed runs                               |

Defensive parsers fire only when a known-format inline pattern is present *and*
the structured ``tool_calls`` field is empty, so they are safe even when the
underlying model is working correctly.

**KIT note.** On the KIT ki-toolbox endpoint, vLLM is configured to parse tool
calls server-side into the structured field. On the KIT models observed when
this was written (2026-07, chatkit v0.1.0: ``kit.qwen3.5-397b-A17b`` and
``kit.gpt-oss-120b``, both since retired from the catalog) this layer never
fired. That is an observation with a date on it, not a standing property of
today's catalog — it is wired into :class:`chatkit.client.ChatKIT` as
defense-in-depth for any KIT-served open model that might leak inline markup
(gemma/minimax/mistral/deepseek families remain unverified on KIT).

### Hooking in

:class:`chatkit.client.ChatKIT` calls :func:`salvage_tool_calls` from both its
non-streaming ``_create_chat_result`` hook and a streaming wrapper, so salvage
is attempted regardless of the transport path. See ``client.py``.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pattern: Gemma native handoff/tool-call grammar
# ---------------------------------------------------------------------------
# Verified against real OpenRouter Gemma-4 leaks:
#   <tool_call:handoff_to_system_analyst_agent task_description="..." />
#   <call:handoff_to_data_agent task_description="..." />
# Self-closing XML-ish tag:  prefix `:` name `attrs?` `/?` `>`
# `prefix` in {tool_call, call, handoff} (Gemma has been seen to use all three).
_GEMMA_TC_RE = re.compile(
    r"<\s*(?P<prefix>tool_call|call|handoff)\s*:\s*"
    r"(?P<name>[A-Za-z_][\w]*)"
    r"(?P<attrs>[^>]*?)/?\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Attribute pair: key="value" or key='value' with backslash escape support.
_ATTR_RE = re.compile(
    r"""(?P<k>[A-Za-z_][\w]*)\s*=\s*(?:"(?P<v1>(?:[^"\\]|\\.)*)"|'(?P<v2>(?:[^'\\]|\\.)*)')""",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Pattern: Gemma `<tool_code>FN(args)</tool_code>` Python-call block
# ---------------------------------------------------------------------------
# A Gemma grammar variant — Python function-call syntax inside a `<tool_code>`
# block, distinct from the `<call:NAME ...>` / `<tool_call:NAME ...>` XML-ish
# tags. The body looks like a single Python expression: the function name
# followed by a parenthesised keyword-argument list. Strings can use either
# quote style; embedded escapes survive.
_TOOL_CODE_BLOCK_RE = re.compile(
    r"<\s*tool_code\s*>\s*(?P<body>.*?)\s*<\s*/\s*tool_code\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Inside the block: `function_name(arg1="…", arg2='…', …)` — function name
# followed by a balanced `(…)`. We don't try to parse arbitrary Python
# expressions; just the kwarg-only flavour Gemma actually emits.
_PY_CALL_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z_][\w]*)\s*\((?P<args>.*)\)\s*\Z",
    re.DOTALL,
)
# Argument pair inside the parens: key=<quoted string>. Order-preserving
# scan over the args blob using the same quoted-value regex as `_ATTR_RE`.
_PY_KWARG_RE = re.compile(
    r"""(?P<k>[A-Za-z_][\w]*)\s*=\s*(?:"(?P<v1>(?:[^"\\]|\\.)*)"|'(?P<v2>(?:[^'\\]|\\.)*)')""",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Pattern: Gemma `call:NAME{args}` JS-like object syntax with <|"|> quote token
# ---------------------------------------------------------------------------
# Observed when a request was routed through a non-DeepInfra fallback provider
# (Chutes / Novita / Parasail):
#
#   call:query_documents{query:{base_production_line:<|"|>Craft Soda Bottling Line<|"|>,
#                               snapshot_timestamp:<|"|>2025-01-30T10:00:00<|"|>,
#                               type:<|"|>state<|"|>}}<tool_call|>
#
# Distinguishing features vs. variants 1 and 2:
#   - No surrounding `<...>` tag — starts bare with the literal `call:`.
#   - Args are a JS-object literal with **unquoted** bare-word keys.
#   - String values use the Gemma `<|"|>` quote token, not a real `"`.
#   - Optional trailing partial closing marker `<tool_call|>`.
#
# Decoding strategy: scan to the matching `}` (depth-counted), replace `<|"|>`
# with `"`, then quote bare-word keys outside of strings, then `json.loads`.
_GEMMA_CALL_JSLIKE_PREFIX_RE = re.compile(
    r"\bcall\s*:\s*(?P<name>[A-Za-z_]\w*)\s*\{",
    re.IGNORECASE,
)
_GEMMA_CALL_TRAILING_RE = re.compile(
    r"\s*<\|?tool_call\|?>",
    re.IGNORECASE,
)
_BARE_KEY_RE = re.compile(r"([A-Za-z_]\w*)\s*:")


def _decode_jslike_args(args_blob: str) -> Dict[str, Any]:
    """Decode a Gemma `{...}` args blob with `<|"|>` quote tokens + bare keys."""
    decoded = args_blob.replace('<|"|>', '"')
    # Re-quote bare-word keys outside of quoted strings (state machine, not a
    # regex pass, so we don't corrupt `bare:` substrings inside string values).
    out: List[str] = []
    in_str = False
    esc = False
    i = 0
    while i < len(decoded):
        ch = decoded[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        bk = _BARE_KEY_RE.match(decoded, i)
        if bk:
            out.append(f'"{bk.group(1)}":')
            i = bk.end()
        else:
            out.append(ch)
            i += 1
    rebuilt = "".join(out)
    try:
        parsed = json.loads(rebuilt)
    except json.JSONDecodeError:
        return {"_raw": decoded}
    return parsed if isinstance(parsed, dict) else {"_raw": decoded}


def _parse_gemma_call_jslike(content: str) -> Tuple[List[Dict[str, Any]], str]:
    """Extract `call:NAME{args}` calls from `content`. Returns (calls, cleaned)."""
    calls: List[Dict[str, Any]] = []
    cleaned_parts: List[str] = []
    pos = 0
    for m in _GEMMA_CALL_JSLIKE_PREFIX_RE.finditer(content):
        if m.start() < pos:
            continue  # already consumed by a prior call
        cleaned_parts.append(content[pos:m.start()])
        name = m.group("name")
        # Scan from the matched `{` to find the depth-zero closing brace.
        brace_start = m.end() - 1
        depth = 0
        end = None
        for j in range(brace_start, len(content)):
            ch = content[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end is None:
            # Unterminated — bail out, leave the rest of content untouched.
            cleaned_parts.append(content[m.start():])
            return calls, "".join(cleaned_parts).strip()
        args = _decode_jslike_args(content[brace_start:end])
        calls.append(_build_call(name, args))
        pos = end
        tm = _GEMMA_CALL_TRAILING_RE.match(content, pos)
        if tm:
            pos = tm.end()
    cleaned_parts.append(content[pos:])
    cleaned = "".join(cleaned_parts).strip()
    return calls, cleaned


# ---------------------------------------------------------------------------
# Pattern: JSON-in-tag (Qwen 3, Minimax, DeepSeek V4 family native format)
# ---------------------------------------------------------------------------
# All three families' native chat templates wrap tool calls in a `<tool_call>`
# tag containing a JSON object with `name` + `arguments`.
# `arguments` may be a dict OR a JSON-encoded string (DeepSeek style).
_JSON_TAG_RE = re.compile(
    r"<\s*tool_call\s*>\s*(?P<json>\{.*?\})\s*<\s*/\s*tool_call\s*>",
    re.IGNORECASE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# Pattern: DeepSeek V3/R1 lineage special-token block
# ---------------------------------------------------------------------------
# DeepSeek-R1 and V3 both emit a `<|tool▁calls▁begin|> ... <|tool▁calls▁end|>`
# section (the bullet character is U+2581 "lower one eighth block"). Each call
# inside is wrapped in `<|tool▁call▁begin|> ... <|tool▁call▁end|>` with the
# model name on a single line and the JSON args after a separator.
# Carried forward speculatively for V4 — if V4 changes the markers, add them
# here as additional alternatives.
_DEEPSEEK_BLOCK_RE = re.compile(
    r"<\|tool[▁_]calls[▁_]begin\|>(?P<body>.*?)<\|tool[▁_]calls[▁_]end\|>",
    re.IGNORECASE | re.DOTALL,
)
_DEEPSEEK_CALL_RE = re.compile(
    r"<\|tool[▁_]call[▁_]begin\|>\s*"
    r"(?P<head>.*?)"
    r"<\|tool[▁_]sep\|>\s*"
    r"(?P<json>\{.*?\})\s*"
    r"<\|tool[▁_]call[▁_]end\|>",
    re.IGNORECASE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _new_call_id() -> str:
    """Generate an OpenAI-style synthetic call id for salvaged calls."""
    return f"call_{uuid.uuid4().hex[:24]}"


def _coerce_args(raw: Any) -> Dict[str, Any]:
    """Normalise any plausible arguments shape into a dict.

    Handles: dict (passthrough), JSON-encoded string (decode), other (wrap).
    A dict result is required by LangChain's ToolCall TypedDict.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        # Single-string case: best-effort wrap so the tool sees something.
        return {"_raw": raw}
    if raw is None:
        return {}
    return {"_raw": str(raw)}


def _build_call(name: str, args: Any) -> Dict[str, Any]:
    """Construct a LangChain-compatible ToolCall dict."""
    return {
        "name": name,
        "args": _coerce_args(args),
        "id": _new_call_id(),
        "type": "tool_call",
    }


# ---------------------------------------------------------------------------
# Parsers (one per family)
# ---------------------------------------------------------------------------
def _parse_gemma(content: str) -> Tuple[List[Dict[str, Any]], str]:
    """Parse all Gemma grammar variants.

    Run order:
      1. `<tool_code>FN(args)</tool_code>` Python-call block
      2. `<tool_call:NAME .../>` / `<call:NAME .../>` / `<handoff:NAME .../>`
         XML-ish self-closing tags
      3. `call:NAME{args}` JS-like object syntax with `<|"|>` quote tokens

    Each pattern is stripped from `content` after extraction.
    """
    calls: List[Dict[str, Any]] = []
    cleaned = content

    # Variant 1: <tool_code>FN(kwargs)</tool_code>
    for m in _TOOL_CODE_BLOCK_RE.finditer(cleaned):
        body = (m.group("body") or "").strip()
        call_m = _PY_CALL_RE.match(body)
        if not call_m:
            # Block contains something we can't parse (e.g. multi-statement
            # code). Leave it alone — sanitiser will strip the wrapper later.
            continue
        name = call_m.group("name")
        args_blob = call_m.group("args") or ""
        args: Dict[str, Any] = {}
        for a in _PY_KWARG_RE.finditer(args_blob):
            key = a.group("k")
            val = a.group("v1") if a.group("v1") is not None else a.group("v2")
            args[key] = val or ""
        calls.append(_build_call(name, args))
    cleaned = _TOOL_CODE_BLOCK_RE.sub("", cleaned)

    # Variant 2: <tool_call:NAME ...> / <call:NAME ...> / <handoff:NAME ...>
    for m in _GEMMA_TC_RE.finditer(cleaned):
        name = m.group("name")
        attrs_blob = m.group("attrs") or ""
        args = {}
        for a in _ATTR_RE.finditer(attrs_blob):
            key = a.group("k")
            val = a.group("v1") if a.group("v1") is not None else a.group("v2")
            val = val or ""
            # Defensive: try JSON for `{...}` or `[...]` values, fall through to string.
            stripped = val.strip()
            if stripped and stripped[0] in "{[":
                try:
                    args[key] = json.loads(stripped)
                    continue
                except json.JSONDecodeError:
                    pass
            args[key] = val
        calls.append(_build_call(name, args))
    cleaned = _GEMMA_TC_RE.sub("", cleaned).strip()

    # Variant 3: bare `call:NAME{args}` with `<|"|>` quote tokens + JS-style
    # unquoted keys. Runs after variants 1/2 so the cleaned string no longer
    # contains the angle-bracket tags they consume.
    extra_calls, cleaned = _parse_gemma_call_jslike(cleaned)
    calls.extend(extra_calls)

    return calls, cleaned


def _parse_json_tag(content: str) -> Tuple[List[Dict[str, Any]], str]:
    matches = list(_JSON_TAG_RE.finditer(content))
    if not matches:
        return [], content
    calls: List[Dict[str, Any]] = []
    for m in matches:
        try:
            data = json.loads(m.group("json"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("name") or data.get("tool_name") or data.get("function")
        if not name:
            continue
        args = (
            data.get("arguments")
            if "arguments" in data
            else data.get("args") if "args" in data
            else data.get("parameters", {})
        )
        calls.append(_build_call(name, args))
    cleaned = _JSON_TAG_RE.sub("", content).strip()
    return calls, cleaned


def _parse_deepseek_block(content: str) -> Tuple[List[Dict[str, Any]], str]:
    block = _DEEPSEEK_BLOCK_RE.search(content)
    if not block:
        # Some routes flatten the outer block; fall back to per-call regex.
        per_call = list(_DEEPSEEK_CALL_RE.finditer(content))
        if not per_call:
            return [], content
        calls = []
        for m in per_call:
            head = (m.group("head") or "").strip()
            # `head` typically is "function\n<name>" or just "<name>".
            name = head.splitlines()[-1].strip() if head else None
            try:
                args = json.loads(m.group("json"))
            except json.JSONDecodeError:
                continue
            if name:
                calls.append(_build_call(name, args))
        cleaned = _DEEPSEEK_CALL_RE.sub("", content).strip()
        return calls, cleaned

    body = block.group("body") or ""
    calls = []
    for m in _DEEPSEEK_CALL_RE.finditer(body):
        head = (m.group("head") or "").strip()
        name = head.splitlines()[-1].strip() if head else None
        try:
            args = json.loads(m.group("json"))
        except json.JSONDecodeError:
            continue
        if name:
            calls.append(_build_call(name, args))
    if not calls:
        return [], content
    cleaned = (content[: block.start()] + content[block.end():]).strip()
    return calls, cleaned


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# Order matters — the first matching family token wins. Matching is a
# case-insensitive **substring** test so a single token resolves both the
# OpenRouter slug and the KIT id for a family:
#   "gemma"    -> google/gemma-4-31b-it, kit.gemma4-31b-it †
#   "minimax"  -> minimax/minimax-m2.7,  kit.minimax-m2.7-229b †
#   "qwen"     -> qwen/qwen3.6-72b,      kit.qwen3.5-397b-A17b †
#   "deepseek" -> deepseek/deepseek-v4,  kit.deepseek-v4-flash
# († the KIT ids these tokens were written for in 2026-07; retired from the
# catalog by 2026-09-20. They are kept as spelling samples precisely because the
# TOKEN is what matches — the next kit.gemma*/kit.qwen* id resolves unchanged.)
# A family only fires when its inline pattern is actually present *and* the
# structured `tool_calls` field is empty (enforced by the caller), so a broad
# substring match cannot produce false positives on a well-behaved model.
_PARSERS: List[Tuple[str, Any]] = [
    ("gemma", _parse_gemma),      # VERIFIED (OpenRouter)
    ("minimax", _parse_json_tag),  # DEFENSIVE
    ("qwen", _parse_json_tag),     # DEFENSIVE
    ("deepseek", _parse_deepseek_block),  # DEFENSIVE
]


def _family_of(model_name: str) -> Optional[str]:
    """Return the registry family token a model id resolves to, or None."""
    name_lower = model_name.lower()
    for token, _parser in _PARSERS:
        if token in name_lower:
            return token
    return None


def salvage_tool_calls(
    model_name: Optional[str], content: Any
) -> Tuple[List[Dict[str, Any]], Any]:
    """Detect inline tool-call markup and return (tool_calls, cleaned_content).

    Always safe to call:
      * Returns ([], content) for unknown model, empty content, or non-string
        content (multimodal lists pass through untouched).
      * Caller should only apply the salvage when the AIMessage's structured
        `tool_calls` field is empty — otherwise the model already produced
        a parsed tool call and we must not double-process.
    """
    if not content or not isinstance(content, str):
        return [], content
    if not model_name:
        return [], content
    name_lower = model_name.lower()
    for token, parser in _PARSERS:
        if token in name_lower:
            return parser(content)
    return [], content
