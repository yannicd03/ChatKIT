"""Unit tests for the raw OpenAI-SDK KIT surface (``chatkit.raw`` / ``chatkit.constants``).

Hermetic: the OpenAI client is stubbed, no network or real key is used. This is
chatkit's core (langchain-free) surface — these tests must pass with only
``openai``/``httpx`` installed.
"""

from __future__ import annotations

import importlib

import httpx
import pytest

import chatkit
from chatkit import constants, raw

#: KIT model ids that returned "Model not found" when the catalog was checked
#: against the live ``GET /models`` on 2026-09-20. The default must never be one
#: of these again — that broke every ``kit_chat_create()`` without ``model=``.
RETIRED_KIT_MODELS = (
    "kit.qwen3.5-397b-A17b",
    "kit.gpt-oss-120b",
    "kit.gemma4-31b-it",
    "kit.minimax-m2.7-229b",
)


def test_kit_api_key_prefers_explicit(monkeypatch):
    monkeypatch.delenv("KIT_API_KEY", raising=False)
    assert chatkit.kit_api_key("sk-explicit") == "sk-explicit"
    monkeypatch.setenv("KIT_API_KEY", "sk-env")
    assert chatkit.kit_api_key() == "sk-env"


def test_kit_api_key_raises_when_unset(monkeypatch):
    monkeypatch.delenv("KIT_API_KEY", raising=False)
    with pytest.raises(KeyError, match="KIT_API_KEY"):
        chatkit.kit_api_key()


def test_kit_client_uses_kit_base_url(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import openai

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(raw, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("KIT_API_KEY", "sk-env")
    raw.kit_client()
    assert captured["base_url"] == chatkit.KIT_BASE_URL
    assert captured["api_key"] == "sk-env"
    assert captured["max_retries"] == 0  # TransientRetry owns retries


def test_kit_client_structured_timeout(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(raw, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("KIT_API_KEY", "sk-env")
    raw.kit_client()
    timeout = captured["timeout"]
    assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (
        20.0,
        600.0,
        10.0,
        5.0,
    )
    # read is the total-generation ceiling on this non-streaming surface (600 s =
    # the endpoint's own gateway timeout); connect stays short to fail fast.
    assert timeout.read == 600.0
    assert timeout.connect <= 20.0


def test_kit_client_timeout_is_overridable(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(raw, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("KIT_API_KEY", "sk-env")
    raw.kit_client(timeout=httpx.Timeout(connect=1.0, read=2.0, write=3.0, pool=4.0))
    timeout = captured["timeout"]
    assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (
        1.0,
        2.0,
        3.0,
        4.0,
    )
    assert captured["max_retries"] == 0  # override must not disturb the retry contract
    raw.kit_client(timeout=30.0)
    assert captured["timeout"] == 30.0  # a bare float works too


def test_default_kit_model_is_not_retired():
    assert chatkit.DEFAULT_KIT_MODEL not in RETIRED_KIT_MODELS
    assert chatkit.DEFAULT_KIT_MODEL == constants.DEFAULT_KIT_MODEL


def test_default_kit_model_env_override(monkeypatch):
    # The constant is resolved at import time, so the override is only observable
    # through a reload; reload once more at the end so no global state is left dirty.
    monkeypatch.setenv("KIT_DEFAULT_MODEL", "kit.glm-5.3")
    try:
        importlib.reload(constants)
        assert constants.DEFAULT_KIT_MODEL == "kit.glm-5.3"
    finally:
        monkeypatch.delenv("KIT_DEFAULT_MODEL", raising=False)
        importlib.reload(constants)
    assert constants.DEFAULT_KIT_MODEL == chatkit.DEFAULT_KIT_MODEL


def test_kit_chat_create_defaults_model_and_retries(monkeypatch):
    calls = {"n": 0}

    def fake_create(**kw):
        calls["n"] += 1
        calls["kw"] = kw
        if calls["n"] == 1:
            raise Exception("connection reset")
        return "resp"

    import types

    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=fake_create))
    )
    waits: list[float] = []
    retry = chatkit.TransientRetry(sleep=waits.append)
    out = raw.kit_chat_create(client, retry=retry, messages=[])
    assert out == "resp"
    assert calls["kw"]["model"] == chatkit.DEFAULT_KIT_MODEL
    assert waits == [2.0]
