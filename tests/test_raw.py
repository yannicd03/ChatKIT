"""Unit tests for the raw OpenAI-SDK KIT surface (``chatkit.raw`` / ``chatkit.constants``).

Hermetic: the OpenAI client is stubbed, no network or real key is used. This is
chatkit's core (langchain-free) surface — these tests must pass with only
``openai``/``httpx`` installed.
"""

from __future__ import annotations

import pytest

import chatkit
from chatkit import raw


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
        60.0,
        10.0,
        5.0,
    )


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
