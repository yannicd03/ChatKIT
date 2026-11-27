"""Tests for how a ``ChatKIT`` is configured before it ever talks to anything.

Three things decided at construction time, each of which was wrong in a way that
only showed up in production:

  * **which credential and which host** — inherited from ``ChatOpenAI``, an
    unset ``KIT_API_KEY`` silently fell through to ``OPENAI_API_KEY`` and a bare
    ``ChatKIT(model=...)`` pointed at api.openai.com. The probe that found it:
    ``root_async_client`` carrying ``base_url=https://ki-toolbox.scc.kit.edu/api/v1/``
    together with an OpenAI ``sk-`` key — the user's OpenAI credential on its way
    to a third-party host. These tests assert on ``root_client`` /
    ``root_async_client``, i.e. on what would actually go over the wire.
  * **which host the preflight probes, and how forgiving it is** — it used to
    probe a hardcoded host regardless of ``base_url``, on every single
    construction, and to raise on the first dropped SYN.
  * **the transport timeout** — 120 s was a default nobody chose (see
    ``get_kit_model``'s docstring).

Hermetic: ``socket.create_connection`` is monkeypatched, the retry pause is
injected, and every environment variable is set through ``monkeypatch``.
"""
from __future__ import annotations

import socket

import pytest

from chatkit.client import (
    _PREFLIGHT_ATTEMPTS,
    _PREFLIGHT_OK,
    _preflight_target,
    _vpn_preflight,
    get_kit_model,
    make_chat_kit_class,
)
from chatkit.constants import KIT_BASE_URL, KIT_VPN_HOST

MIRROR = "https://kit-mirror.invalid:8443/v1"


@pytest.fixture(scope="module")
def ChatKIT():
    return make_chat_kit_class()


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """No ambient keys, no carried-over preflight memo.

    The memo is module-level by design (that is what makes it shared across
    constructions), so a test that fills it would otherwise decide the outcome of
    the next one.
    """
    for var in ("KIT_API_KEY", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    _PREFLIGHT_OK.clear()
    yield
    _PREFLIGHT_OK.clear()


def _url(client) -> str:
    """The client's base URL as a plain string (the SDK normalises a trailing /)."""
    return str(client.base_url).rstrip("/")


class _FakeSocket:
    def close(self):
        pass


def _probe_recorder(monkeypatch, fail_first=0):
    """Record ``(host, port)`` per connect; fail the first ``fail_first`` of them."""
    calls: list[tuple[str, int]] = []

    def create_connection(address, timeout=None, *args, **kwargs):
        calls.append(address)
        if len(calls) <= fail_first:
            raise OSError("connection refused")
        return _FakeSocket()

    monkeypatch.setattr(socket, "create_connection", create_connection)
    return calls


# ---------------------------------------------------------------------------
# API key resolution
# ---------------------------------------------------------------------------

class TestApiKeyResolution:
    def test_explicit_key_wins_over_the_environment(self, monkeypatch):
        monkeypatch.setenv("KIT_API_KEY", "sk-env")
        model = get_kit_model("kit.x", api_key="sk-explicit", preflight=False)
        assert model.root_client.api_key == "sk-explicit"
        assert model.root_async_client.api_key == "sk-explicit"

    def test_kit_api_key_env_is_used(self, monkeypatch):
        monkeypatch.setenv("KIT_API_KEY", "sk-env")
        model = get_kit_model("kit.x", preflight=False)
        assert model.root_client.api_key == "sk-env"

    def test_unset_key_raises_at_construction(self):
        with pytest.raises(KeyError, match="KIT_API_KEY"):
            get_kit_model("kit.x", preflight=False)

    def test_unset_key_raises_for_direct_construction_too(self, ChatKIT):
        with pytest.raises(KeyError, match="KIT_API_KEY"):
            ChatKIT(model="kit.x")

    @pytest.mark.parametrize("build", ["factory", "direct"])
    def test_openai_api_key_is_never_borrowed(self, monkeypatch, ChatKIT, build):
        """The security case: an OpenAI credential must not reach the KIT host.

        Failing at construction with a message naming ``KIT_API_KEY`` is the whole
        point — the old fallback built a perfectly usable client and only the
        endpoint's logs would have shown what it was sent.
        """
        monkeypatch.setenv("OPENAI_API_KEY", "sk-REAL-OPENAI-KEY")
        with pytest.raises(KeyError, match="KIT_API_KEY"):
            if build == "factory":
                get_kit_model("kit.x", preflight=False)
            else:
                ChatKIT(model="kit.x")

    def test_openai_api_key_is_not_used_even_when_the_kit_key_exists(
        self, monkeypatch, ChatKIT,
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-REAL-OPENAI-KEY")
        monkeypatch.setenv("KIT_API_KEY", "sk-kit")
        for model in (get_kit_model("kit.x", preflight=False), ChatKIT(model="kit.x")):
            assert model.root_client.api_key == "sk-kit"
            assert model.root_async_client.api_key == "sk-kit"

    def test_the_openai_api_key_alias_is_honoured(self, ChatKIT):
        """``api_key`` and ``openai_api_key`` are the same field; both must work."""
        model = ChatKIT(model="kit.x", openai_api_key="sk-alias")
        assert model.root_client.api_key == "sk-alias"


# ---------------------------------------------------------------------------
# Base URL resolution
# ---------------------------------------------------------------------------

class TestBaseUrlResolution:
    def test_direct_construction_defaults_to_the_kit_endpoint(self, monkeypatch, ChatKIT):
        monkeypatch.setenv("KIT_API_KEY", "sk-kit")
        model = ChatKIT(model="kit.x")
        assert _url(model.root_client) == KIT_BASE_URL
        assert _url(model.root_async_client) == KIT_BASE_URL

    @pytest.mark.parametrize("var", ["OPENAI_API_BASE", "OPENAI_BASE_URL"])
    def test_openai_base_url_env_vars_are_ignored(self, monkeypatch, ChatKIT, var):
        """``ChatOpenAI`` reads both; a ChatKIT must not be redirectable by them."""
        monkeypatch.setenv("KIT_API_KEY", "sk-kit")
        monkeypatch.setenv(var, "https://api.openai.com/v1")
        for model in (get_kit_model("kit.x", preflight=False), ChatKIT(model="kit.x")):
            assert _url(model.root_client) == KIT_BASE_URL
            assert _url(model.root_async_client) == KIT_BASE_URL

    def test_explicit_base_url_still_wins(self, monkeypatch, ChatKIT):
        monkeypatch.setenv("KIT_API_KEY", "sk-kit")
        monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        assert _url(get_kit_model(
            "kit.x", base_url=MIRROR, preflight=False).root_client) == MIRROR
        assert _url(ChatKIT(model="kit.x", base_url=MIRROR).root_client) == MIRROR
        assert _url(
            ChatKIT(model="kit.x", openai_api_base=MIRROR).root_client) == MIRROR


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

class TestPreflightTarget:
    @pytest.mark.parametrize("url, expected", [
        ("https://kit-mirror.invalid:8443/v1", ("kit-mirror.invalid", 8443)),
        ("https://kit-mirror.invalid/v1", ("kit-mirror.invalid", 443)),
        ("http://localhost/v1", ("localhost", 80)),
        (KIT_BASE_URL, (KIT_VPN_HOST, 443)),
    ])
    def test_host_and_port_come_from_the_base_url(self, url, expected):
        assert _preflight_target(url) == expected


class TestPreflight:
    def test_a_custom_base_url_is_the_host_that_gets_probed(self, monkeypatch):
        """Not the hardcoded KIT host: that probed the wrong machine AND refused a
        healthy mirror whenever KIT itself was down."""
        calls = _probe_recorder(monkeypatch)
        get_kit_model("kit.x", api_key="sk-test", base_url=MIRROR)
        assert calls == [("kit-mirror.invalid", 8443)]

    def test_the_kit_host_message_says_no_vpn_is_needed(self, monkeypatch):
        """The KIT endpoint is public: the old "are you connected to the KIT VPN?"
        sent readers hunting for a VPN they do not need."""
        _probe_recorder(monkeypatch, fail_first=_PREFLIGHT_ATTEMPTS)
        with pytest.raises(ConnectionError) as excinfo:
            _vpn_preflight(KIT_BASE_URL, pause=0)
        message = str(excinfo.value)
        assert KIT_VPN_HOST in message
        assert "needs no VPN" in message
        assert "connected to the KIT VPN" not in message

    def test_a_custom_host_message_does_not_mention_the_vpn(self, monkeypatch):
        """A mirror being down says nothing about the KIT VPN, and saying so sent
        readers hunting for a VPN they may not even need."""
        _probe_recorder(monkeypatch, fail_first=_PREFLIGHT_ATTEMPTS)
        with pytest.raises(ConnectionError) as excinfo:
            _vpn_preflight(MIRROR, pause=0)
        message = str(excinfo.value)
        assert "kit-mirror.invalid:8443" in message
        assert "VPN" not in message

    def test_a_successful_probe_is_memoised_across_constructions(self, monkeypatch):
        """A multi-agent app builds many models; they must cost one connect."""
        calls = _probe_recorder(monkeypatch)
        for _ in range(5):
            get_kit_model("kit.x", api_key="sk-test", base_url=MIRROR)
        assert len(calls) == 1

    def test_the_memo_is_per_host(self, monkeypatch):
        calls = _probe_recorder(monkeypatch)
        get_kit_model("kit.x", api_key="sk-test", base_url=MIRROR)
        get_kit_model("kit.x", api_key="sk-test", base_url="https://other.invalid/v1")
        assert calls == [("kit-mirror.invalid", 8443), ("other.invalid", 443)]

    def test_the_memo_expires(self, monkeypatch):
        calls = _probe_recorder(monkeypatch)
        _vpn_preflight(MIRROR, pause=0)
        # Rewind the entry the TTL wrote: past expiry it must be re-probed, not
        # trusted forever.
        _PREFLIGHT_OK[("kit-mirror.invalid", 8443)] = 0.0
        _vpn_preflight(MIRROR, pause=0)
        assert len(calls) == 2

    def test_a_failure_is_not_memoised(self, monkeypatch):
        """A VPN that comes back up has to be usable at once."""
        calls = _probe_recorder(monkeypatch, fail_first=_PREFLIGHT_ATTEMPTS)
        with pytest.raises(ConnectionError):
            _vpn_preflight(MIRROR, pause=0)
        assert _PREFLIGHT_OK == {}
        _vpn_preflight(MIRROR, pause=0)
        assert len(calls) == _PREFLIGHT_ATTEMPTS + 1

    def test_one_dropped_syn_is_not_fatal(self, monkeypatch):
        """The probe runs outside every retry ladder, so a blip used to end a run."""
        calls = _probe_recorder(monkeypatch, fail_first=1)
        _vpn_preflight(MIRROR, pause=0)
        assert len(calls) == 2

    def test_the_attempts_are_bounded(self, monkeypatch):
        calls = _probe_recorder(monkeypatch, fail_first=99)
        with pytest.raises(ConnectionError):
            _vpn_preflight(MIRROR, pause=0)
        assert len(calls) == _PREFLIGHT_ATTEMPTS

    def test_the_pause_between_attempts_is_skipped_on_the_last_one(self, monkeypatch):
        """``attempts`` pauses would add a second of latency to every failure."""
        _probe_recorder(monkeypatch, fail_first=99)
        pauses: list[float] = []
        with pytest.raises(ConnectionError):
            _vpn_preflight(MIRROR, attempts=3, pause=1.0, sleep=pauses.append)
        assert len(pauses) == 2

    def test_preflight_false_makes_no_connection_at_all(self, monkeypatch):
        calls = _probe_recorder(monkeypatch)
        get_kit_model("kit.x", api_key="sk-test", base_url=MIRROR, preflight=False)
        assert calls == []


# ---------------------------------------------------------------------------
# Transport defaults
# ---------------------------------------------------------------------------

class TestTimeout:
    def test_the_default_is_600_seconds(self):
        model = get_kit_model("kit.x", api_key="sk-test", preflight=False)
        assert model.request_timeout == 600

    def test_an_explicit_timeout_wins(self):
        model = get_kit_model("kit.x", api_key="sk-test", preflight=False, timeout=30)
        assert model.request_timeout == 30
