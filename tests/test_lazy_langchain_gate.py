"""Tests for chatkit's core/langchain split at the package top level.

``import chatkit`` must always succeed without langchain installed (core deps:
openai + httpx only). The langchain-dependent names are resolved lazily via
module ``__getattr__`` and, when langchain-core/-openai isn't installed, raise a
clear ``ImportError`` pointing at the ``chatkit[langchain]`` extra rather than a
bare ``ModuleNotFoundError`` deep in an import chain.
"""

from __future__ import annotations

import pytest

import chatkit

_LANGCHAIN_NAMES = [
    "get_kit_model",
    "make_chat_kit_class",
    "normalize_kit_messages",
    "salvage_tool_calls",
    "ChatKIT",
]


def test_core_names_are_always_importable():
    # These must not require langchain to resolve.
    assert chatkit.kit_client is not None
    assert chatkit.kit_chat_create is not None
    assert chatkit.kit_api_key is not None
    assert chatkit.TransientRetry is not None
    assert chatkit.create_with_retry is not None
    assert chatkit.is_transient_error is not None
    assert chatkit.KIT_BASE_URL
    assert chatkit.KIT_API_KEY_ENV == "KIT_API_KEY"


def test_all_lists_both_core_and_langchain_names():
    for name in ["kit_client", "kit_chat_create", "TransientRetry", *_LANGCHAIN_NAMES]:
        assert name in chatkit.__all__


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute"):
        _ = chatkit.this_name_does_not_exist


@pytest.mark.parametrize("name", _LANGCHAIN_NAMES)
def test_langchain_names_resolve_or_raise_helpful_error(name):
    """Either langchain is installed and the name resolves, or it isn't and we
    get a clear ImportError naming the `chatkit[langchain]` extra (never a bare
    ModuleNotFoundError for langchain_core/langchain_openai)."""
    try:
        import langchain_openai  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"chatkit\[langchain\]"):
            getattr(chatkit, name)
    else:  # pragma: no cover - exercised only when the optional dep is present
        assert getattr(chatkit, name) is not None
