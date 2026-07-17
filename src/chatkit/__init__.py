"""ChatKIT — a hardened LangChain chat model for the KIT ki-toolbox endpoint.

Folds every lesson learned about serving open models through KIT's vLLM
OpenAI-compatible endpoint into one reusable ``ChatOpenAI`` subclass:

    from chatkit import get_kit_model

    llm = get_kit_model("kit.qwen3.5-397b-A17b")
    llm.invoke("Hello!")

See the module docstrings for the individual mechanisms:
  * :mod:`chatkit.normalizer` — strict vLLM chat-template message repair.
  * :mod:`chatkit.tool_call_parsers` — inline tool-call salvage.
  * :mod:`chatkit.client` — the ``ChatKIT`` model + ``get_kit_model`` factory.
"""
from .client import (
    KIT_API_KEY_ENV,
    KIT_BASE_URL,
    KIT_VPN_HOST,
    get_kit_model,
    make_chat_kit_class,
)
from .normalizer import normalize_kit_messages
from .tool_call_parsers import salvage_tool_calls

__all__ = [
    "get_kit_model",
    "make_chat_kit_class",
    "normalize_kit_messages",
    "salvage_tool_calls",
    "KIT_BASE_URL",
    "KIT_VPN_HOST",
    "KIT_API_KEY_ENV",
]

__version__ = "0.1.0"
