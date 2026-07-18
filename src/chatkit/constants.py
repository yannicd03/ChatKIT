"""Single source of truth for KIT endpoint constants and API-key resolution.

Shared by the raw OpenAI-SDK surface (:mod:`chatkit.raw`) and the LangChain
``ChatKIT`` model (:mod:`chatkit.client`) so the two paths can never drift.
Importing this module never requires ``openai``, ``httpx``, or ``langchain`` —
it is pure stdlib, safe to import from anywhere in the package (including at
top-level ``chatkit/__init__.py`` import time).
"""

from __future__ import annotations

import os
from typing import Optional

#: Default base URL for the KIT ki-toolbox OpenAI-compatible endpoint.
#: Overridable via env so the same code serves a mirror/self-hosted KIT gateway.
KIT_BASE_URL = os.environ.get("KIT_BASE_URL", "https://ki-toolbox.scc.kit.edu/api/v1")
#: Host used for the fail-fast VPN reachability preflight (LangChain path only;
#: see :func:`chatkit.client._vpn_preflight`).
KIT_VPN_HOST = "ki-toolbox.scc.kit.edu"
#: Environment variable read for the API key when one isn't passed explicitly.
KIT_API_KEY_ENV = "KIT_API_KEY"
#: Default KIT model id for the raw-SDK surface's ``kit_chat_create()``.
DEFAULT_KIT_MODEL = os.environ.get("KIT_DEFAULT_MODEL", "kit.qwen3.5-397b-A17b")


def kit_api_key(explicit: Optional[str] = None) -> str:
    """Resolve the KIT API key: explicit arg > ``KIT_API_KEY`` env. Raises if unset."""
    key = explicit or os.environ.get(KIT_API_KEY_ENV)
    if not key:
        raise KeyError(
            f"{KIT_API_KEY_ENV} is not set and no api_key was passed to ChatKIT/kit_client."
        )
    return key
