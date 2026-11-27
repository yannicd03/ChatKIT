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
#: Host used for the fail-fast reachability preflight (LangChain path only;
#: see :func:`chatkit.client._vpn_preflight`). The name is historical: the KIT
#: endpoint is public and needs no VPN, only the API key.
KIT_VPN_HOST = "ki-toolbox.scc.kit.edu"
#: Environment variable read for the API key when one isn't passed explicitly.
KIT_API_KEY_ENV = "KIT_API_KEY"
#: Default KIT model id for the raw-SDK surface's ``kit_chat_create()``.
#:
#: ``kit.deepseek-v4-flash`` because it is in the catalog as of 2026-09-20 (the
#: ``kit.*`` chat models that day: ``kit.deepseek-v4-flash``, ``kit.glm-5.3``,
#: ``kit.mistral-small-4-119b-a8b``) *and* because it has no separate
#: ``reasoning_content`` channel (see :mod:`chatkit.reasoning`) — so a raw-SDK
#: caller who never passes ``model=`` is not exposed by default to the
#: ``max_tokens`` starvation failure that channel causes.
#:
#: The KIT catalog churns: the previous default ``kit.qwen3.5-397b-A17b`` was
#: retired and every call without ``model=`` failed with "Model not found".
#: ``KIT_DEFAULT_MODEL`` exists for exactly that — pin a model without waiting
#: for a chatkit release.
DEFAULT_KIT_MODEL = os.environ.get("KIT_DEFAULT_MODEL", "kit.deepseek-v4-flash")


def kit_api_key(explicit: Optional[str] = None) -> str:
    """Resolve the KIT API key: explicit arg > ``KIT_API_KEY`` env. Raises if unset."""
    key = explicit or os.environ.get(KIT_API_KEY_ENV)
    if not key:
        raise KeyError(
            f"{KIT_API_KEY_ENV} is not set and no api_key was passed to ChatKIT/kit_client."
        )
    return key
