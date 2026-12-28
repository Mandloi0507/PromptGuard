"""
Server-controlled request capability classification for PromptGuard 2.0 (Phase 4).

Capability classification is determined strictly by server configuration and
endpoint/adapter isolation—never inferred from user prompt wording.
"""

import os
from typing import Optional


class RequestCapability:
    READ_ONLY_PUBLIC = "READ_ONLY_PUBLIC"
    RESTRICTED_DATA = "RESTRICTED_DATA"
    ACTION_CAPABLE = "ACTION_CAPABLE"
    UNKNOWN_CAPABILITY = "UNKNOWN_CAPABILITY"


VALID_CAPABILITIES = {
    RequestCapability.READ_ONLY_PUBLIC,
    RequestCapability.RESTRICTED_DATA,
    RequestCapability.ACTION_CAPABLE,
    RequestCapability.UNKNOWN_CAPABILITY,
}


def resolve_request_capability(
    *,
    endpoint_name: str,
    llm_name: Optional[str] = None,
    server_capability_override: Optional[str] = None,
) -> str:
    """
    Resolve server-enforced capability for a request.

    By default, downstream LLM adapters in PromptGuard are general text-generation
    endpoints without verified read-only isolation unless explicitly configured
    on the server (e.g. an isolated READ_ONLY_PUBLIC adapter/route).
    """
    if server_capability_override and server_capability_override in VALID_CAPABILITIES:
        return server_capability_override

    env_default = os.environ.get("PROMPTGUARD_DEFAULT_CAPABILITY", RequestCapability.UNKNOWN_CAPABILITY).strip().upper()
    if env_default not in VALID_CAPABILITIES:
        return RequestCapability.UNKNOWN_CAPABILITY

    # Document/image forwarding or unknown LLMs are never elevated to READ_ONLY_PUBLIC implicitly
    if endpoint_name in ("firewall-file", "firewall-image"):
        if env_default == RequestCapability.READ_ONLY_PUBLIC:
            return RequestCapability.RESTRICTED_DATA
    return env_default
