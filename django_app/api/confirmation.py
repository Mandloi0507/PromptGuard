"""
Cryptographically bound, one-time-use WARN/DEFER confirmation tokens (Phase 4).

Replaces unrestricted boolean `proceed_on_warn=True` with a Django-signed
token bound to principal, request_id, session_id, prompt_hash, llm_name,
capability, policy_version, and expiration, with nonce replay protection.
"""

from datetime import timedelta
import json
from typing import Optional, Tuple
import uuid

from django.core import signing
from django.db import IntegrityError, transaction
from django.utils import timezone

from .models import UsedConfirmationNonce

_SIGNER = signing.TimestampSigner(salt="promptguard.confirmation.v1")
DEFAULT_CONFIRMATION_TTL_SECONDS = 300


def issue_confirmation_token(
    *,
    user_id: Optional[int],
    request_id: str,
    session_id: str,
    prompt_hash: str,
    llm_name: str,
    capability: str,
    policy_version: str,
) -> str:
    payload = {
        "n": str(uuid.uuid4()),
        "u": user_id,
        "r": request_id,
        "s": session_id,
        "p": prompt_hash,
        "l": llm_name,
        "c": capability,
        "v": policy_version,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return _SIGNER.sign(raw)


def verify_and_consume_confirmation_token(
    token: str,
    *,
    user_id: Optional[int],
    session_id: str,
    prompt_hash: str,
    llm_name: str,
    capability: str,
    policy_version: str,
    max_age_seconds: int = DEFAULT_CONFIRMATION_TTL_SECONDS,
) -> Tuple[bool, str]:
    if not token or not isinstance(token, str):
        return False, "missing_confirmation_token"

    try:
        raw = _SIGNER.unsign(token, max_age=max_age_seconds)
        payload = json.loads(raw)
    except signing.SignatureExpired:
        return False, "confirmation_expired"
    except (signing.BadSignature, json.JSONDecodeError):
        return False, "confirmation_invalid_signature"

    if payload.get("u") != user_id:
        return False, "confirmation_principal_mismatch"
    if payload.get("s", "") != (session_id or ""):
        return False, "confirmation_session_mismatch"
    if payload.get("p") != prompt_hash:
        return False, "confirmation_prompt_mismatch"
    if payload.get("l") != llm_name:
        return False, "confirmation_provider_mismatch"
    if payload.get("c") != capability:
        return False, "confirmation_capability_mismatch"
    if payload.get("v") != policy_version:
        return False, "confirmation_policy_mismatch"

    nonce = str(payload.get("n", ""))
    if not nonce:
        return False, "confirmation_missing_nonce"

    try:
        with transaction.atomic():
            UsedConfirmationNonce.objects.create(
                nonce=nonce,
                user_id=user_id,
                expires_at=timezone.now() + timedelta(seconds=max_age_seconds),
            )
    except IntegrityError:
        return False, "confirmation_replayed"

    return True, "confirmation_valid"
