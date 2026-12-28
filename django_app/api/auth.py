"""
Authentication and Role-Based Access Control helpers for PromptGuard 2.0 (Phase 4).

Uses Django's built-in User/Group authentication plus hashed API tokens
(Authorization: Bearer <token> or X-API-Key header; never query strings).
"""

import hashlib
import secrets
from typing import Optional, Tuple

from django.conf import settings
from django.utils import timezone

from .models import PromptGuardAPIToken

ROLE_USER = "USER"
ROLE_ADMIN = "ADMIN"
ROLE_RESEARCH_OPERATOR = "RESEARCH_OPERATOR"


def hash_api_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_api_token(user, name: str = "default") -> Tuple[PromptGuardAPIToken, str]:
    raw = f"pg_{secrets.token_urlsafe(32)}"
    obj = PromptGuardAPIToken.objects.create(
        user=user,
        name=name[:64],
        token_prefix=raw[:12],
        token_hash=hash_api_token(raw),
        is_active=True,
    )
    return obj, raw


def revoke_api_token(token_obj: PromptGuardAPIToken) -> None:
    token_obj.is_active = False
    token_obj.revoked_at = timezone.now()
    token_obj.save(update_fields=["is_active", "revoked_at"])


def get_user_role(user) -> str:
    if user is None or not getattr(user, "is_authenticated", False):
        return "ANONYMOUS"
    if getattr(user, "is_superuser", False) or user.groups.filter(name=ROLE_ADMIN).exists():
        return ROLE_ADMIN
    if user.groups.filter(name=ROLE_RESEARCH_OPERATOR).exists():
        return ROLE_RESEARCH_OPERATOR
    return ROLE_USER


def authenticate_request(request) -> Tuple[Optional[object], str, bool]:
    """
    Resolve (user, role, authenticated) from Django session or header API token.
    Query-string credentials are explicitly rejected.
    """
    # Never accept credentials in query strings
    if "api_key" in request.GET or "token" in request.GET:
        return None, "ANONYMOUS", False

    if hasattr(request, "user") and getattr(request.user, "is_authenticated", False):
        return request.user, get_user_role(request.user), True

    auth_header = request.META.get("HTTP_AUTHORIZATION", "")
    raw_token = ""
    if auth_header.lower().startswith("bearer "):
        raw_token = auth_header[7:].strip()
    elif request.META.get("HTTP_X_API_KEY"):
        raw_token = request.META.get("HTTP_X_API_KEY", "").strip()

    if raw_token:
        t_hash = hash_api_token(raw_token)
        tok = (
            PromptGuardAPIToken.objects
            .select_related("user")
            .filter(token_hash=t_hash, is_active=True)
            .first()
        )
        if tok is not None and tok.user.is_active:
            request._pg_token_auth = True
            return tok.user, get_user_role(tok.user), True

    if not getattr(settings, "PROMPTGUARD_REQUIRE_AUTH", True):
        # Legacy isolated test fixture mode only
        return None, ROLE_USER, True

    return None, "ANONYMOUS", False
