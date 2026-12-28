"""
Hardened transactional persistence service for SessionSecurityState (Phase 4).

Uses:
  - Authenticated owner binding & cross-user ownership checks.
  - ProcessedSessionEvent table for immediate and delayed duplicate detection.
  - Optimistic concurrency control (version field) with bounded retries on
    transient SQLite OperationalError lock errors.
"""

from datetime import timedelta
import time
from typing import Optional, Tuple

from django.conf import settings
from django.db import IntegrityError, OperationalError, transaction
from django.utils import timezone

from promptguard.instrumentation import get_active_recorder
from promptguard.session_risk import (
    DEFAULT_SESSION_RISK_LAMBDA,
    DEFAULT_SESSION_RISK_TTL_SECONDS,
    SessionRiskUpdate,
    compute_combined_risk,
    compute_cumulative_risk,
    validate_lambda,
)
from .models import ProcessedSessionEvent, SessionSecurityState


def verify_session_ownership(session_id: str, user) -> Tuple[bool, str]:
    """
    Verify whether `user` owns `session_id` (or if session is new).
    Legacy unauthenticated sessions (owner=None) are NOT claimable by arbitrary users
    when PROMPTGUARD_REQUIRE_AUTH=True.
    """
    if not session_id:
        return True, "no_session"
    state = SessionSecurityState.objects.filter(session_id=session_id).first()
    if state is None:
        return True, "new_session"
    if not getattr(settings, "PROMPTGUARD_REQUIRE_AUTH", True):
        return True, "auth_disabled_fixture"
    if user is None or not getattr(user, "is_authenticated", False):
        return False, "unauthenticated_session_access"
    if state.owner_id is None:
        return False, "legacy_unowned_session"
    if state.owner_id != user.id:
        return False, "cross_user_session_denied"
    return True, "owner_verified"


def get_previous_session_risk(session_id: str, user=None) -> Optional[float]:
    """Retrieve active (non-expired) previous cumulative risk if ownership is valid."""
    if not session_id:
        return None
    t0 = time.perf_counter()
    rec = get_active_recorder()
    try:
        ok, _ = verify_session_ownership(session_id, user)
        if not ok:
            return None
        state = SessionSecurityState.objects.filter(session_id=session_id).first()
        if state is None or state.expires_at <= timezone.now():
            return None
        return float(state.cumulative_risk)
    except Exception:
        return None
    finally:
        if rec is not None:
            rec.add_stage_ms("session_state_retrieval_ms", (time.perf_counter() - t0) * 1000.0)


def update_session_risk_state(
    *,
    session_id: str,
    event_id: str,
    current_local_risk: Optional[float],
    current_context_risk: Optional[float],
    user=None,
    principal: str = "",
    max_retries: int = 3,
) -> SessionRiskUpdate:
    """
    Hardened session-state update with ownership check, delayed-duplicate
    guard (ProcessedSessionEvent), and optimistic CAS retries.
    """
    lam = validate_lambda(
        getattr(settings, "PROMPTGUARD_SESSION_RISK_LAMBDA", DEFAULT_SESSION_RISK_LAMBDA)
    )
    ttl_seconds = int(
        getattr(settings, "PROMPTGUARD_SESSION_RISK_TTL_SECONDS", DEFAULT_SESSION_RISK_TTL_SECONDS)
    )
    if not session_id:
        return SessionRiskUpdate(
            session_id="",
            current_local_risk=current_local_risk,
            current_context_risk=current_context_risk,
            previous_cumulative_risk=None,
            updated_cumulative_risk=None,
            combined_risk_indicator=current_context_risk,
            lambda_used=lam,
            available=False,
            error_message="No session_id available.",
        )

    ok_owner, owner_reason = verify_session_ownership(session_id, user)
    if not ok_owner:
        return SessionRiskUpdate(
            session_id=session_id,
            current_local_risk=current_local_risk,
            current_context_risk=current_context_risk,
            previous_cumulative_risk=None,
            updated_cumulative_risk=None,
            combined_risk_indicator=current_context_risk,
            lambda_used=lam,
            available=False,
            error_message=owner_reason,
        )

    rec = get_active_recorder()
    owner_id = user.id if (user is not None and getattr(user, "is_authenticated", False)) else None
    principal_str = (getattr(user, "username", "") if owner_id else principal)[:128]

    for attempt in range(max_retries + 1):
        t_calc_start = time.perf_counter()
        now = timezone.now()
        new_expires_at = now + timedelta(seconds=ttl_seconds)
        try:
            with transaction.atomic():
                # 1. Immediate or delayed duplicate check (inner savepoint)
                if event_id:
                    try:
                        with transaction.atomic():
                            ProcessedSessionEvent.objects.create(
                                session_id=session_id,
                                event_id=event_id[:64],
                            )
                    except IntegrityError:
                        existing = SessionSecurityState.objects.filter(session_id=session_id).first()
                        c_prev = float(existing.cumulative_risk) if existing else 0.0
                        t_cnt = int(existing.turn_count) if existing else 0
                        return SessionRiskUpdate(
                            session_id=session_id,
                            current_local_risk=current_local_risk,
                            current_context_risk=current_context_risk,
                            previous_cumulative_risk=c_prev,
                            updated_cumulative_risk=c_prev,
                            combined_risk_indicator=compute_combined_risk(current_context_risk, c_prev),
                            lambda_used=lam,
                            turn_count=t_cnt,
                            duplicate_event_skipped=True,
                            available=True,
                        )

                state = SessionSecurityState.objects.filter(session_id=session_id).first()
                expired_reset = False
                if state is not None and state.expires_at <= now:
                    expired_reset = True
                    c_prev = 0.0
                    turn_count = 0
                elif state is None:
                    c_prev = 0.0
                    turn_count = 0
                else:
                    c_prev = float(state.cumulative_risk)
                    turn_count = int(state.turn_count)

                if current_context_risk is None:
                    c_t = c_prev
                    new_turn_count = turn_count
                else:
                    c_t = compute_cumulative_risk(c_prev, current_context_risk, lam)
                    new_turn_count = turn_count + 1

                combined = compute_combined_risk(current_context_risk, c_t)
                calc_ms = (time.perf_counter() - t_calc_start) * 1000.0

                t_persist = time.perf_counter()
                if state is None:
                    SessionSecurityState.objects.create(
                        session_id=session_id,
                        owner_id=owner_id,
                        principal=principal_str,
                        cumulative_risk=c_t,
                        previous_turn_risk=current_context_risk if current_context_risk is not None else c_prev,
                        turn_count=new_turn_count,
                        version=1,
                        last_event_id=event_id[:64] if event_id else "",
                        model_config_version="phase4-v1",
                        expires_at=new_expires_at,
                    )
                else:
                    updated_rows = SessionSecurityState.objects.filter(
                        pk=state.pk,
                        version=state.version,
                    ).update(
                        cumulative_risk=c_t,
                        previous_turn_risk=current_context_risk if current_context_risk is not None else c_prev,
                        turn_count=new_turn_count,
                        version=state.version + 1,
                        last_event_id=event_id[:64] if event_id else "",
                        expires_at=new_expires_at,
                    )
                    if updated_rows == 0:
                        raise OperationalError("Optimistic concurrency conflict")
                persist_ms = (time.perf_counter() - t_persist) * 1000.0

            if rec is not None:
                rec.add_stage_ms("session_risk_calc_ms", calc_ms)
                rec.add_stage_ms("session_state_persistence_ms", persist_ms)
                rec.set_meta("previous_cumulative_risk", c_prev)
                rec.set_meta("updated_cumulative_risk", c_t)
                rec.set_meta("combined_risk_indicator", combined)
                rec.set_meta("session_turn_count", new_turn_count)

            return SessionRiskUpdate(
                session_id=session_id,
                current_local_risk=current_local_risk,
                current_context_risk=current_context_risk,
                previous_cumulative_risk=c_prev,
                updated_cumulative_risk=c_t,
                combined_risk_indicator=combined,
                lambda_used=lam,
                turn_count=new_turn_count,
                duplicate_event_skipped=False,
                session_expired_reset=expired_reset,
                available=True,
            )
        except OperationalError as e:
            if attempt < max_retries:
                time.sleep(0.01 * (attempt + 1))
                continue
            return SessionRiskUpdate(
                session_id=session_id,
                current_local_risk=current_local_risk,
                current_context_risk=current_context_risk,
                previous_cumulative_risk=None,
                updated_cumulative_risk=None,
                combined_risk_indicator=current_context_risk,
                lambda_used=lam,
                available=False,
                error_message=f"db_lock_retry_exhausted: {e}",
            )
        except Exception as e:
            return SessionRiskUpdate(
                session_id=session_id,
                current_local_risk=current_local_risk,
                current_context_risk=current_context_risk,
                previous_cumulative_risk=None,
                updated_cumulative_risk=None,
                combined_risk_indicator=current_context_risk,
                lambda_used=lam,
                available=False,
                error_message=str(e),
            )
