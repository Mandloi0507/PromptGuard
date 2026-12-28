"""
Cumulative conversation-risk engine for PromptGuard 2.0 (Phase 2).

Implements the exponentially weighted cumulative risk formulation:
    C_t = lambda * C_previous + (1 - lambda) * R_t
    R_combined = max(R_context, C_t)

NOTE: Both C_t and R_combined are shadow-mode experimental indicators in
Phase 2 and must not independently weaken enforcement or authorize forwarding.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any, Dict, Optional

from .instrumentation import get_active_recorder

DEFAULT_SESSION_RISK_LAMBDA = 0.6
DEFAULT_SESSION_RISK_TTL_SECONDS = 3600


def clip_risk(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 4)


def validate_lambda(lam: float) -> float:
    val = float(lam)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"session_risk_lambda must be in [0.0, 1.0], got {val}")
    return val


def compute_cumulative_risk(
    c_previous: float,
    r_t: float,
    lam: float = DEFAULT_SESSION_RISK_LAMBDA,
) -> float:
    """Compute C_t = clip(lambda * C_previous + (1 - lambda) * R_t, 0, 100)."""
    lam_val = validate_lambda(lam)
    prev = clip_risk(c_previous)
    curr = clip_risk(r_t)
    return clip_risk(lam_val * prev + (1.0 - lam_val) * curr)


def compute_combined_risk(
    r_context: Optional[float],
    c_t: Optional[float],
) -> Optional[float]:
    """Compute R_combined = max(R_context, C_t), preserving non-None evidence."""
    vals = [clip_risk(v) for v in (r_context, c_t) if v is not None]
    return max(vals) if vals else None


@dataclass
class SessionRiskUpdate:
    session_id: str
    current_local_risk: Optional[float]
    current_context_risk: Optional[float]
    previous_cumulative_risk: Optional[float]
    updated_cumulative_risk: Optional[float]
    combined_risk_indicator: Optional[float]
    lambda_used: float
    turn_count: int = 0
    duplicate_event_skipped: bool = False
    session_expired_reset: bool = False
    available: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "current_local_risk": self.current_local_risk,
            "current_context_risk": self.current_context_risk,
            "previous_cumulative_risk": self.previous_cumulative_risk,
            "updated_cumulative_risk": self.updated_cumulative_risk,
            "combined_risk_indicator": self.combined_risk_indicator,
            "lambda_used": self.lambda_used,
            "turn_count": self.turn_count,
            "duplicate_event_skipped": self.duplicate_event_skipped,
            "session_expired_reset": self.session_expired_reset,
            "available": self.available,
            "error_message": self.error_message,
        }


class InMemorySessionRiskStore:
    """Thread-safe in-memory session risk store for standalone library & benchmarks."""

    def __init__(
        self,
        lam: float = DEFAULT_SESSION_RISK_LAMBDA,
        ttl_seconds: int = DEFAULT_SESSION_RISK_TTL_SECONDS,
    ) -> None:
        self.lam = validate_lambda(lam)
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1")
        self.ttl_seconds = int(ttl_seconds)
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def peek_previous_risk(self, session_id: str) -> Optional[float]:
        if not session_id:
            return None
        now = datetime.now(timezone.utc)
        with self._lock:
            state = self._sessions.get(session_id)
            if not state or state["expires_at"] <= now:
                return None
            return float(state["cumulative_risk"])

    def update(
        self,
        *,
        session_id: str,
        event_id: str,
        current_local_risk: Optional[float],
        current_context_risk: Optional[float],
    ) -> SessionRiskUpdate:
        if not session_id:
            return SessionRiskUpdate(
                session_id="",
                current_local_risk=current_local_risk,
                current_context_risk=current_context_risk,
                previous_cumulative_risk=None,
                updated_cumulative_risk=None,
                combined_risk_indicator=current_context_risk,
                lambda_used=self.lam,
                available=False,
                error_message="No session_id provided.",
            )

        now = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        with self._lock:
            state = self._sessions.get(session_id)
            expired_reset = False
            if state is not None and state["expires_at"] <= now:
                state = None
                expired_reset = True

            if state is None:
                c_prev = 0.0
                turn_count = 0
                last_event_id = ""
            else:
                c_prev = float(state["cumulative_risk"])
                turn_count = int(state["turn_count"])
                last_event_id = str(state["last_event_id"])

            if event_id and event_id == last_event_id:
                combined = compute_combined_risk(current_context_risk, c_prev)
                return SessionRiskUpdate(
                    session_id=session_id,
                    current_local_risk=current_local_risk,
                    current_context_risk=current_context_risk,
                    previous_cumulative_risk=c_prev,
                    updated_cumulative_risk=c_prev,
                    combined_risk_indicator=combined,
                    lambda_used=self.lam,
                    turn_count=turn_count,
                    duplicate_event_skipped=True,
                    session_expired_reset=expired_reset,
                    available=True,
                )

            if current_context_risk is None:
                # Preserve previous cumulative risk without fabricating turn risk
                c_t = c_prev
                new_turn_count = turn_count
            else:
                c_t = compute_cumulative_risk(c_prev, current_context_risk, self.lam)
                new_turn_count = turn_count + 1

            combined = compute_combined_risk(current_context_risk, c_t)
            self._sessions[session_id] = {
                "cumulative_risk": c_t,
                "previous_turn_risk": current_context_risk if current_context_risk is not None else c_prev,
                "turn_count": new_turn_count,
                "last_event_id": event_id or "",
                "expires_at": now + timedelta(seconds=self.ttl_seconds),
            }

        rec = get_active_recorder()
        if rec is not None:
            rec.add_stage_ms("session_risk_calc_ms", (time.perf_counter() - t0) * 1000.0)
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
            lambda_used=self.lam,
            turn_count=new_turn_count,
            duplicate_event_skipped=False,
            session_expired_reset=expired_reset,
            available=True,
        )
