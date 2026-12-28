"""
Operating-mode state machine for PromptGuard 2.0 (Phase 4).

Modes:
  - FULL:      Local detection, valid calibration, authorization, and external
               verification are available.
  - DEGRADED:  External Gemini verification is unavailable, while local ML,
               valid calibration, pattern detector, and authorization remain operational.
  - EMERGENCY: Any mandatory local safety or authorization component is unavailable.
               All downstream forwarding is disabled.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
from typing import Any, Dict, List, Optional

from .service_health import HealthStatus


class OperatingMode:
    FULL = "FULL"
    DEGRADED = "DEGRADED"
    EMERGENCY = "EMERGENCY"


@dataclass
class OperatingModeDecision:
    mode: str
    reason: str
    missing_mandatory: List[str]
    external_available: bool
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "missing_mandatory": list(self.missing_mandatory),
            "external_available": self.external_available,
            "timestamp": self.timestamp,
        }


_TRANSITION_LOCK = threading.Lock()
_LAST_MODE: Optional[str] = None
_TRANSITION_LOG: List[Dict[str, Any]] = []


def determine_operating_mode(
    health_snapshot: Dict[str, Dict[str, str]],
    *,
    require_calibration: bool = True,
) -> OperatingModeDecision:
    """
    Derive operating mode strictly from verified component health states.
    User-supplied parameters cannot relax the operating mode.
    """
    global _LAST_MODE
    now = datetime.now(timezone.utc).isoformat()

    mandatory = ["local_ml", "pattern_detector", "authorization"]
    if require_calibration:
        mandatory.append("calibration")

    missing_mandatory = [
        c for c in mandatory
        if health_snapshot.get(c, {}).get("status") == HealthStatus.UNAVAILABLE
    ]

    ext_status = health_snapshot.get("gemini_external", {}).get("status", HealthStatus.UNKNOWN)
    ext_available = ext_status != HealthStatus.UNAVAILABLE

    if missing_mandatory:
        mode = OperatingMode.EMERGENCY
        reason = f"mandatory_components_unavailable: {', '.join(missing_mandatory)}"
    elif not ext_available:
        mode = OperatingMode.DEGRADED
        reason = f"external_verifier_unavailable: {health_snapshot.get('gemini_external', {}).get('reason', 'unavailable')}"
    else:
        mode = OperatingMode.FULL
        reason = "all_required_components_operational"

    with _TRANSITION_LOCK:
        if _LAST_MODE != mode:
            _TRANSITION_LOG.append({
                "from_mode": _LAST_MODE,
                "to_mode": mode,
                "reason": reason,
                "timestamp": now,
            })
            if len(_TRANSITION_LOG) > 100:
                del _TRANSITION_LOG[:-100]
            _LAST_MODE = mode

    return OperatingModeDecision(
        mode=mode,
        reason=reason,
        missing_mandatory=missing_mandatory,
        external_available=ext_available,
        timestamp=now,
    )


def get_mode_transitions() -> List[Dict[str, Any]]:
    with _TRANSITION_LOCK:
        return list(_TRANSITION_LOG)
