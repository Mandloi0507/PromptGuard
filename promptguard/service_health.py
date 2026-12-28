"""
Service health and availability registry for PromptGuard 2.0 (Phase 4).

Tracks component availability without issuing unnecessary external API probes.
Health states: AVAILABLE, UNAVAILABLE, UNKNOWN, DEGRADED.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
from typing import Any, Dict, Optional


class HealthStatus:
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    UNKNOWN = "UNKNOWN"
    DEGRADED = "DEGRADED"


REQUIRED_COMPONENTS = (
    "local_ml",
    "calibration",
    "pattern_detector",
    "gemini_external",
    "session_store",
    "authorization",
    "output_scanner",
    "downstream_llm",
)


@dataclass
class ComponentHealth:
    status: str = HealthStatus.UNKNOWN
    reason: str = "not_yet_observed"
    updated_at: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "status": self.status,
            "reason": self.reason,
            "updated_at": self.updated_at,
        }


class ServiceHealthRegistry:
    """Thread-safe health tracker updated passively from actual request execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        now = datetime.now(timezone.utc).isoformat()
        self._states: Dict[str, ComponentHealth] = {
            comp: ComponentHealth(status=HealthStatus.UNKNOWN, reason="initial_state", updated_at=now)
            for comp in REQUIRED_COMPONENTS
        }
        # Pattern detector and authorization are in-process deterministic modules
        self._states["pattern_detector"] = ComponentHealth(
            status=HealthStatus.AVAILABLE, reason="deterministic_in_process", updated_at=now
        )
        self._states["authorization"] = ComponentHealth(
            status=HealthStatus.AVAILABLE, reason="policy_engine_ready", updated_at=now
        )

    def record(self, component: str, status: str, reason: str = "") -> None:
        if component not in self._states:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._states[component] = ComponentHealth(
                status=status,
                reason=reason or status.lower(),
                updated_at=now,
            )

    def get(self, component: str) -> ComponentHealth:
        with self._lock:
            return self._states.get(component, ComponentHealth())

    def snapshot(self) -> Dict[str, Dict[str, str]]:
        with self._lock:
            return {k: v.to_dict() for k, v in self._states.items()}


_SHARED_HEALTH = ServiceHealthRegistry()


def get_shared_health_registry() -> ServiceHealthRegistry:
    return _SHARED_HEALTH
