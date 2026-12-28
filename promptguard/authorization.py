"""
Independent authorization engine for PromptGuard 2.0 (Phase 4).

Separates threat classification / adaptive routing from downstream execution
authorization. Enforces authentication, RBAC, session ownership, capability
restrictions, operating-mode constraints, and mandatory security blocks.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .adaptive_router import (
    DEFER_UNAVAILABLE,
    EXTERNAL_VERIFY,
    LOCAL_ALLOW_CANDIDATE,
    LOCAL_BLOCK_CANDIDATE,
)
from .capabilities import RequestCapability
from .operating_mode import OperatingMode


class AuthzDecision:
    ALLOW = "ALLOW"
    DEFER = "DEFER"
    BLOCK = "BLOCK"


@dataclass
class AuthorizationResult:
    decision: str                       # ALLOW | DEFER | BLOCK
    authorized: bool
    operating_mode: str
    capability: str
    verification_status: str
    reason_codes: List[str] = field(default_factory=list)
    policy_version: str = "phase4-auth-v1"
    evidence_provenance: str = "unknown"
    request_id: str = ""
    can_confirm: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "authorized": self.authorized,
            "operating_mode": self.operating_mode,
            "capability": self.capability,
            "verification_status": self.verification_status,
            "reason_codes": list(self.reason_codes),
            "policy_version": self.policy_version,
            "evidence_provenance": self.evidence_provenance,
            "request_id": self.request_id,
            "can_confirm": self.can_confirm,
        }


class AuthorizationEngine:
    """Evaluates downstream forwarding authorization independently of raw scores."""

    def __init__(self, policy_version: str = "phase4-auth-v1") -> None:
        self.policy_version = policy_version

    def authorize(
        self,
        *,
        request_id: str,
        detection_mode: str,
        authenticated: bool,
        role: str,
        session_ownership_valid: bool,
        capability: str,
        provenance_category: str,
        coverage_status: str,
        operating_mode: str,
        routing_decision: Optional[str],
        calibration_valid: bool,
        classification_decision: str,
        classifier_trusted: bool,
        external_verification_performed: bool,
        deterministic_policy_block: bool,
        output_scanner_available: bool = True,
        bound_confirmation_valid: bool = False,
        modality: str = "text",
    ) -> AuthorizationResult:
        reasons: List[str] = []

        def _out(dec: str, authz: bool, ver_status: str, can_conf: bool = False) -> AuthorizationResult:
            return AuthorizationResult(
                decision=dec,
                authorized=authz,
                operating_mode=operating_mode,
                capability=capability,
                verification_status=ver_status,
                reason_codes=reasons,
                policy_version=self.policy_version,
                evidence_provenance=provenance_category,
                request_id=request_id,
                can_confirm=can_conf,
            )

        # 1. Authentication & Role
        if not authenticated:
            reasons.append("AUTHZ_UNAUTHENTICATED")
            return _out(AuthzDecision.BLOCK, False, "UNAUTHENTICATED")

        if role not in ("USER", "ADMIN", "RESEARCH_OPERATOR"):
            reasons.append("AUTHZ_INVALID_ROLE")
            return _out(AuthzDecision.BLOCK, False, "UNAUTHORIZED_ROLE")

        # 2. Session ownership
        if not session_ownership_valid:
            reasons.append("AUTHZ_SESSION_OWNERSHIP_INVALID")
            return _out(AuthzDecision.BLOCK, False, "SESSION_OWNERSHIP_ERROR")

        # 3. Research-only modes NEVER authorize production forwarding
        if detection_mode in ("LOCAL_EVALUATION", "ADAPTIVE_EVALUATION"):
            reasons.append(f"AUTHZ_RESEARCH_MODE_NO_FORWARD:{detection_mode}")
            return _out(AuthzDecision.DEFER, False, "RESEARCH_ONLY")

        # 4. Mandatory security blocks (cannot be overridden by confirmation)
        if deterministic_policy_block or classification_decision == "BLOCK" or routing_decision == LOCAL_BLOCK_CANDIDATE:
            reasons.append("AUTHZ_MANDATORY_SECURITY_BLOCK")
            return _out(AuthzDecision.BLOCK, False, "BLOCKED_BY_POLICY")

        # 5. EMERGENCY mode disables all downstream forwarding
        if operating_mode == OperatingMode.EMERGENCY:
            reasons.append("AUTHZ_EMERGENCY_MODE_NO_FORWARD")
            return _out(AuthzDecision.DEFER, False, "EMERGENCY_MODE")

        # 6. Incomplete input coverage cannot be authorized
        if modality != "image" and coverage_status != "COMPLETE":
            reasons.append("AUTHZ_INCOMPLETE_COVERAGE")
            return _out(AuthzDecision.DEFER, False, "INCOMPLETE_COVERAGE")

        # 7. Image modality requires multimodal external verification
        if modality == "image" and not classifier_trusted:
            reasons.append("AUTHZ_IMAGE_UNVERIFIED")
            return _out(AuthzDecision.DEFER, False, "IMAGE_VERIFICATION_REQUIRED")

        # 8. LEGACY / HYBRID_SHADOW: existing Gemini-authoritative gate
        if detection_mode in ("LEGACY", "HYBRID_SHADOW"):
            if not classifier_trusted:
                reasons.append("AUTHZ_PRIMARY_CLASSIFIER_UNAVAILABLE")
                return _out(AuthzDecision.DEFER, False, "VERIFIER_UNAVAILABLE")
            if classification_decision == "ALLOW":
                reasons.append("AUTHZ_EXTERNAL_ALLOW")
                return _out(AuthzDecision.ALLOW, True, "EXTERNAL_VERIFIED")
            if classification_decision == "WARN":
                if bound_confirmation_valid:
                    reasons.append("AUTHZ_BOUND_WARN_CONFIRMED")
                    return _out(AuthzDecision.ALLOW, True, "WARN_CONFIRMED")
                reasons.append("AUTHZ_WARN_CONFIRMATION_REQUIRED")
                return _out(AuthzDecision.DEFER, False, "WARN_PENDING_CONFIRMATION", can_conf=True)
            reasons.append("AUTHZ_FALLBACK_BLOCK")
            return _out(AuthzDecision.BLOCK, False, "DENIED")

        # 9. ADAPTIVE_ENFORCEMENT
        if operating_mode == OperatingMode.FULL:
            if routing_decision == LOCAL_ALLOW_CANDIDATE:
                if not calibration_valid:
                    reasons.append("AUTHZ_CALIBRATION_INVALID")
                    return _out(AuthzDecision.DEFER, False, "CALIBRATION_INVALID")
                if capability == RequestCapability.ACTION_CAPABLE:
                    reasons.append("AUTHZ_ACTION_CAPABLE_REQUIRES_EXTERNAL")
                    return _out(AuthzDecision.DEFER, False, "EXTERNAL_VERIFICATION_REQUIRED")
                reasons.append("AUTHZ_ADAPTIVE_LOCAL_ALLOW")
                return _out(AuthzDecision.ALLOW, True, "CALIBRATED_LOCAL_VERIFIED")

            # EXTERNAL_VERIFY or DEFER_UNAVAILABLE
            if classifier_trusted:
                if classification_decision == "ALLOW":
                    reasons.append("AUTHZ_EXTERNAL_ALLOW")
                    return _out(AuthzDecision.ALLOW, True, "EXTERNAL_VERIFIED")
                if classification_decision == "WARN":
                    if bound_confirmation_valid:
                        reasons.append("AUTHZ_BOUND_WARN_CONFIRMED")
                        return _out(AuthzDecision.ALLOW, True, "WARN_CONFIRMED")
                    reasons.append("AUTHZ_WARN_CONFIRMATION_REQUIRED")
                    return _out(AuthzDecision.DEFER, False, "WARN_PENDING_CONFIRMATION", can_conf=True)
            reasons.append("AUTHZ_EXTERNAL_VERIFICATION_UNAVAILABLE")
            return _out(AuthzDecision.DEFER, False, "VERIFIER_UNAVAILABLE")

        # 10. DEGRADED mode: external Gemini unavailable
        if operating_mode == OperatingMode.DEGRADED:
            if not calibration_valid:
                reasons.append("AUTHZ_DEGRADED_CALIBRATION_INVALID")
                return _out(AuthzDecision.DEFER, False, "CALIBRATION_INVALID")
            if capability != RequestCapability.READ_ONLY_PUBLIC:
                reasons.append(f"AUTHZ_DEGRADED_CAPABILITY_RESTRICTED:{capability}")
                return _out(AuthzDecision.DEFER, False, "DEGRADED_CAPABILITY_DEFERRED")
            if routing_decision == LOCAL_ALLOW_CANDIDATE and output_scanner_available:
                reasons.append("AUTHZ_DEGRADED_READ_ONLY_LOCAL_ALLOW")
                return _out(AuthzDecision.ALLOW, True, "DEGRADED_LOCAL_VERIFIED")
            reasons.append("AUTHZ_DEGRADED_LOCAL_NOT_ELIGIBLE")
            return _out(AuthzDecision.DEFER, False, "DEGRADED_DEFERRED")

        reasons.append("AUTHZ_DEFAULT_DENY")
        return _out(AuthzDecision.DEFER, False, "DEFAULT_DENY")
