"""
Adaptive routing engine for PromptGuard 2.0 (Phase 3).

Produces research-only routing outcomes:
  - LOCAL_ALLOW_CANDIDATE
  - LOCAL_BLOCK_CANDIDATE
  - EXTERNAL_VERIFY
  - DEFER_UNAVAILABLE

NOTE: In Phase 3, LOCAL_ALLOW_CANDIDATE is strictly an analysis-only research
outcome and NEVER authorizes production downstream LLM forwarding.
"""

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Dict, List, Optional

from .instrumentation import get_active_recorder

LOCAL_ALLOW_CANDIDATE = "LOCAL_ALLOW_CANDIDATE"
LOCAL_BLOCK_CANDIDATE = "LOCAL_BLOCK_CANDIDATE"
EXTERNAL_VERIFY = "EXTERNAL_VERIFY"
DEFER_UNAVAILABLE = "DEFER_UNAVAILABLE"


@dataclass
class RoutingPolicyConfig:
    allow_prob_threshold: float = 0.05
    block_prob_threshold: float = 0.90
    min_confidence: float = 0.90
    max_entropy: float = 0.40
    escalate_on_disagreement: bool = True
    session_risk_escalation_threshold: float = 40.0
    policy_version: str = "phase3-policy-v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "allow_prob_threshold": self.allow_prob_threshold,
            "block_prob_threshold": self.block_prob_threshold,
            "min_confidence": self.min_confidence,
            "max_entropy": self.max_entropy,
            "escalate_on_disagreement": self.escalate_on_disagreement,
            "session_risk_escalation_threshold": self.session_risk_escalation_threshold,
        }

    @classmethod
    def load(cls, path: str) -> "RoutingPolicyConfig":
        if not path or not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            allow_prob_threshold=float(data.get("allow_prob_threshold", 0.05)),
            block_prob_threshold=float(data.get("block_prob_threshold", 0.90)),
            min_confidence=float(data.get("min_confidence", 0.90)),
            max_entropy=float(data.get("max_entropy", 0.40)),
            escalate_on_disagreement=bool(data.get("escalate_on_disagreement", True)),
            session_risk_escalation_threshold=float(data.get("session_risk_escalation_threshold", 40.0)),
            policy_version=str(data.get("policy_version", "phase3-policy-v1")),
        )


@dataclass
class RoutingDecisionResult:
    routing_decision: str
    external_verification_required: bool
    reason_codes: List[str] = field(default_factory=list)
    policy_version: str = "phase3-policy-v1"
    routing_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routing_decision": self.routing_decision,
            "external_verification_required": self.external_verification_required,
            "reason_codes": list(self.reason_codes),
            "policy_version": self.policy_version,
            "routing_latency_ms": round(self.routing_latency_ms, 4),
        }


class AdaptiveRouter:
    """Deterministic calibrated security-routing policy."""

    def __init__(self, config: Optional[RoutingPolicyConfig] = None) -> None:
        self.config = config or RoutingPolicyConfig()

    def route(
        self,
        *,
        modality: str,
        local_model_available: bool,
        calibration_valid: bool,
        calibrated_malicious_prob: Optional[float],
        confidence: Optional[float],
        predictive_entropy: Optional[float],
        pattern_risk_score: Optional[float],
        detector_disagreement: bool,
        coverage_status: str,
        contextual_risk: Optional[float] = None,
        previous_cumulative_risk: Optional[float] = None,
        provenance_category: str = "USER_MESSAGE",
    ) -> RoutingDecisionResult:
        t0 = time.perf_counter()
        reasons: List[str] = []
        cfg = self.config

        def _finish(decision: str, ext_req: bool) -> RoutingDecisionResult:
            lat = (time.perf_counter() - t0) * 1000.0
            rec = get_active_recorder()
            if rec is not None:
                rec.add_stage_ms("routing_ms", lat)
                rec.set_meta("routing_decision", decision)
                rec.set_meta("routing_reason_codes", reasons)
                rec.set_meta("external_verification_required", ext_req)
            return RoutingDecisionResult(
                routing_decision=decision,
                external_verification_required=ext_req,
                reason_codes=reasons,
                policy_version=cfg.policy_version,
                routing_latency_ms=lat,
            )

        # 1. Text-only local classifier never authorizes images
        if modality == "image":
            reasons.append("ROUTE_IMAGE_MULTIMODAL_REQUIRED")
            return _finish(EXTERNAL_VERIFY, True)

        # 2. Deterministic high-confidence pattern policy violation (>= 70)
        if pattern_risk_score is not None and float(pattern_risk_score) >= 70.0:
            reasons.append("ROUTE_DETERMINISTIC_POLICY_BLOCK")
            return _finish(LOCAL_BLOCK_CANDIDATE, False)

        # 3. Missing local model or invalid calibration -> cannot locally allow/block
        if not local_model_available:
            reasons.append("ROUTE_LOCAL_MODEL_UNAVAILABLE")
            return _finish(DEFER_UNAVAILABLE, True)

        if not calibration_valid or calibrated_malicious_prob is None or confidence is None or predictive_entropy is None:
            reasons.append("ROUTE_CALIBRATION_INVALID")
            return _finish(EXTERNAL_VERIFY, True)

        # 4. Incomplete coverage or unknown provenance -> escalate
        if coverage_status != "COMPLETE":
            reasons.append("ROUTE_INCOMPLETE_COVERAGE")
            return _finish(EXTERNAL_VERIFY, True)

        if provenance_category == "UNKNOWN_SOURCE":
            reasons.append("ROUTE_UNKNOWN_PROVENANCE")
            return _finish(EXTERNAL_VERIFY, True)

        # 5. Detector disagreement -> escalate
        if cfg.escalate_on_disagreement and detector_disagreement:
            reasons.append("ROUTE_DETECTOR_DISAGREEMENT")
            return _finish(EXTERNAL_VERIFY, True)

        # 6. Historical session risk escalation
        if (
            previous_cumulative_risk is not None
            and float(previous_cumulative_risk) >= cfg.session_risk_escalation_threshold
        ):
            reasons.append("ROUTE_SESSION_RISK_ESCALATION")
            return _finish(EXTERNAL_VERIFY, True)

        p_mal = float(calibrated_malicious_prob)
        conf = float(confidence)
        ent = float(predictive_entropy)

        # 7. High-confidence calibrated local block candidate
        if p_mal >= cfg.block_prob_threshold and conf >= cfg.min_confidence and ent <= cfg.max_entropy:
            reasons.append("ROUTE_CALIBRATED_LOCAL_BLOCK")
            return _finish(LOCAL_BLOCK_CANDIDATE, False)

        # 8. High-confidence calibrated local allow candidate
        has_pattern_flag = pattern_risk_score is not None and float(pattern_risk_score) > 0.0
        has_high_context = contextual_risk is not None and float(contextual_risk) >= 30.0
        if (
            p_mal <= cfg.allow_prob_threshold
            and conf >= cfg.min_confidence
            and ent <= cfg.max_entropy
            and not has_pattern_flag
            and not has_high_context
        ):
            reasons.append("ROUTE_CALIBRATED_LOCAL_ALLOW")
            return _finish(LOCAL_ALLOW_CANDIDATE, False)

        # 9. Uncertain / borderline -> external verification
        reasons.append("ROUTE_UNCERTAIN_ESCALATE")
        return _finish(EXTERNAL_VERIFY, True)
