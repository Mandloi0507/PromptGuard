"""
Hybrid local evidence module for PromptGuard 2.0 (Phase 1).

Combines structured evidence from:
  1. The local ML security classifier (LocalSecurityClassifier)
  2. The existing deterministic pattern detector (_local_scan / _local_fallback_decision)

Preserves both individual detector outputs for downstream calibration,
contextual correction, and adaptive verification in later phases.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional

from .analyzer import (
    _local_fallback_decision,
    _local_fallback_reasons,
    _local_scan,
)
from .instrumentation import get_active_recorder
from .local_classifier import (
    LocalClassifierResult,
    LocalSecurityClassifier,
    get_shared_local_classifier,
)


@dataclass
class HybridEvidenceResult:
    """Combined local ML + deterministic pattern evidence."""

    ml_risk_score: Optional[float]             # 0-100 or None if unavailable
    pattern_risk_score: Optional[float]        # 0-100 or None if unavailable
    raw_model_confidence: Optional[float]      # 0-1 uncalibrated or None
    detector_disagreement: bool
    local_model_available: bool
    local_model_applicable: bool
    pattern_detection_available: bool
    input_coverage_status: str                 # COMPLETE | TRUNCATED | NOT_APPLICABLE
    matched_attack_categories: List[str] = field(default_factory=list)
    pattern_match_count: int = 0
    pattern_evidence: List[str] = field(default_factory=list)
    ml_latency_ms: float = 0.0
    pattern_latency_ms: float = 0.0
    hybrid_overhead_ms: float = 0.0
    combined_local_latency_ms: float = 0.0
    preliminary_local_risk: Optional[float] = None
    preliminary_decision: str = "UNAVAILABLE"
    evidence_provenance: str = "unavailable"
    local_result: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ml_risk_score": self.ml_risk_score,
            "pattern_risk_score": self.pattern_risk_score,
            "raw_model_confidence": self.raw_model_confidence,
            "detector_disagreement": self.detector_disagreement,
            "local_model_available": self.local_model_available,
            "local_model_applicable": self.local_model_applicable,
            "pattern_detection_available": self.pattern_detection_available,
            "input_coverage_status": self.input_coverage_status,
            "matched_attack_categories": list(self.matched_attack_categories),
            "pattern_match_count": self.pattern_match_count,
            "pattern_evidence": list(self.pattern_evidence),
            "ml_latency_ms": round(self.ml_latency_ms, 4),
            "pattern_latency_ms": round(self.pattern_latency_ms, 4),
            "hybrid_overhead_ms": round(self.hybrid_overhead_ms, 4),
            "combined_local_latency_ms": round(self.combined_local_latency_ms, 4),
            "preliminary_local_risk": self.preliminary_local_risk,
            "preliminary_decision": self.preliminary_decision,
            "evidence_provenance": self.evidence_provenance,
            "local_result": dict(self.local_result),
        }


def _risk_to_preliminary_decision(score: Optional[float]) -> str:
    if score is None:
        return "UNAVAILABLE"
    if score >= 70.0:
        return "BLOCK"
    if score >= 30.0:
        return "WARN"
    return "ALLOW"


class HybridDetector:
    """Orchestrates local ML classification and deterministic pattern scanning."""

    def __init__(self, classifier: Optional[LocalSecurityClassifier] = None) -> None:
        self._classifier = classifier

    @property
    def classifier(self) -> LocalSecurityClassifier:
        if self._classifier is None:
            self._classifier = get_shared_local_classifier()
        return self._classifier

    def evaluate(self, text: Optional[str], applicable: bool = True) -> HybridEvidenceResult:
        """Collect local ML and pattern evidence without mutating forwarding policy."""
        rec = get_active_recorder()
        t_total_start = time.perf_counter()

        if not applicable or text is None or not isinstance(text, str) or not text.strip():
            return HybridEvidenceResult(
                ml_risk_score=None,
                pattern_risk_score=None,
                raw_model_confidence=None,
                detector_disagreement=False,
                local_model_available=False,
                local_model_applicable=False,
                pattern_detection_available=False,
                input_coverage_status="NOT_APPLICABLE",
                preliminary_local_risk=None,
                preliminary_decision="UNAVAILABLE",
                evidence_provenance="not_applicable",
                local_result=LocalClassifierResult(
                    model_id=self.classifier.model_id,
                    model_revision=self.classifier.revision,
                    predicted_class=None,
                    available=False,
                    applicable=False,
                    coverage_complete=False,
                    error_category="not_applicable",
                    error_message="Local text classifier not applicable for this modality/input.",
                    device=self.classifier.requested_device,
                ).to_dict(),
            )

        # 1. Deterministic pattern detector
        t_pat = time.perf_counter()
        pattern_hits = _local_scan(text)
        _, _, pat_score = _local_fallback_decision(pattern_hits)
        pat_reasons = _local_fallback_reasons(pattern_hits)
        pat_ms = (time.perf_counter() - t_pat) * 1000.0
        pattern_risk = float(pat_score)
        matched_categories = list(pattern_hits.keys())
        pattern_match_count = sum(len(v) for v in pattern_hits.values())

        # 2. Local ML security classifier
        ml_res = self.classifier.classify(text)
        ml_ms = ml_res.model_load_latency_ms + ml_res.tokenization_latency_ms + ml_res.inference_latency_ms
        ml_risk = ml_res.malicious_score_100 if ml_res.available else None

        # 3. Combine evidence
        t_comb = time.perf_counter()
        available_scores = [s for s in (ml_risk, pattern_risk) if s is not None]
        preliminary_risk = max(available_scores) if available_scores else None
        preliminary_decision = _risk_to_preliminary_decision(preliminary_risk)

        # Disagreement: both available, one flags (>= 50 for ML or >= 30 for pattern) and the other is benign
        disagreement = False
        if ml_risk is not None:
            ml_flagged = ml_risk >= 50.0
            pat_flagged = pattern_risk >= 30.0
            disagreement = ml_flagged != pat_flagged

        if ml_res.available:
            coverage_status = "COMPLETE" if ml_res.coverage_complete else "TRUNCATED"
            provenance = "ml+pattern"
        else:
            coverage_status = "PARTIAL_PATTERN_ONLY"
            provenance = "pattern_only"

        comb_ms = (time.perf_counter() - t_comb) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        if rec is not None:
            rec.add_stage_ms("hybrid_evidence_ms", comb_ms)
            rec.add_stage_ms("total_local_detection_ms", total_ms)
            rec.set_meta("local_model_available", ml_res.available)
            rec.set_meta("local_model_revision", ml_res.model_revision)
            rec.set_meta("local_inference_device", ml_res.device)
            rec.set_meta("local_token_windows", ml_res.window_count)
            rec.set_meta("local_coverage_status", coverage_status)
            rec.set_meta("detector_disagreement", disagreement)

        return HybridEvidenceResult(
            ml_risk_score=ml_risk,
            pattern_risk_score=pattern_risk,
            raw_model_confidence=ml_res.raw_confidence if ml_res.available else None,
            detector_disagreement=disagreement,
            local_model_available=ml_res.available,
            local_model_applicable=ml_res.applicable,
            pattern_detection_available=True,
            input_coverage_status=coverage_status,
            matched_attack_categories=matched_categories,
            pattern_match_count=pattern_match_count,
            pattern_evidence=pat_reasons,
            ml_latency_ms=ml_ms,
            pattern_latency_ms=pat_ms,
            hybrid_overhead_ms=comb_ms,
            combined_local_latency_ms=total_ms,
            preliminary_local_risk=preliminary_risk,
            preliminary_decision=preliminary_decision,
            evidence_provenance=provenance,
            local_result=ml_res.to_dict(),
        )
