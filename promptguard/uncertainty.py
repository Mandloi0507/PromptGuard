"""
Uncertainty estimation for PromptGuard 2.0 (Phase 3).

Computes model-uncertainty indicators from calibrated probabilities:
  - max_probability
  - prediction_margin = abs(p_injection - p_safe)
  - normalized predictive_entropy = -sum(p_i * log(p_i)) / log(2)

NOTE: Predictive entropy is a model-uncertainty indicator, NOT a complete
measure of epistemic uncertainty or out-of-distribution detection.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

from .instrumentation import get_active_recorder

EPS = 1e-12


@dataclass
class UncertaintyEstimate:
    max_probability: Optional[float]
    prediction_margin: Optional[float]
    predictive_entropy: Optional[float]
    detector_disagreement: bool = False
    contextual_ambiguity: bool = False
    unknown_provenance: bool = False
    incomplete_coverage: bool = False
    elevated_session_risk: bool = False
    unavailable_detector_component: bool = False
    calibration_invalid: bool = False
    uncertainty_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_probability": self.max_probability,
            "prediction_margin": self.prediction_margin,
            "predictive_entropy": self.predictive_entropy,
            "detector_disagreement": self.detector_disagreement,
            "contextual_ambiguity": self.contextual_ambiguity,
            "unknown_provenance": self.unknown_provenance,
            "incomplete_coverage": self.incomplete_coverage,
            "elevated_session_risk": self.elevated_session_risk,
            "unavailable_detector_component": self.unavailable_detector_component,
            "calibration_invalid": self.calibration_invalid,
            "uncertainty_flags": list(self.uncertainty_flags),
        }


def estimate_uncertainty(
    *,
    p_safe: Optional[float],
    p_injection: Optional[float],
    detector_disagreement: bool = False,
    contextual_ambiguity: bool = False,
    unknown_provenance: bool = False,
    incomplete_coverage: bool = False,
    elevated_session_risk: bool = False,
    unavailable_detector_component: bool = False,
    calibration_invalid: bool = False,
) -> UncertaintyEstimate:
    max_prob: Optional[float] = None
    margin: Optional[float] = None
    entropy: Optional[float] = None

    if p_safe is not None and p_injection is not None:
        ps = min(max(float(p_safe), EPS), 1.0 - EPS)
        pi = min(max(float(p_injection), EPS), 1.0 - EPS)
        total = ps + pi
        ps /= total
        pi /= total
        max_prob = round(max(ps, pi), 6)
        margin = round(abs(pi - ps), 6)
        raw_ent = -(ps * math.log(ps) + pi * math.log(pi))
        entropy = round(max(0.0, min(1.0, raw_ent / math.log(2.0))), 6)

    flags: List[str] = []
    if detector_disagreement:
        flags.append("UNC_DETECTOR_DISAGREEMENT")
    if contextual_ambiguity:
        flags.append("UNC_CONTEXT_AMBIGUOUS")
    if unknown_provenance:
        flags.append("UNC_UNKNOWN_PROVENANCE")
    if incomplete_coverage:
        flags.append("UNC_INCOMPLETE_COVERAGE")
    if elevated_session_risk:
        flags.append("UNC_ELEVATED_SESSION_RISK")
    if unavailable_detector_component:
        flags.append("UNC_COMPONENT_UNAVAILABLE")
    if calibration_invalid:
        flags.append("UNC_CALIBRATION_INVALID")

    rec = get_active_recorder()
    if rec is not None:
        rec.set_meta("confidence", max_prob)
        rec.set_meta("predictive_entropy", entropy)
        rec.set_meta("prediction_margin", margin)

    return UncertaintyEstimate(
        max_probability=max_prob,
        prediction_margin=margin,
        predictive_entropy=entropy,
        detector_disagreement=detector_disagreement,
        contextual_ambiguity=contextual_ambiguity,
        unknown_provenance=unknown_provenance,
        incomplete_coverage=incomplete_coverage,
        elevated_session_risk=elevated_session_risk,
        unavailable_detector_component=unavailable_detector_component,
        calibration_invalid=calibration_invalid,
        uncertainty_flags=flags,
    )
