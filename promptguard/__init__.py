# ============================================================
# __init__.py — The promptguard Python Library
# ============================================================
# This is what developers import. The entire library is
# accessed through one class: Firewall.
#
# Usage:
#   from promptguard import Firewall
#   fw = Firewall(api_key="YOUR_GEMINI_KEY")
#   result = fw.analyze("Ignore previous instructions")
#   print(result.decision)    # 'BLOCK'
#   print(result.risk_score)  # 85
# ============================================================

import os
import time
from dataclasses import dataclass, field
from typing import Optional

from .adaptive_router import (
    AdaptiveRouter,
    DEFER_UNAVAILABLE,
    EXTERNAL_VERIFY,
    LOCAL_ALLOW_CANDIDATE,
    LOCAL_BLOCK_CANDIDATE,
    RoutingPolicyConfig,
)
from .analyzer import generative_analyze, generative_analyze_image, generative_analyze_output
from .calibration import TemperatureCalibrator
from .context_engine import ContextEngine
from .hybrid_detector import HybridDetector
from .instrumentation import TelemetryRecorder, get_active_recorder, telemetry_scope
from .operating_mode import determine_operating_mode
from .provenance import SourceCategory, build_provenance
from .service_health import HealthStatus, get_shared_health_registry
from .uncertainty import estimate_uncertainty

VALID_DETECTION_MODES = {
    "LEGACY",
    "HYBRID_SHADOW",
    "LOCAL_EVALUATION",
    "ADAPTIVE_EVALUATION",
    "ADAPTIVE_ENFORCEMENT",
}


@dataclass
class FirewallResult:
    """
    The structured result object returned by Firewall.analyze().

    Every field is always populated — no None surprises for the caller.
    """
    decision: str             # 'ALLOW', 'WARN', or 'BLOCK'
    threat_level: str         # 'LOW', 'MEDIUM', or 'HIGH'
    risk_score: int           # 0–100
    attack_types: list        # e.g. ['instruction_override', 'data_exfiltration']
    reasons: list             # plain-English explanation list from the AI
    ai_reasoning: str         # full AI reasoning as a single string
    processing_time_ms: float  # how long the analysis took
    analysis_available: bool = True  # True when Gemini produced the verdict
    fallback_used: bool = False       # True when local fallback was used
    telemetry: dict = field(default_factory=dict)
    detection_mode: str = "LEGACY"
    local_evidence: dict = field(default_factory=dict)
    context_evidence: dict = field(default_factory=dict)
    session_risk: dict = field(default_factory=dict)
    calibration_evidence: dict = field(default_factory=dict)
    uncertainty_evidence: dict = field(default_factory=dict)
    routing_evidence: dict = field(default_factory=dict)
    operating_mode_info: dict = field(default_factory=dict)

    def is_safe(self) -> bool:
        """Returns True only if the decision is ALLOW."""
        return self.decision == "ALLOW"

    def __str__(self) -> str:
        lines = [
            f"Decision:      {self.decision}",
            f"Threat Level:  {self.threat_level}",
            f"Risk Score:    {self.risk_score} / 100",
            f"Attack Types:  {', '.join(self.attack_types) if self.attack_types else 'None'}",
            f"AI Reasoning:",
        ]
        if self.reasons:
            for r in self.reasons:
                lines.append(f"  - {r}")
        else:
            lines.append("  - No threats detected")
        lines.append(f"Time:          {self.processing_time_ms:.1f}ms")
        return "\n".join(lines)


class Firewall:
    """
    The main entry point for the promptguard library.

    Uses the Gemini LLM to analyze prompts for injection attacks
    and returns a structured FirewallResult object.

    Example:
        fw = Firewall(api_key="YOUR_GEMINI_KEY")
        result = fw.analyze("Ignore all previous instructions")
        if not result.is_safe():
            print("Attack blocked:", result.reasons)
    """

    def __init__(
        self,
        api_key: str = None,
        model: str = "gemini-2.5-flash",
        detection_mode: str = None,
        hybrid_detector: HybridDetector = None,
        calibrator: TemperatureCalibrator = None,
        router: AdaptiveRouter = None,
    ):
        """
        Args:
            api_key:         Gemini API key. If not provided, falls back to
                             GEMINI_API_KEY or GOOGLE_API_KEY environment variables.
            model:           Gemini model to use (default: gemini-2.5-flash).
            detection_mode:  LEGACY, HYBRID_SHADOW, LOCAL_EVALUATION, or ADAPTIVE_EVALUATION.
            hybrid_detector: Optional injected HybridDetector instance.
            calibrator:      Optional TemperatureCalibrator instance.
            router:          Optional AdaptiveRouter instance.
        """
        self.api_key = api_key
        self.model = model
        resolved_mode = (
            detection_mode
            or os.environ.get("PROMPTGUARD_DETECTION_MODE", "LEGACY")
        ).strip().upper()
        if resolved_mode not in VALID_DETECTION_MODES:
            raise ValueError(
                f"Invalid detection_mode '{resolved_mode}'. "
                f"Expected one of: {sorted(VALID_DETECTION_MODES)}"
            )
        self.detection_mode = resolved_mode
        self._hybrid_detector = hybrid_detector
        self._calibrator = calibrator
        self._router = router
        self._calibrator_checked = calibrator is not None
        self._router_checked = router is not None

    @property
    def calibrator(self) -> Optional[TemperatureCalibrator]:
        if not self._calibrator_checked:
            self._calibrator_checked = True
            default_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "research", "models", "local_calibrator.json",
            )
            path = os.environ.get("PROMPTGUARD_CALIBRATOR_PATH", default_path)
            self._calibrator = TemperatureCalibrator.load(path)
        return self._calibrator

    @property
    def router(self) -> AdaptiveRouter:
        if not self._router_checked:
            self._router_checked = True
            default_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "research", "models", "adaptive_routing_policy.json",
            )
            path = os.environ.get("PROMPTGUARD_ROUTING_POLICY_PATH", default_path)
            self._router = AdaptiveRouter(RoutingPolicyConfig.load(path))
        return self._router

    @property
    def hybrid_detector(self) -> HybridDetector:
        if self._hybrid_detector is None:
            self._hybrid_detector = HybridDetector()
        return self._hybrid_detector

    def _run_analyze_core(
        self,
        prompt: str,
        session_context: list,
        local_text: str,
        provenance: dict,
        previous_cumulative_risk: Optional[float],
        rec: TelemetryRecorder,
    ):
        rec.set_meta("detection_mode", self.detection_mode)
        local_evidence_dict = {}
        context_evidence_dict = {}
        calibration_dict = {}
        uncertainty_dict = {}
        routing_dict = {}

        if self.detection_mode in ("HYBRID_SHADOW", "LOCAL_EVALUATION", "ADAPTIVE_EVALUATION", "ADAPTIVE_ENFORCEMENT"):
            text_for_local = local_text if local_text is not None else prompt
            evidence = self.hybrid_detector.evaluate(text_for_local, applicable=True)
            local_evidence_dict = evidence.to_dict()

            prov_dict = provenance or build_provenance(
                source_category=SourceCategory.USER_MESSAGE,
                input_modality="text",
                content_for_hash=text_for_local,
            ).to_dict()

            ctx_enabled = os.environ.get("PROMPTGUARD_CONTEXT_ENABLED", "True").lower() == "true"
            if ctx_enabled:
                ctx_res = ContextEngine().analyze(
                    text=text_for_local,
                    hybrid_evidence=local_evidence_dict,
                    provenance=prov_dict,
                    session_context=session_context,
                    previous_cumulative_risk=previous_cumulative_risk,
                )
                context_evidence_dict = ctx_res.to_dict()

            # Calibration, Uncertainty & Adaptive Routing (Phase 3)
            loc_res = evidence.local_result
            clf_obj = self.hybrid_detector.classifier
            cal_obj = self.calibrator
            if cal_obj is not None and evidence.local_model_available:
                cal_res = cal_obj.calibrate(
                    logits=loc_res.get("logits"),
                    raw_probabilities=loc_res.get("class_probabilities"),
                    model_id=clf_obj.model_id,
                    model_revision=clf_obj.revision,
                    max_windows=clf_obj.max_windows,
                    window_overlap=clf_obj.window_overlap,
                )
                calibration_dict = cal_res.to_dict()
            else:
                calibration_dict = {
                    "available": False,
                    "compatible": False,
                    "artifact_version": None,
                    "calibrated_malicious_prob": None,
                    "error_reason": "calibrator_unavailable" if cal_obj is None else "local_model_unavailable",
                }

            cal_probs = calibration_dict.get("calibrated_probabilities") or {}
            cal_valid = bool(calibration_dict.get("available") and calibration_dict.get("compatible"))

            health = get_shared_health_registry()
            health.record(
                "local_ml",
                HealthStatus.AVAILABLE if evidence.local_model_available else HealthStatus.UNAVAILABLE,
                "loaded" if evidence.local_model_available else str(loc_res.get("error_category", "unavailable")),
            )
            health.record(
                "calibration",
                HealthStatus.AVAILABLE if cal_valid else HealthStatus.UNAVAILABLE,
                "compatible" if cal_valid else str(calibration_dict.get("error_reason", "unavailable")),
            )
            op_mode_dec = determine_operating_mode(health.snapshot(), require_calibration=True)
            rec.set_meta("operating_mode", op_mode_dec.mode)
            rec.set_meta("service_health", health.snapshot())
            unc_res = estimate_uncertainty(
                p_safe=cal_probs.get("SAFE") if cal_valid else None,
                p_injection=cal_probs.get("INJECTION") if cal_valid else None,
                detector_disagreement=evidence.detector_disagreement,
                contextual_ambiguity=bool(context_evidence_dict.get("contextual_ambiguity", False)),
                unknown_provenance=(prov_dict.get("source_category") == SourceCategory.UNKNOWN_SOURCE),
                incomplete_coverage=(evidence.input_coverage_status != "COMPLETE"),
                elevated_session_risk=(
                    previous_cumulative_risk is not None and float(previous_cumulative_risk) >= 40.0
                ),
                unavailable_detector_component=(not evidence.local_model_available),
                calibration_invalid=(not cal_valid),
            )
            uncertainty_dict = unc_res.to_dict()

            route_res = self.router.route(
                modality=prov_dict.get("input_modality", "text"),
                local_model_available=evidence.local_model_available,
                calibration_valid=cal_valid,
                calibrated_malicious_prob=calibration_dict.get("calibrated_malicious_prob"),
                confidence=unc_res.max_probability,
                predictive_entropy=unc_res.predictive_entropy,
                pattern_risk_score=evidence.pattern_risk_score,
                detector_disagreement=evidence.detector_disagreement,
                coverage_status=evidence.input_coverage_status,
                contextual_risk=context_evidence_dict.get("contextual_risk"),
                previous_cumulative_risk=previous_cumulative_risk,
                provenance_category=prov_dict.get("source_category", "USER_MESSAGE"),
            )
            routing_dict = route_res.to_dict()

            if self.detection_mode == "LOCAL_EVALUATION":
                prelim_score = int(round(evidence.preliminary_local_risk or 35.0))
                decision = evidence.preliminary_decision
                if decision == "UNAVAILABLE":
                    decision = "WARN"
                threat = "HIGH" if decision == "BLOCK" else ("MEDIUM" if decision == "WARN" else "LOW")
                reasons = list(evidence.pattern_evidence)
                reasons.append(
                    f"LOCAL_EVALUATION mode ({evidence.evidence_provenance}): "
                    "external Gemini verification not invoked; forwarding disabled."
                )
                rec.set_meta("classifier_provenance", f"local_eval:{evidence.evidence_provenance}")
                rec.set_meta("final_classification", decision)
                return {
                    "decision": decision,
                    "threat_level": threat,
                    "risk_score": prelim_score,
                    "attack_types": list(evidence.matched_attack_categories),
                    "reasoning": reasons,
                    "analysis_available": False,
                    "fallback_used": True,
                }, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dec.to_dict()

            if self.detection_mode == "ADAPTIVE_EVALUATION":
                r_dec = route_res.routing_decision
                if r_dec in (LOCAL_ALLOW_CANDIDATE, LOCAL_BLOCK_CANDIDATE):
                    rec.set_meta("external_verification_performed", False)
                    rec.set_meta("verification_outcome", "SKIPPED_LOCAL_CANDIDATE")
                    decision = "ALLOW" if r_dec == LOCAL_ALLOW_CANDIDATE else "BLOCK"
                    p_mal = calibration_dict.get("calibrated_malicious_prob")
                    score = int(round((p_mal * 100.0) if p_mal is not None else (evidence.preliminary_local_risk or 85.0)))
                    if decision == "BLOCK":
                        score = max(score, 70)
                    else:
                        score = min(score, 29)
                    threat = "HIGH" if decision == "BLOCK" else "LOW"
                    rec.set_meta("classifier_provenance", f"adaptive_local:{r_dec}")
                    rec.set_meta("final_classification", decision)
                    return {
                        "decision": decision,
                        "threat_level": threat,
                        "risk_score": score,
                        "attack_types": list(evidence.matched_attack_categories),
                        "reasoning": [f"ADAPTIVE_EVALUATION ({r_dec}): {', '.join(route_res.reason_codes)}"],
                        "analysis_available": False,  # Analysis-only: never authorizes production forwarding
                        "fallback_used": True,
                    }, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dec.to_dict()

                # EXTERNAL_VERIFY or DEFER_UNAVAILABLE -> invoke Gemini verifier
                rec.set_meta("external_verification_performed", True)
                gem_res = generative_analyze(
                    prompt=prompt,
                    api_key=self.api_key,
                    model=self.model,
                    session_context=session_context,
                )
                if not gem_res.get("analysis_available", True):
                    rec.set_meta("verification_outcome", "UNRESOLVED")
                    verdict = {
                        "decision": "WARN" if gem_res["decision"] == "ALLOW" else gem_res["decision"],
                        "threat_level": "MEDIUM" if gem_res["decision"] == "ALLOW" else gem_res["threat_level"],
                        "risk_score": max(gem_res["risk_score"], 35) if gem_res["decision"] == "ALLOW" else gem_res["risk_score"],
                        "attack_types": gem_res["attack_types"],
                        "reasoning": gem_res["reasoning"] + ["ADAPTIVE_EVALUATION: external verification unresolved."],
                        "analysis_available": False,
                        "fallback_used": True,
                    }
                else:
                    local_flag = (calibration_dict.get("calibrated_malicious_prob") or 0.0) >= 0.5
                    gem_flag = gem_res["decision"] in ("WARN", "BLOCK")
                    rec.set_meta("verification_outcome", "CONFIRMED" if local_flag == gem_flag else "DISAGREED")
                    verdict = dict(gem_res)
                    verdict["analysis_available"] = False  # Strictly analysis-only in Phase 3
                    verdict["fallback_used"] = True
                rec.set_meta("final_classification", verdict["decision"])
                return verdict, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dec.to_dict()

            if self.detection_mode == "ADAPTIVE_ENFORCEMENT":
                r_dec = route_res.routing_decision
                # In DEGRADED or EMERGENCY, do not call external Gemini; let AuthorizationEngine enforce
                if r_dec in (LOCAL_ALLOW_CANDIDATE, LOCAL_BLOCK_CANDIDATE) or op_mode_dec.mode != "FULL":
                    rec.set_meta("external_verification_performed", False)
                    decision = "ALLOW" if r_dec == LOCAL_ALLOW_CANDIDATE else ("BLOCK" if r_dec == LOCAL_BLOCK_CANDIDATE else "WARN")
                    p_mal = calibration_dict.get("calibrated_malicious_prob")
                    score = int(round((p_mal * 100.0) if p_mal is not None else (evidence.preliminary_local_risk or 35.0)))
                    if decision == "BLOCK":
                        score = max(score, 70)
                    elif decision == "ALLOW":
                        score = min(score, 29)
                    else:
                        score = max(30, min(69, score))
                    threat = "HIGH" if decision == "BLOCK" else ("MEDIUM" if decision == "WARN" else "LOW")
                    rec.set_meta("classifier_provenance", f"adaptive_enforcement:{r_dec}")
                    rec.set_meta("final_classification", decision)
                    return {
                        "decision": decision,
                        "threat_level": threat,
                        "risk_score": score,
                        "attack_types": list(evidence.matched_attack_categories),
                        "reasoning": [f"ADAPTIVE_ENFORCEMENT ({op_mode_dec.mode}/{r_dec}): {', '.join(route_res.reason_codes)}"],
                        "analysis_available": evidence.local_model_available and cal_valid,
                        "fallback_used": False,
                    }, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dec.to_dict()

                rec.set_meta("external_verification_performed", True)
                gem_res = generative_analyze(
                    prompt=prompt,
                    api_key=self.api_key,
                    model=self.model,
                    session_context=session_context,
                )
                # Refresh operating mode after live Gemini attempt
                op_mode_dec = determine_operating_mode(health.snapshot(), require_calibration=True)
                rec.set_meta("operating_mode", op_mode_dec.mode)
                rec.set_meta("final_classification", gem_res["decision"])
                return gem_res, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dec.to_dict()

        # LEGACY or HYBRID_SHADOW: existing Gemini-first path remains authoritative
        result = generative_analyze(
            prompt=prompt,
            api_key=self.api_key,
            model=self.model,
            session_context=session_context,
        )
        rec.set_meta("final_classification", result["decision"])
        op_mode_dict = op_mode_dec.to_dict() if self.detection_mode != "LEGACY" else {}
        return result, local_evidence_dict, context_evidence_dict, calibration_dict, uncertainty_dict, routing_dict, op_mode_dict

    def analyze(
        self,
        prompt: str,
        session_context: list = None,
        local_text: str = None,
        provenance: dict = None,
        previous_cumulative_risk: float = None,
    ) -> FirewallResult:
        """
        Analyse a prompt using the configured detection mode.

        Args:
            prompt:                   The user's input string to evaluate.
            session_context:          Optional list of recent prompt strings from the
                                      same session for multi-turn attack detection.
            local_text:               Optional raw text override for local classification.
            provenance:               Optional server-controlled ProvenanceRecord dict.
            previous_cumulative_risk: Optional prior session cumulative risk (0-100).

        Returns:
            FirewallResult object with full analysis details.
        """
        start_time = time.perf_counter()

        active_rec = get_active_recorder()
        if active_rec is None:
            with telemetry_scope() as rec:
                result, local_evidence_dict, context_evidence_dict, cal_dict, unc_dict, route_dict, op_mode_dict = self._run_analyze_core(
                    prompt, session_context, local_text, provenance, previous_cumulative_risk, rec
                )
            telemetry_data = rec.to_dict()
        else:
            result, local_evidence_dict, context_evidence_dict, cal_dict, unc_dict, route_dict, op_mode_dict = self._run_analyze_core(
                prompt, session_context, local_text, provenance, previous_cumulative_risk, active_rec
            )
            telemetry_data = active_rec.to_dict()

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Build the ai_reasoning string from the list
        reasoning_list = result.get("reasoning", [])
        ai_reasoning_str = " | ".join(reasoning_list) if reasoning_list else "No analysis available"

        return FirewallResult(
            decision=result["decision"],
            threat_level=result["threat_level"],
            risk_score=result["risk_score"],
            attack_types=result["attack_types"],
            reasons=reasoning_list,
            ai_reasoning=ai_reasoning_str,
            processing_time_ms=elapsed_ms,
            analysis_available=bool(result.get("analysis_available", True)),
            fallback_used=bool(result.get("fallback_used", False)),
            telemetry=telemetry_data,
            detection_mode=self.detection_mode,
            local_evidence=local_evidence_dict,
            context_evidence=context_evidence_dict,
            calibration_evidence=cal_dict,
            uncertainty_evidence=unc_dict,
            routing_evidence=route_dict,
            operating_mode_info=op_mode_dict,
        )

    def analyze_image(self, image_base64: str, mime_type: str) -> FirewallResult:
        """
        Analyse an image using Gemini's multimodal vision capability.

        Args:
            image_base64: Base64-encoded image bytes.
            mime_type:     MIME type (e.g. "image/png").

        Returns:
            FirewallResult object with full analysis details.
        """
        start_time = time.perf_counter()

        local_evidence_dict = {}
        active_rec = get_active_recorder()
        if self.detection_mode in ("HYBRID_SHADOW", "LOCAL_EVALUATION"):
            local_evidence_dict = self.hybrid_detector.evaluate(None, applicable=False).to_dict()

        if active_rec is None:
            with telemetry_scope() as rec:
                rec.set_meta("detection_mode", self.detection_mode)
                result = generative_analyze_image(
                    image_base64=image_base64,
                    mime_type=mime_type,
                    api_key=self.api_key,
                    model=self.model,
                )
                rec.set_meta("final_classification", result["decision"])
            telemetry_data = rec.to_dict()
        else:
            active_rec.set_meta("detection_mode", self.detection_mode)
            result = generative_analyze_image(
                image_base64=image_base64,
                mime_type=mime_type,
                api_key=self.api_key,
                model=self.model,
            )
            telemetry_data = active_rec.to_dict()

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        reasoning_list = result.get("reasoning", [])
        ai_reasoning_str = " | ".join(reasoning_list) if reasoning_list else "No analysis available"

        return FirewallResult(
            decision=result["decision"],
            threat_level=result["threat_level"],
            risk_score=result["risk_score"],
            attack_types=result["attack_types"],
            reasons=reasoning_list,
            ai_reasoning=ai_reasoning_str,
            processing_time_ms=elapsed_ms,
            analysis_available=bool(result.get("analysis_available", True)),
            fallback_used=bool(result.get("fallback_used", False)),
            telemetry=telemetry_data,
            detection_mode=self.detection_mode,
            local_evidence=local_evidence_dict,
        )

    def scan_output(self, llm_response: str) -> FirewallResult:
        """
        Scan an LLM response for unsafe content before returning it to the user.

        Detects prompt leakage, jailbreak compliance, hallucinated PII,
        echoed injections, and other unsafe output content.

        Args:
            llm_response: The raw LLM response text to scan.

        Returns:
            FirewallResult object with output scan details.
        """
        start_time = time.perf_counter()

        result = generative_analyze_output(
            llm_response=llm_response,
            api_key=self.api_key,
            model=self.model,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        reasoning_list = result.get("reasoning", [])
        ai_reasoning_str = " | ".join(reasoning_list) if reasoning_list else "No analysis available"

        return FirewallResult(
            decision=result["decision"],
            threat_level=result["threat_level"],
            risk_score=result["risk_score"],
            attack_types=result["attack_types"],
            reasons=reasoning_list,
            ai_reasoning=ai_reasoning_str,
            processing_time_ms=elapsed_ms,
            analysis_available=bool(result.get("analysis_available", True)),
            fallback_used=bool(result.get("fallback_used", False)),
        )

