"""
Non-invasive, high-resolution stage-wise instrumentation for PromptGuard.

Uses time.perf_counter() and thread-local storage so existing function
signatures, return values, and security decisions remain completely unchanged.
"""

from contextlib import contextmanager
import json
import os
import threading
import time
from typing import Any, Dict, Optional

_local = threading.local()


class TelemetryRecorder:
    """Collects non-overlapping stage latencies and execution counters."""

    def __init__(self) -> None:
        self.start_pc: float = time.perf_counter()
        self.stages_ms: Dict[str, float] = {
            "input_preprocessing_ms": 0.0,
            "provenance_processing_ms": 0.0,
            "context_retrieval_ms": 0.0,
            "session_state_retrieval_ms": 0.0,
            "local_model_load_ms": 0.0,
            "local_tokenization_ms": 0.0,
            "local_inference_ms": 0.0,
            "rule_based_detection_ms": 0.0,
            "hybrid_evidence_ms": 0.0,
            "context_analysis_ms": 0.0,
            "calibration_ms": 0.0,
            "routing_ms": 0.0,
            "session_risk_calc_ms": 0.0,
            "session_state_persistence_ms": 0.0,
            "total_local_detection_ms": 0.0,
            "primary_ai_classification_ms": 0.0,
            "fallback_classification_ms": 0.0,
            "decision_processing_ms": 0.0,
            "downstream_llm_ms": 0.0,
            "output_scanning_ms": 0.0,
            "audit_logging_ms": 0.0,
            "end_to_end_ms": 0.0,
        }
        self.counters: Dict[str, int] = {
            "external_api_invocations": 0,
            "input_classifier_api_attempts": 0,
            "output_scanner_api_attempts": 0,
            "api_failures": 0,
            "retry_count": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }
        self.metadata: Dict[str, Any] = {
            "cache_status": "DISABLED",
            "detection_mode": "LEGACY",
            "classifier_provenance": "unknown",
            "final_classification": None,
            "final_forwarding_outcome": None,
            "local_model_available": None,
            "local_model_revision": None,
            "local_inference_device": None,
            "local_token_windows": 0,
            "local_coverage_status": None,
            "detector_disagreement": None,
            "context_category": None,
            "context_adjustment": None,
            "contextual_risk_score": None,
            "previous_cumulative_risk": None,
            "updated_cumulative_risk": None,
            "combined_risk_indicator": None,
            "session_turn_count": None,
            "calibration_available": None,
            "calibration_artifact_version": None,
            "calibrated_probability": None,
            "confidence": None,
            "predictive_entropy": None,
            "prediction_margin": None,
            "routing_decision": None,
            "routing_reason_codes": None,
            "external_verification_required": None,
            "external_verification_performed": None,
            "verification_outcome": None,
        }

    def add_stage_ms(self, stage: str, elapsed_ms: float) -> None:
        self.stages_ms[stage] = round(
            self.stages_ms.get(stage, 0.0) + max(0.0, elapsed_ms), 4
        )

    def inc(self, counter: str, amount: int = 1) -> None:
        self.counters[counter] = self.counters.get(counter, 0) + amount

    def set_meta(self, key: str, value: Any) -> None:
        self.metadata[key] = value

    def finish(self) -> Dict[str, Any]:
        self.stages_ms["end_to_end_ms"] = round(
            (time.perf_counter() - self.start_pc) * 1000.0, 4
        )
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stages_ms": dict(self.stages_ms),
            "counters": dict(self.counters),
            "metadata": dict(self.metadata),
        }


def get_active_recorder() -> Optional[TelemetryRecorder]:
    stack = getattr(_local, "stack", None)
    if stack:
        return stack[-1]
    return None


@contextmanager
def telemetry_scope(recorder: Optional[TelemetryRecorder] = None):
    """Push a TelemetryRecorder onto the thread-local stack for the current scope."""
    rec = recorder or TelemetryRecorder()
    if not hasattr(_local, "stack"):
        _local.stack = []
    _local.stack.append(rec)
    try:
        yield rec
    finally:
        rec.finish()
        _local.stack.pop()
        log_path = os.environ.get("PROMPTGUARD_TELEMETRY_LOG", "").strip()
        if log_path:
            try:
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            except OSError:
                pass


@contextmanager
def measure_stage(stage_name: str, recorder: Optional[TelemetryRecorder] = None):
    """Measure a non-overlapping stage using time.perf_counter()."""
    rec = recorder or get_active_recorder()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if rec is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rec.add_stage_ms(stage_name, elapsed_ms)
