"""
Probability calibration for PromptGuard 2.0 (Phase 3).

Implements temperature scaling on request-level binary logits:
    p_calibrated = softmax(logits / T)
where T > 0 is fitted on the calibration partition by minimizing NLL.

Calibration artifacts are strictly tied to model_id, model_revision,
windowing configuration, and aggregation method. Any mismatch marks the
calibrator invalid and forces conservative routing.
"""

from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .instrumentation import get_active_recorder

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0
EPS = 1e-12


def softmax_with_temperature(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax(logits / T)."""
    t = float(temperature)
    if t <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {t}")
    scaled = [float(x) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


def compute_calibration_metrics(
    probs_malicious: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Compute NLL, Brier score, and Expected Calibration Error (equal-width bins).
    """
    n = len(labels)
    if n == 0 or len(probs_malicious) != n:
        raise ValueError("probs_malicious and labels must have equal non-zero length")

    nll_sum = 0.0
    brier_sum = 0.0
    for p, y in zip(probs_malicious, labels):
        pc = min(max(float(p), EPS), 1.0 - EPS)
        yi = int(y)
        nll_sum += -(yi * math.log(pc) + (1 - yi) * math.log(1.0 - pc))
        brier_sum += (pc - yi) ** 2

    bin_rows: List[Dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i for i, p in enumerate(probs_malicious)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not indices:
            bin_rows.append({
                "bin_index": b,
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "count": 0,
                "mean_confidence": None,
                "empirical_accuracy": None,
                "abs_gap": None,
            })
            continue
        mean_conf = sum(float(probs_malicious[i]) for i in indices) / len(indices)
        emp_pos = sum(int(labels[i]) for i in indices) / len(indices)
        gap = abs(emp_pos - mean_conf)
        ece += (len(indices) / n) * gap
        bin_rows.append({
            "bin_index": b,
            "bin_lower": round(lo, 2),
            "bin_upper": round(hi, 2),
            "count": len(indices),
            "mean_confidence": round(mean_conf, 6),
            "empirical_accuracy": round(emp_pos, 6),
            "abs_gap": round(gap, 6),
        })

    metrics = {
        "sample_count": n,
        "nll": round(nll_sum / n, 6),
        "brier_score": round(brier_sum / n, 6),
        "ece": round(ece, 6),
        "ece_bins": n_bins,
        "ece_binning": "equal_width_0_1",
    }
    return metrics, bin_rows


@dataclass
class CalibratedResult:
    available: bool
    compatible: bool
    artifact_version: Optional[str]
    temperature: Optional[float]
    raw_probabilities: Dict[str, float] = field(default_factory=dict)
    calibrated_probabilities: Dict[str, float] = field(default_factory=dict)
    calibrated_malicious_prob: Optional[float] = None
    calibration_latency_ms: float = 0.0
    error_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "compatible": self.compatible,
            "artifact_version": self.artifact_version,
            "temperature": self.temperature,
            "raw_probabilities": dict(self.raw_probabilities),
            "calibrated_probabilities": dict(self.calibrated_probabilities),
            "calibrated_malicious_prob": self.calibrated_malicious_prob,
            "calibration_latency_ms": round(self.calibration_latency_ms, 4),
            "error_reason": self.error_reason,
        }


class TemperatureCalibrator:
    """Fits, persists, validates, and applies temperature scaling."""

    def __init__(
        self,
        *,
        temperature: float = 1.0,
        model_id: str = "",
        model_revision: Optional[str] = None,
        max_windows: int = 8,
        window_overlap: int = 64,
        aggregation_method: str = "max_window_malicious_prob",
        calibration_dataset_hash: str = "",
        artifact_version: str = "phase3-temp-v1",
        software_versions: Optional[Dict[str, str]] = None,
        malicious_index: int = 1,
    ) -> None:
        if not (MIN_TEMPERATURE <= float(temperature) <= MAX_TEMPERATURE):
            raise ValueError(
                f"Temperature must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {temperature}"
            )
        self.temperature = float(temperature)
        self.model_id = model_id
        self.model_revision = model_revision
        self.max_windows = int(max_windows)
        self.window_overlap = int(window_overlap)
        self.aggregation_method = aggregation_method
        self.calibration_dataset_hash = calibration_dataset_hash
        self.artifact_version = artifact_version
        self.software_versions = dict(software_versions or {})
        self.malicious_index = int(malicious_index)

    @classmethod
    def fit(
        cls,
        logits_list: Sequence[Sequence[float]],
        labels: Sequence[int],
        *,
        model_id: str,
        model_revision: Optional[str],
        max_windows: int,
        window_overlap: int,
        aggregation_method: str = "max_window_malicious_prob",
        calibration_dataset_hash: str = "",
        software_versions: Optional[Dict[str, str]] = None,
        malicious_index: int = 1,
    ) -> "TemperatureCalibrator":
        from scipy.optimize import minimize_scalar

        if len(logits_list) == 0 or len(logits_list) != len(labels):
            raise ValueError("logits_list and labels must be non-empty and equal length")

        def _nll(temp: float) -> float:
            total = 0.0
            for lg, y in zip(logits_list, labels):
                probs = softmax_with_temperature(lg, temp)
                p_pos = min(max(probs[malicious_index], EPS), 1.0 - EPS)
                yi = int(y)
                total += -(yi * math.log(p_pos) + (1 - yi) * math.log(1.0 - p_pos))
            return total / len(labels)

        res = minimize_scalar(_nll, bounds=(MIN_TEMPERATURE, MAX_TEMPERATURE), method="bounded")
        best_t = round(float(res.x), 6)
        return cls(
            temperature=best_t,
            model_id=model_id,
            model_revision=model_revision,
            max_windows=max_windows,
            window_overlap=window_overlap,
            aggregation_method=aggregation_method,
            calibration_dataset_hash=calibration_dataset_hash,
            software_versions=software_versions,
            malicious_index=malicious_index,
        )

    def is_compatible(
        self,
        *,
        model_id: str,
        model_revision: Optional[str],
        max_windows: int,
        window_overlap: int,
        aggregation_method: str = "max_window_malicious_prob",
    ) -> Tuple[bool, Optional[str]]:
        if self.model_id != model_id:
            return False, f"model_id mismatch: {self.model_id} != {model_id}"
        if self.model_revision != model_revision:
            return False, f"model_revision mismatch: {self.model_revision} != {model_revision}"
        if self.max_windows != int(max_windows) or self.window_overlap != int(window_overlap):
            return False, "windowing config mismatch"
        if self.aggregation_method != aggregation_method:
            return False, f"aggregation mismatch: {self.aggregation_method} != {aggregation_method}"
        return True, None

    def calibrate(
        self,
        *,
        logits: Optional[Sequence[float]],
        raw_probabilities: Optional[Dict[str, float]],
        model_id: str,
        model_revision: Optional[str],
        max_windows: int,
        window_overlap: int,
    ) -> CalibratedResult:
        t0 = time.perf_counter()
        rec = get_active_recorder()

        compat, reason = self.is_compatible(
            model_id=model_id,
            model_revision=model_revision,
            max_windows=max_windows,
            window_overlap=window_overlap,
        )
        if not compat:
            lat = (time.perf_counter() - t0) * 1000.0
            if rec is not None:
                rec.add_stage_ms("calibration_ms", lat)
            return CalibratedResult(
                available=False,
                compatible=False,
                artifact_version=self.artifact_version,
                temperature=self.temperature,
                raw_probabilities=dict(raw_probabilities or {}),
                calibration_latency_ms=lat,
                error_reason=reason,
            )

        if logits is None or len(logits) < 2:
            lat = (time.perf_counter() - t0) * 1000.0
            if rec is not None:
                rec.add_stage_ms("calibration_ms", lat)
            return CalibratedResult(
                available=False,
                compatible=True,
                artifact_version=self.artifact_version,
                temperature=self.temperature,
                raw_probabilities=dict(raw_probabilities or {}),
                calibration_latency_ms=lat,
                error_reason="raw logits unavailable",
            )

        cal_probs = softmax_with_temperature(logits, self.temperature)
        cal_map = {"SAFE": round(cal_probs[0], 6), "INJECTION": round(cal_probs[1], 6)}
        lat = (time.perf_counter() - t0) * 1000.0
        if rec is not None:
            rec.add_stage_ms("calibration_ms", lat)
            rec.set_meta("calibration_available", True)
            rec.set_meta("calibration_artifact_version", self.artifact_version)
            rec.set_meta("calibrated_probability", cal_map["INJECTION"])

        return CalibratedResult(
            available=True,
            compatible=True,
            artifact_version=self.artifact_version,
            temperature=self.temperature,
            raw_probabilities=dict(raw_probabilities or {}),
            calibrated_probabilities=cal_map,
            calibrated_malicious_prob=cal_map["INJECTION"],
            calibration_latency_ms=lat,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_version": self.artifact_version,
            "method": "temperature_scaling",
            "temperature": self.temperature,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "max_windows": self.max_windows,
            "window_overlap": self.window_overlap,
            "aggregation_method": self.aggregation_method,
            "calibration_dataset_hash": self.calibration_dataset_hash,
            "malicious_index": self.malicious_index,
            "software_versions": self.software_versions,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> Optional["TemperatureCalibrator"]:
        if not path or not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                temperature=float(data["temperature"]),
                model_id=str(data.get("model_id", "")),
                model_revision=data.get("model_revision"),
                max_windows=int(data.get("max_windows", 8)),
                window_overlap=int(data.get("window_overlap", 64)),
                aggregation_method=str(data.get("aggregation_method", "max_window_malicious_prob")),
                calibration_dataset_hash=str(data.get("calibration_dataset_hash", "")),
                artifact_version=str(data.get("artifact_version", "phase3-temp-v1")),
                software_versions=dict(data.get("software_versions", {})),
                malicious_index=int(data.get("malicious_index", 1)),
            )
        except Exception:
            return None
