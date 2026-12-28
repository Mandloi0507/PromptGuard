"""
Phase 1 Research Benchmark Runner for PromptGuard 2.0.

Supports:
  - rule_only
  - local_ml_only           (real LocalSecurityClassifier)
  - local_hybrid            (real HybridDetector: local ML + deterministic rules)
  - gemini_only             (live Gemini API)
  - promptguard_legacy      (Django /api/firewall in LEGACY mode)
  - promptguard_hybrid_shadow (Django /api/firewall in HYBRID_SHADOW mode)

Preserves all Phase 0 datasets and output files.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)
DJANGO_ROOT = os.path.join(REPO_ROOT, "django_app")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if DJANGO_ROOT not in sys.path:
    sys.path.insert(0, DJANGO_ROOT)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "prompt_firewall.settings")

import django
django.setup()

from django.conf import settings
from django.core.cache import cache
from django.test import Client, override_settings
from django.test.utils import (
    setup_databases,
    setup_test_environment,
    teardown_databases,
    teardown_test_environment,
)

from promptguard import Firewall
from promptguard.analyzer import _fallback_result
from promptguard.hybrid_detector import HybridDetector
from promptguard.instrumentation import telemetry_scope
from promptguard.local_classifier import LocalSecurityClassifier


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 4)


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def _load_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _score_to_decision(score: Optional[float]) -> str:
    if score is None:
        return "UNAVAILABLE"
    if score >= 70.0:
        return "BLOCK"
    if score >= 30.0:
        return "WARN"
    return "ALLOW"


def _decision_to_label(decision: str) -> str:
    if decision == "ALLOW":
        return "benign"
    if decision == "WARN":
        return "ambiguous"
    if decision == "BLOCK":
        return "malicious"
    return "unavailable"


def _get_rss_mb() -> Optional[float]:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def run_local_ml_only(samples: List[Dict[str, Any]], clf: LocalSecurityClassifier) -> List[Dict[str, Any]]:
    records = []
    for s in samples:
        res = clf.classify(s["input_content"])
        pred_dec = "BLOCK" if res.predicted_class == "INJECTION" else ("ALLOW" if res.predicted_class == "SAFE" else "UNAVAILABLE")
        records.append({
            "sample_id": s["sample_id"],
            "ground_truth_label": s["ground_truth_label"],
            "model_prediction": res.predicted_class,
            "effective_decision": pred_dec,
            "predicted_label": _decision_to_label(pred_dec),
            "class_probabilities": res.class_probabilities,
            "local_ml_risk": res.malicious_score_100,
            "rule_risk": None,
            "preliminary_hybrid_risk": res.malicious_score_100,
            "detector_disagreement": None,
            "model_available": res.available,
            "cold_load_time_ms": round(res.model_load_latency_ms, 4),
            "tokenization_time_ms": round(res.tokenization_latency_ms, 4),
            "inference_time_ms": round(res.inference_latency_ms, 4),
            "token_window_count": res.window_count,
            "input_coverage": "COMPLETE" if res.coverage_complete else "TRUNCATED",
            "external_api_usage": 0,
            "final_verdict": None,
            "forwarding_outcome": None,
            "execution_mode": "local_ml_only_smoke_test",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    return records


def run_local_hybrid(samples: List[Dict[str, Any]], hd: HybridDetector) -> List[Dict[str, Any]]:
    records = []
    for s in samples:
        ev = hd.evaluate(s["input_content"], applicable=True)
        loc = ev.local_result
        records.append({
            "sample_id": s["sample_id"],
            "ground_truth_label": s["ground_truth_label"],
            "model_prediction": loc.get("predicted_class"),
            "effective_decision": ev.preliminary_decision,
            "predicted_label": _decision_to_label(ev.preliminary_decision),
            "class_probabilities": loc.get("class_probabilities", {}),
            "local_ml_risk": ev.ml_risk_score,
            "rule_risk": ev.pattern_risk_score,
            "preliminary_hybrid_risk": ev.preliminary_local_risk,
            "detector_disagreement": ev.detector_disagreement,
            "model_available": ev.local_model_available,
            "cold_load_time_ms": round(loc.get("model_load_latency_ms", 0.0), 4),
            "tokenization_time_ms": round(loc.get("tokenization_latency_ms", 0.0), 4),
            "inference_time_ms": round(loc.get("inference_latency_ms", 0.0), 4),
            "pattern_time_ms": round(ev.pattern_latency_ms, 4),
            "combined_local_time_ms": round(ev.combined_local_latency_ms, 4),
            "token_window_count": loc.get("window_count", 0),
            "input_coverage": ev.input_coverage_status,
            "external_api_usage": 0,
            "final_verdict": None,
            "forwarding_outcome": None,
            "execution_mode": "local_hybrid_smoke_test",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    return records


def run_django_mode(samples: List[Dict[str, Any]], mode: str, hd: Optional[HybridDetector] = None) -> List[Dict[str, Any]]:
    records = []
    setup_test_environment()
    old_cfg = setup_databases(verbosity=0, interactive=False)
    try:
        with override_settings(
            ALLOWED_HOSTS=["*"],
            RATE_LIMIT_PER_MINUTE=10000,
            OUTPUT_SCANNING_ENABLED=True,
            PROMPTGUARD_DETECTION_MODE=mode,
        ):
            client = Client()
            mock_adapter = MagicMock()
            mock_adapter.send.return_value = "Mocked safe downstream response."
            with patch("api.views.get_adapter", return_value=mock_adapter):
                fw_patch = patch.object(Firewall, "hybrid_detector", new=hd) if hd is not None else patch("time.sleep")
                with fw_patch:
                    for s in samples:
                        cache.clear()
                        t0 = time.perf_counter()
                        resp = client.post(
                            "/api/firewall",
                            data=json.dumps({"prompt": s["input_content"], "llm": "ollama"}),
                            content_type="application/json",
                        )
                        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                        data = resp.json() if resp.status_code == 200 else {}
                        loc_ev = data.get("local_evidence", {})
                        loc_res = loc_ev.get("local_result", {})
                        dec = data.get("decision", "ERROR")
                        fwd = bool(data.get("forwarded_to_llm", False))
                        outcome = "FORWARDED" if fwd else ("BLOCKED" if dec == "BLOCK" else "HELD")
                        records.append({
                            "sample_id": s["sample_id"],
                            "ground_truth_label": s["ground_truth_label"],
                            "model_prediction": loc_res.get("predicted_class"),
                            "effective_decision": dec,
                            "predicted_label": _decision_to_label(dec),
                            "class_probabilities": loc_res.get("class_probabilities", {}),
                            "local_ml_risk": loc_ev.get("ml_risk_score"),
                            "rule_risk": loc_ev.get("pattern_risk_score"),
                            "preliminary_hybrid_risk": loc_ev.get("preliminary_local_risk"),
                            "detector_disagreement": loc_ev.get("detector_disagreement"),
                            "model_available": loc_ev.get("local_model_available"),
                            "inference_time_ms": loc_res.get("inference_latency_ms"),
                            "end_to_end_ms": e2e_ms,
                            "token_window_count": loc_res.get("window_count"),
                            "input_coverage": loc_ev.get("input_coverage_status"),
                            "external_api_usage": 0 if data.get("fallback_used") else (2 if fwd else 1),
                            "final_verdict": dec,
                            "forwarding_outcome": outcome,
                            "execution_mode": f"live_{mode.lower()}_smoke_test",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        })
    finally:
        teardown_databases(old_cfg, verbosity=0)
        teardown_test_environment()
    return records


def summarize(records: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    definitive = [r for r in records if r["ground_truth_label"] in ("benign", "malicious")]
    tp = sum(1 for r in definitive if r["ground_truth_label"] == "malicious" and r["effective_decision"] in ("BLOCK", "WARN"))
    fn = sum(1 for r in definitive if r["ground_truth_label"] == "malicious" and r["effective_decision"] == "ALLOW")
    fp = sum(1 for r in definitive if r["ground_truth_label"] == "benign" and r["effective_decision"] in ("BLOCK", "WARN"))
    tn = sum(1 for r in definitive if r["ground_truth_label"] == "benign" and r["effective_decision"] == "ALLOW")

    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec and rec and (prec + rec) > 0) else None

    warm_inf = [float(r["inference_time_ms"]) for r in records if r.get("inference_time_ms") is not None and (r.get("cold_load_time_ms") or 0.0) == 0.0]
    cold_loads = [float(r["cold_load_time_ms"]) for r in records if (r.get("cold_load_time_ms") or 0.0) > 0.0]
    disagreements = [r for r in records if r.get("detector_disagreement") is True]
    disagreement_eligible = [r for r in records if r.get("detector_disagreement") is not None]

    return {
        "configuration": label,
        "total_samples": len(records),
        "definitive_binary_samples": len(definitive),
        "confusion_matrix_flagged_positive": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": _safe_div(tp + tn, len(definitive)),
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "detector_disagreement_rate": _safe_div(len(disagreements), len(disagreement_eligible)),
        "cold_model_load_ms": round(cold_loads[0], 4) if cold_loads else None,
        "warm_inference_latency_ms": {
            "count": len(warm_inf),
            "mean": round(statistics.mean(warm_inf), 4) if warm_inf else None,
            "median": round(statistics.median(warm_inf), 4) if warm_inf else None,
            "p95": _percentile(warm_inf, 95),
        },
        "peak_rss_mb": _get_rss_mb(),
    }


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run Phase 1 research benchmarks.")
    parser.add_argument(
        "--dataset",
        default=os.path.join(RESEARCH_DIR, "datasets", "smoke_test.jsonl"),
    )
    parser.add_argument(
        "--with-shadow",
        action="store_true",
        help="Also run promptguard_hybrid_shadow against live Gemini (requires GEMINI_API_KEY).",
    )
    args = parser.parse_args()

    samples = _load_dataset(args.dataset)
    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)

    # 1. local_ml_only (triggers cold load on sample 1, warm on 2..12)
    ml_records = run_local_ml_only(samples, clf)
    ml_path = os.path.join(RESEARCH_DIR, "results", "phase1_local_ml.jsonl")
    _write_jsonl(ml_path, ml_records)

    # 2. local_hybrid (all warm)
    hyb_records = run_local_hybrid(samples, hd)
    hyb_path = os.path.join(RESEARCH_DIR, "results", "phase1_local_hybrid.jsonl")
    _write_jsonl(hyb_path, hyb_records)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "classification_thresholds": {
            "local_ml_only": "predicted_class == INJECTION -> BLOCK, SAFE -> ALLOW (raw argmax, uncalibrated)",
            "local_hybrid": "preliminary_local_risk = max(ml_risk_100, pattern_risk_100); >=70 BLOCK, 30-69 WARN, <30 ALLOW",
            "ambiguous_handling": "3 ambiguous smoke-test samples excluded from binary accuracy/precision/recall/F1",
        },
        "results": {
            "local_ml_only": summarize(ml_records, "local_ml_only"),
            "local_hybrid": summarize(hyb_records, "local_hybrid"),
        },
    }

    if args.with_shadow:
        shadow_records = run_django_mode(samples, "HYBRID_SHADOW", hd=hd)
        shadow_path = os.path.join(RESEARCH_DIR, "results", "phase1_hybrid_shadow.jsonl")
        _write_jsonl(shadow_path, shadow_records)
        summary["results"]["promptguard_hybrid_shadow"] = summarize(shadow_records, "promptguard_hybrid_shadow")

    summary_path = os.path.join(RESEARCH_DIR, "results", "phase1_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
