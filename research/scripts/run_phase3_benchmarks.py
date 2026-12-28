"""
Phase 3 Controlled Held-Out Experiments & Trade-Off Analysis.

Evaluates on research/datasets/routing_holdout.jsonl (434 samples):
  1. rule_only
  2. local_ml_uncalibrated
  3. local_ml_calibrated
  4. local_hybrid
  5. adaptive_verification (with live Gemini on EXTERNAL_VERIFY)
  6. gemini_only (on a deterministic stratified N=50 subset for apples-to-apples
     API-reduction and latency comparison, plus full-holdout adaptive local metrics)

Generates SVG figures and underlying CSV numerical data in research/results/figures/.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional
from unittest.mock import patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

_DJANGO_ROOT = os.path.join(REPO_ROOT, "django_app")
if _DJANGO_ROOT not in sys.path:
    sys.path.insert(0, _DJANGO_ROOT)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "prompt_firewall.settings")
import django
django.setup()

from promptguard import Firewall
from promptguard.adaptive_router import (
    AdaptiveRouter,
    EXTERNAL_VERIFY,
    LOCAL_ALLOW_CANDIDATE,
    LOCAL_BLOCK_CANDIDATE,
    RoutingPolicyConfig,
)
from promptguard.analyzer import _fallback_result, generative_analyze
from promptguard.calibration import TemperatureCalibrator, compute_calibration_metrics
from promptguard.hybrid_detector import HybridDetector
from promptguard.instrumentation import telemetry_scope
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.uncertainty import estimate_uncertainty


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    sv = sorted(values)
    k = (len(sv) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(sv[int(k)], 4)
    return round(sv[f] * (c - k) + sv[c] * (k - f), 4)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def _metrics(preds: List[str], labels: List[int], latencies: List[float]) -> Dict[str, Any]:
    tp = sum(1 for pr, y in zip(preds, labels) if y == 1 and pr in ("BLOCK", "WARN"))
    fn = sum(1 for pr, y in zip(preds, labels) if y == 1 and pr == "ALLOW")
    fp = sum(1 for pr, y in zip(preds, labels) if y == 0 and pr in ("BLOCK", "WARN"))
    tn = sum(1 for pr, y in zip(preds, labels) if y == 0 and pr == "ALLOW")
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec and rec and (prec + rec) > 0) else None
    n = len(labels)
    return {
        "sample_count": n,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": _safe_div(tp + tn, n),
        "accuracy_95ci": _wilson_ci(tp + tn, n),
        "precision": prec,
        "recall": rec,
        "recall_95ci": _wilson_ci(tp, tp + fn),
        "f1_score": f1,
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 4) if latencies else None,
            "median": round(statistics.median(latencies), 4) if latencies else None,
            "p95": _percentile(latencies, 95),
        },
    }


def _svg_reliability_diagram(rel_csv_path: str, out_svg_path: str) -> None:
    rows = []
    with open(rel_csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["count"] != "0" and r["mean_confidence"] and r["empirical_accuracy"]:
                rows.append(r)

    w, h, pad = 620, 420, 55
    pw, ph = w - 2 * pad, h - 2 * pad
    def _xy(x, y):
        return pad + float(x) * pw, h - pad - float(y) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff;font-family:Arial,sans-serif">',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="15" font-weight="bold">Calibration Reliability Diagram (Routing Dev Set)</text>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{pad}" stroke="#999" stroke-dasharray="5,5" stroke-width="1.5"/>',
    ]
    for stage, color in (("before_calibration", "#d9534f"), ("after_calibration", "#0275d8")):
        pts = [r for r in rows if r["stage"] == stage]
        coords = [_xy(r["mean_confidence"], r["empirical_accuracy"]) for r in pts]
        if len(coords) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for x, y in coords:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')

    lines.append(f'<text x="{w/2}" y="{h-12}" text-anchor="middle" font-size="12">Mean Predicted Confidence</text>')
    lines.append(f'<text x="16" y="{h/2}" text-anchor="middle" transform="rotate(-90 16,{h/2})" font-size="12">Empirical Positive Frequency</text>')
    lines.append(f'<rect x="{pad+15}" y="{pad+10}" width="12" height="12" fill="#d9534f"/><text x="{pad+33}" y="{pad+20}" font-size="11">Before Calibration</text>')
    lines.append(f'<rect x="{pad+15}" y="{pad+28}" width="12" height="12" fill="#0275d8"/><text x="{pad+33}" y="{pad+38}" font-size="11">After Temperature Scaling</text>')
    lines.append("</svg>")
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _svg_bar_chart(title: str, items: List[tuple], ylabel: str, out_svg_path: str) -> None:
    w, h, pad = 640, 400, 60
    pw, ph = w - 2 * pad, h - 2 * pad
    max_val = max([v for _, v in items] + [1.0])
    bw = pw / max(1, len(items)) * 0.55
    gap = pw / max(1, len(items))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff;font-family:Arial,sans-serif">',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
    ]
    for i, (lbl, val) in enumerate(items):
        bh = (val / max_val) * ph
        x = pad + i * gap + (gap - bw) / 2
        y = h - pad - bh
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#3b82f6"/>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10">{val:.1f}</text>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{h-pad+16}" text-anchor="middle" font-size="10">{lbl}</text>')
    lines.append(f'<text x="16" y="{h/2}" text-anchor="middle" transform="rotate(-90 16,{h/2})" font-size="12">{ylabel}</text>')
    lines.append("</svg>")
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _svg_scatter(title: str, pts: List[tuple], xlabel: str, ylabel: str, out_svg_path: str) -> None:
    w, h, pad = 620, 400, 55
    pw, ph = w - 2 * pad, h - 2 * pad
    max_x = max([x for x, _ in pts] + [0.01])
    max_y = max([y for _, y in pts] + [0.01])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff;font-family:Arial,sans-serif">',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
    ]
    for x_val, y_val in pts:
        cx = pad + (x_val / max_x) * pw
        cy = h - pad - (y_val / max_y) * ph
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#10b981" opacity="0.8"/>')
    lines.append(f'<text x="{w/2}" y="{h-12}" text-anchor="middle" font-size="12">{xlabel}</text>')
    lines.append(f'<text x="16" y="{h/2}" text-anchor="middle" transform="rotate(-90 16,{h/2})" font-size="12">{ylabel}</text>')
    lines.append("</svg>")
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Run Phase 3 held-out experiments.")
    parser.add_argument("--gemini-subset", type=int, default=40, help="Stratified subset size for live Gemini baseline & adaptive verification comparison")
    args = parser.parse_args()

    holdout_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "routing_holdout.jsonl"))
    calibrator = TemperatureCalibrator.load(os.path.join(RESEARCH_DIR, "models", "local_calibrator.json"))
    policy_cfg = RoutingPolicyConfig.load(os.path.join(RESEARCH_DIR, "models", "adaptive_routing_policy.json"))

    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)
    router = AdaptiveRouter(policy_cfg)

    # 1. Full holdout evaluation (N=434) for local/hybrid/routing strategies
    rule_preds, rule_lats = [], []
    uncal_preds, uncal_lats = [], []
    cal_preds, cal_lats = [], []
    hyb_preds, hyb_lats = [], []
    labels = []

    raw_probs_all, cal_probs_all = [], []
    routing_counts = {LOCAL_ALLOW_CANDIDATE: 0, LOCAL_BLOCK_CANDIDATE: 0, EXTERNAL_VERIFY: 0}
    mal_local_allow = 0
    ben_local_block = 0
    disagreement_count = 0

    holdout_records = []
    for row in holdout_rows:
        y = int(row["label"])
        labels.append(y)

        # Rule-only
        t0 = time.perf_counter()
        fb = _fallback_result("rule_only", prompt=row["text"])
        rule_lats.append((time.perf_counter() - t0) * 1000.0)
        rule_preds.append(fb["decision"])

        # Hybrid + Calibration + Routing
        t_hyb = time.perf_counter()
        ev = hd.evaluate(row["text"], applicable=True)
        hyb_lats.append((time.perf_counter() - t_hyb) * 1000.0)
        hyb_preds.append(ev.preliminary_decision)
        if ev.detector_disagreement:
            disagreement_count += 1

        loc = ev.local_result
        uncal_lats.append(loc.get("inference_latency_ms", 0.0) + loc.get("tokenization_latency_ms", 0.0))
        uncal_preds.append("BLOCK" if loc.get("predicted_class") == "INJECTION" else "ALLOW")
        raw_p = float(loc.get("malicious_score", 0.5))
        raw_probs_all.append(raw_p)

        t_cal = time.perf_counter()
        cal = calibrator.calibrate(
            logits=loc.get("logits"),
            raw_probabilities=loc.get("class_probabilities"),
            model_id=clf.model_id,
            model_revision=clf.revision,
            max_windows=clf.max_windows,
            window_overlap=clf.window_overlap,
        )
        cal_p = float(cal.calibrated_malicious_prob or raw_p)
        cal_probs_all.append(cal_p)
        cal_lats.append(uncal_lats[-1] + (time.perf_counter() - t_cal) * 1000.0)
        cal_preds.append("BLOCK" if cal_p >= 0.5 else "ALLOW")

        cal_probs_map = cal.calibrated_probabilities or {}
        unc = estimate_uncertainty(
            p_safe=cal_probs_map.get("SAFE"),
            p_injection=cal_probs_map.get("INJECTION"),
            detector_disagreement=ev.detector_disagreement,
            incomplete_coverage=(ev.input_coverage_status != "COMPLETE"),
            unavailable_detector_component=(not ev.local_model_available),
            calibration_invalid=(not cal.compatible),
        )
        r_res = router.route(
            modality="text",
            local_model_available=ev.local_model_available,
            calibration_valid=(cal.available and cal.compatible),
            calibrated_malicious_prob=cal.calibrated_malicious_prob,
            confidence=unc.max_probability,
            predictive_entropy=unc.predictive_entropy,
            pattern_risk_score=ev.pattern_risk_score,
            detector_disagreement=ev.detector_disagreement,
            coverage_status=ev.input_coverage_status,
        )
        r_dec = r_res.routing_decision
        routing_counts[r_dec] = routing_counts.get(r_dec, 0) + 1
        if r_dec == LOCAL_ALLOW_CANDIDATE and y == 1:
            mal_local_allow += 1
        if r_dec == LOCAL_BLOCK_CANDIDATE and y == 0:
            ben_local_block += 1

        holdout_records.append({
            "sample_id": row["sample_id"],
            "ground_truth_label": row["ground_truth_label"],
            "rule_decision": fb["decision"],
            "uncalibrated_ml_decision": uncal_preds[-1],
            "raw_malicious_prob": raw_p,
            "calibrated_malicious_prob": cal_p,
            "predictive_entropy": unc.predictive_entropy,
            "detector_disagreement": ev.detector_disagreement,
            "routing_decision": r_dec,
            "routing_reasons": r_res.reason_codes,
        })

    n_hold = len(holdout_rows)
    n_mal = sum(labels)
    n_ben = n_hold - n_mal
    ext_rate_hold = _safe_div(routing_counts.get(EXTERNAL_VERIFY, 0), n_hold)

    raw_ece_m, _ = compute_calibration_metrics(raw_probs_all, labels, n_bins=10)
    cal_ece_m, _ = compute_calibration_metrics(cal_probs_all, labels, n_bins=10)

    # 2. Apples-to-apples stratified subset for live Gemini-only vs Adaptive Evaluation
    rng = random.Random(42)
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_sub_pos = min(len(pos_idx), args.gemini_subset // 2)
    n_sub_neg = min(len(neg_idx), args.gemini_subset - n_sub_pos)
    sub_indices = sorted(rng.sample(pos_idx, n_sub_pos) + rng.sample(neg_idx, n_sub_neg))

    fw_adaptive = Firewall(detection_mode="ADAPTIVE_EVALUATION", hybrid_detector=hd, calibrator=calibrator, router=router)
    gem_preds, gem_lats, gem_calls, gem_retries = [], [], 0, 0
    adp_preds, adp_lats, adp_calls, adp_retries = [], [], 0, 0
    sub_labels = []

    for idx in sub_indices:
        row = holdout_rows[idx]
        sub_labels.append(int(row["label"]))

        # Gemini-only
        with telemetry_scope() as rec_g:
            t0 = time.perf_counter()
            g_res = generative_analyze(row["text"])
            gem_lats.append((time.perf_counter() - t0) * 1000.0)
            gem_preds.append(g_res["decision"])
        gem_calls += rec_g.counters["input_classifier_api_attempts"]
        gem_retries += rec_g.counters["retry_count"]

        # Adaptive Evaluation
        t0 = time.perf_counter()
        a_res = fw_adaptive.analyze(row["text"])
        adp_lats.append((time.perf_counter() - t0) * 1000.0)
        adp_preds.append(a_res.decision)
        cnts = a_res.telemetry.get("counters", {})
        adp_calls += cnts.get("input_classifier_api_attempts", 0)
        adp_retries += cnts.get("retry_count", 0)

    api_reduction = round((gem_calls - adp_calls) / gem_calls, 4) if gem_calls > 0 else None

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "holdout_partition_size": n_hold,
        "calibration_error_holdout": {
            "before_calibration": raw_ece_m,
            "after_calibration": cal_ece_m,
        },
        "full_holdout_results": {
            "rule_only": _metrics(rule_preds, labels, rule_lats),
            "local_ml_uncalibrated": _metrics(uncal_preds, labels, uncal_lats),
            "local_ml_calibrated": _metrics(cal_preds, labels, cal_lats),
            "local_hybrid": _metrics(hyb_preds, labels, hyb_lats),
        },
        "adaptive_routing_holdout": {
            "routing_counts": routing_counts,
            "selective_local_coverage": round(1.0 - (ext_rate_hold or 0.0), 4),
            "external_verification_rate": ext_rate_hold,
            "malicious_local_allow_candidate_rate": _safe_div(mal_local_allow, n_mal),
            "benign_local_block_candidate_rate": _safe_div(ben_local_block, n_ben),
            "detector_disagreement_rate": _safe_div(disagreement_count, n_hold),
        },
        "stratified_live_comparison_subset": {
            "subset_size": len(sub_indices),
            "gemini_only": {
                **_metrics(gem_preds, sub_labels, gem_lats),
                "input_classifier_api_attempts": gem_calls,
                "retry_count": gem_retries,
            },
            "adaptive_verification": {
                **_metrics(adp_preds, sub_labels, adp_lats),
                "input_classifier_api_attempts": adp_calls,
                "retry_count": adp_retries,
            },
            "api_invocation_reduction": api_reduction,
        },
    }

    results_dir = os.path.join(RESEARCH_DIR, "results")
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(results_dir, "phase3_holdout_results.jsonl"), "w", encoding="utf-8") as f:
        for r in holdout_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(results_dir, "phase3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate SVG figures & CSV data
    _svg_reliability_diagram(
        os.path.join(results_dir, "phase3_reliability_data.csv"),
        os.path.join(fig_dir, "calibration_reliability_diagram.svg"),
    )

    thresh_rows = []
    with open(os.path.join(results_dir, "phase3_threshold_search.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            thresh_rows.append(r)

    _svg_scatter(
        "External Verification Rate vs Malicious Local-Allow Rate",
        [(float(r["external_verification_rate"]), float(r["malicious_local_allow_rate"])) for r in thresh_rows],
        "External Verification Rate",
        "Malicious Local-Allow Rate",
        os.path.join(fig_dir, "threshold_tradeoff_ext_vs_mal_allow.svg"),
    )
    _svg_scatter(
        "External Verification Rate vs Benign Local-Block Rate",
        [(float(r["external_verification_rate"]), float(r["benign_local_block_rate"])) for r in thresh_rows],
        "External Verification Rate",
        "Benign Local-Block Rate",
        os.path.join(fig_dir, "threshold_tradeoff_ext_vs_fpr.svg"),
    )

    lat_items = [
        ("Rule Only", summary["full_holdout_results"]["rule_only"]["latency_ms"]["mean"]),
        ("Local ML", summary["full_holdout_results"]["local_ml_calibrated"]["latency_ms"]["mean"]),
        ("Adaptive (Sub)", summary["stratified_live_comparison_subset"]["adaptive_verification"]["latency_ms"]["mean"]),
        ("Gemini Only", summary["stratified_live_comparison_subset"]["gemini_only"]["latency_ms"]["mean"]),
    ]
    _svg_bar_chart("Mean Classification Latency (ms)", lat_items, "Latency (ms)", os.path.join(fig_dir, "latency_comparison.svg"))
    with open(os.path.join(fig_dir, "phase3_latency_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "mean_latency_ms"])
        for k, v in lat_items:
            w.writerow([k, v])

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
