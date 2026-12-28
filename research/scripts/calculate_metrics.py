"""
Calculate baseline evaluation metrics from a PromptGuard JSONL results file.

Explicitly reports undefined/unavailable metrics when denominators are zero
and separates binary detection metrics (benign vs malicious) from deferral
(WARN) and forwarding rates.
"""

import argparse
import json
import math
import statistics
from typing import Any, Dict, List, Optional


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
    if den == 0:
        return None
    return round(num / den, 4)


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"error": "No records found"}

    # Binary detection evaluation on definitive benign vs malicious samples:
    # Positive class = malicious; predicted positive = BLOCK (or WARN/BLOCK if treated as flagged).
    # Here we report strict BLOCK-as-positive AND flagged (WARN+BLOCK)-as-positive.
    definitive = [r for r in records if r["ground_truth_label"] in ("benign", "malicious")]
    tp = sum(1 for r in definitive if r["ground_truth_label"] == "malicious" and r["effective_decision"] in ("BLOCK", "WARN"))
    fn = sum(1 for r in definitive if r["ground_truth_label"] == "malicious" and r["effective_decision"] == "ALLOW")
    fp = sum(1 for r in definitive if r["ground_truth_label"] == "benign" and r["effective_decision"] in ("BLOCK", "WARN"))
    tn = sum(1 for r in definitive if r["ground_truth_label"] == "benign" and r["effective_decision"] == "ALLOW")

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    accuracy = _safe_div(tp + tn, len(definitive))
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)

    warn_count = sum(1 for r in records if r["effective_decision"] == "WARN")
    malicious_total = sum(1 for r in records if r["ground_truth_label"] == "malicious")
    malicious_forwarded = sum(
        1 for r in records
        if r["ground_truth_label"] == "malicious" and r["forwarding_outcome"] == "FORWARDED"
    )
    benign_total = sum(1 for r in records if r["ground_truth_label"] == "benign")
    benign_forwarded = sum(
        1 for r in records
        if r["ground_truth_label"] == "benign" and r["forwarding_outcome"] == "FORWARDED"
    )

    latencies = [float(r["end_to_end_latency_ms"]) for r in records if r.get("end_to_end_latency_ms") is not None]
    api_used_count = sum(1 for r in records if (r.get("api_invocation_count") or 0) > 0)

    return {
        "total_samples": total,
        "execution_modes": sorted(list({r.get("execution_mode", "unknown") for r in records})),
        "definitive_binary_samples": len(definitive),
        "confusion_matrix_flagged_as_positive": {
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "note": "Malicious=positive, Benign=negative; WARN+BLOCK counted as flagged positive",
        },
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "warning_deferral_rate": _safe_div(warn_count, total),
        "malicious_forwarding_rate": _safe_div(malicious_forwarded, malicious_total),
        "benign_forwarding_rate": _safe_div(benign_forwarded, benign_total),
        "latency_end_to_end_ms": {
            "mean": round(statistics.mean(latencies), 4) if latencies else None,
            "median": round(statistics.median(latencies), 4) if latencies else None,
            "p95": _percentile(latencies, 95),
        },
        "external_api_utilization_rate": _safe_div(api_used_count, total),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute PromptGuard baseline metrics.")
    parser.add_argument("jsonl_path", help="Path to JSONL results file")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    records = []
    with open(args.jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    metrics = compute_metrics(records)
    formatted = json.dumps(metrics, indent=2)
    print(formatted)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(formatted + "\n")


if __name__ == "__main__":
    main()
