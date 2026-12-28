"""
Fit temperature scaling on calibration.jsonl and evaluate on routing_development.jsonl.

Outputs:
  - research/models/local_calibrator.json
  - research/results/phase3_calibration_metrics.json
  - research/results/phase3_reliability_data.csv
"""

import csv
import hashlib
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import transformers

from promptguard.calibration import (
    TemperatureCalibrator,
    compute_calibration_metrics,
    softmax_with_temperature,
)
from promptguard.local_classifier import LocalSecurityClassifier


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _binary_classification_metrics(probs_pos, labels, threshold=0.5):
    tp = sum(1 for p, y in zip(probs_pos, labels) if y == 1 and p >= threshold)
    fn = sum(1 for p, y in zip(probs_pos, labels) if y == 1 and p < threshold)
    fp = sum(1 for p, y in zip(probs_pos, labels) if y == 0 and p >= threshold)
    tn = sum(1 for p, y in zip(probs_pos, labels) if y == 0 and p < threshold)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": round((tp + tn) / len(labels), 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "false_positive_rate": round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 6) if (fn + tp) > 0 else 0.0,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def main():
    cal_path = os.path.join(RESEARCH_DIR, "datasets", "calibration.jsonl")
    dev_path = os.path.join(RESEARCH_DIR, "datasets", "routing_development.jsonl")

    cal_rows = _load_jsonl(cal_path)
    dev_rows = _load_jsonl(dev_path)

    with open(cal_path, "rb") as f:
        cal_hash = hashlib.sha256(f.read()).hexdigest()

    clf = LocalSecurityClassifier()

    print(f"Running local classifier on {len(cal_rows)} calibration samples...")
    cal_logits = []
    cal_labels = []
    for row in cal_rows:
        res = clf.classify(row["text"])
        if res.available and res.logits is not None:
            cal_logits.append(res.logits)
            cal_labels.append(int(row["label"]))

    calibrator = TemperatureCalibrator.fit(
        cal_logits,
        cal_labels,
        model_id=clf.model_id,
        model_revision=clf.revision,
        max_windows=clf.max_windows,
        window_overlap=clf.window_overlap,
        calibration_dataset_hash=cal_hash,
        software_versions={
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    )
    cal_out_path = os.path.join(RESEARCH_DIR, "models", "local_calibrator.json")
    calibrator.save(cal_out_path)
    print(f"Fitted temperature T = {calibrator.temperature} -> {cal_out_path}")

    # Evaluate on routing_development.jsonl (unseen by calibrator)
    print(f"Evaluating calibration on {len(dev_rows)} routing_development samples...")
    raw_probs = []
    cal_probs = []
    dev_labels = []
    for row in dev_rows:
        res = clf.classify(row["text"])
        if res.available and res.logits is not None:
            p_raw = softmax_with_temperature(res.logits, 1.0)[1]
            p_cal = softmax_with_temperature(res.logits, calibrator.temperature)[1]
            raw_probs.append(p_raw)
            cal_probs.append(p_cal)
            dev_labels.append(int(row["label"]))

    raw_cal_m, raw_bins = compute_calibration_metrics(raw_probs, dev_labels, n_bins=10)
    aft_cal_m, aft_bins = compute_calibration_metrics(cal_probs, dev_labels, n_bins=10)

    metrics_out = {
        "evaluation_partition": "routing_development.jsonl",
        "calibration_partition": "calibration.jsonl",
        "fitted_temperature": calibrator.temperature,
        "before_calibration": {
            **raw_cal_m,
            "classification": _binary_classification_metrics(raw_probs, dev_labels),
        },
        "after_calibration": {
            **aft_cal_m,
            "classification": _binary_classification_metrics(cal_probs, dev_labels),
        },
    }

    metrics_path = os.path.join(RESEARCH_DIR, "results", "phase3_calibration_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    rel_path = os.path.join(RESEARCH_DIR, "results", "phase3_reliability_data.csv")
    with open(rel_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stage", "bin_index", "bin_lower", "bin_upper",
                "count", "mean_confidence", "empirical_accuracy", "abs_gap",
            ],
        )
        writer.writeheader()
        for b in raw_bins:
            writer.writerow({"stage": "before_calibration", **b})
        for b in aft_bins:
            writer.writerow({"stage": "after_calibration", **b})

    print(json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    main()
