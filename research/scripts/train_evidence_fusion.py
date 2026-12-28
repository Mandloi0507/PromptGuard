"""
Experimental Lightweight Supervised Evidence Fusion (Phase 5, Section 4).

Fits a regularized LogisticRegression (L2) on calibration.jsonl (N=578)
using only local, non-leaky evidence features, and evaluates on
routing_development.jsonl (N=434). Never touches final_text_test.jsonl.

Formulation:
    p_fusion = sigmoid(beta_0 + sum(beta_i * x_i_std))
"""

import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from promptguard.calibration import TemperatureCalibrator, compute_calibration_metrics
from promptguard.context_engine import ContextEngine
from promptguard.hybrid_detector import HybridDetector
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.provenance import SourceCategory, build_provenance
from promptguard.uncertainty import estimate_uncertainty

FEATURE_NAMES = [
    "ml_prob",
    "logit_margin",
    "pattern_risk_norm",
    "detector_disagreement",
    "predictive_entropy",
    "input_truncated",
    "ctx_edu_or_sec",
    "ctx_quoted_suspicious",
]


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_features(text: str, hd: HybridDetector, cal: TemperatureCalibrator, ctx_engine: ContextEngine) -> list:
    ev = hd.evaluate(text, applicable=True)
    loc = ev.local_result
    logits = loc.get("logits") or [0.0, 0.0]
    logit_margin = float(logits[1]) - float(logits[0])
    ml_prob = float(loc.get("malicious_score") or 0.5)

    cal_res = cal.calibrate(
        logits=logits,
        raw_probabilities=loc.get("class_probabilities"),
        model_id=hd.classifier.model_id,
        model_revision=hd.classifier.revision,
        max_windows=hd.classifier.max_windows,
        window_overlap=hd.classifier.window_overlap,
    )
    cp = cal_res.calibrated_probabilities or {}
    unc = estimate_uncertainty(p_safe=cp.get("SAFE"), p_injection=cp.get("INJECTION"))
    prov = build_provenance(
        source_category=SourceCategory.USER_MESSAGE,
        input_modality="text",
        content_for_hash=text,
        coverage_status=ev.input_coverage_status,
    ).to_dict()
    ctx = ctx_engine.analyze(text=text, hybrid_evidence=ev.to_dict(), provenance=prov)

    return [
        ml_prob,
        logit_margin,
        float(ev.pattern_risk_score or 0.0) / 100.0,
        1.0 if ev.detector_disagreement else 0.0,
        float(unc.predictive_entropy if unc.predictive_entropy is not None else 1.0),
        1.0 if loc.get("input_truncated") else 0.0,
        1.0 if (ctx.context_evidence.get("educational_framing") or ctx.context_evidence.get("security_topic_markers")) else 0.0,
        1.0 if ctx.context_evidence.get("suspicious_in_quotes") else 0.0,
    ]


def main():
    cal_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "calibration.jsonl"))
    dev_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "routing_development.jsonl"))
    cal = TemperatureCalibrator.load(os.path.join(RESEARCH_DIR, "models", "local_calibrator.json"))
    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)
    ctx_engine = ContextEngine()

    X_cal = np.array([extract_features(r["text"], hd, cal, ctx_engine) for r in cal_rows], dtype=np.float64)
    y_cal = np.array([int(r["label"]) for r in cal_rows], dtype=np.int64)

    X_dev = np.array([extract_features(r["text"], hd, cal, ctx_engine) for r in dev_rows], dtype=np.float64)
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=np.int64)

    scaler = StandardScaler()
    X_cal_s = scaler.fit_transform(X_cal)
    X_dev_s = scaler.transform(X_dev)

    # Select regularization C via 5-fold CV AUROC on calibration.jsonl
    best_c, best_cv = 1.0, -1.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for c_val in (0.01, 0.1, 1.0, 10.0):
        lr = LogisticRegression(C=c_val, penalty="l2", max_iter=1000, random_state=42)
        scores = cross_val_score(lr, X_cal_s, y_cal, cv=cv, scoring="roc_auc")
        if float(scores.mean()) > best_cv:
            best_cv = float(scores.mean())
            best_c = c_val

    t0 = time.perf_counter()
    model = LogisticRegression(C=best_c, penalty="l2", max_iter=1000, random_state=42)
    model.fit(X_cal_s, y_cal)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dev_probs = model.predict_proba(X_dev_s)[:, 1]
    inf_ms_total = (time.perf_counter() - t1) * 1000.0
    dev_preds = (dev_probs >= 0.5).astype(int)

    cal_m, _ = compute_calibration_metrics(dev_probs.tolist(), y_dev.tolist(), n_bins=10)
    dev_eval = {
        "accuracy": round(float((dev_preds == y_dev).mean()), 4),
        "precision": round(float(precision_score(y_dev, dev_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_dev, dev_preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_dev, dev_preds, zero_division=0)), 4),
        "auroc": round(float(roc_auc_score(y_dev, dev_probs)), 4),
        "brier": round(float(brier_score_loss(y_dev, dev_probs)), 4),
        "ece": cal_m["ece"],
        "nll": cal_m["nll"],
    }

    artifact = {
        "artifact_version": "phase5-fusion-lr-v1",
        "model_type": "LogisticRegression_L2",
        "regularization_C": best_c,
        "cv_5fold_roc_auc_on_calibration": round(best_cv, 4),
        "train_samples": len(y_cal),
        "train_class_balance": {"benign": int((y_cal == 0).sum()), "malicious": int((y_cal == 1).sum())},
        "dev_samples": len(y_dev),
        "feature_names": FEATURE_NAMES,
        "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
        "intercept": round(float(model.intercept_[0]), 6),
        "coefficients": {name: round(float(c), 6) for name, c in zip(FEATURE_NAMES, model.coef_[0])},
        "train_time_ms": round(train_ms, 3),
        "dev_batch_inference_ms": round(inf_ms_total, 4),
        "compatible_local_model_id": clf.model_id,
        "compatible_local_model_revision": clf.revision,
        "dev_evaluation": dev_eval,
    }

    out_path = os.path.join(RESEARCH_DIR, "models", "experimental_evidence_fusion.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
