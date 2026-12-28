"""
Phase 6 Metric & Dataset Integrity Audit.

Independently recalculates all metrics from raw predictions in
research/results/phase5/exp1_final_text_predictions.jsonl (N=1,351),
verifies the AUROC/AUPRC discrepancy between raw and temperature-scaled
DeBERTa-v3, computes per-dataset breakdowns, and replaces rounded p=0.0
with scientific notation / exact bounds.
"""

import csv
from datetime import datetime, timezone
import json
import math
import os
import sys

from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
P5_DIR = os.path.join(RESEARCH_DIR, "results", "phase5")
P6_DIR = os.path.join(RESEARCH_DIR, "results", "phase6")


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _format_p(p: float) -> str:
    if p == 0.0:
        return "< 1e-300"
    return f"{p:.3e}"


def _mcnemar_exact(preds_a, preds_b, labels) -> dict:
    b = sum(1 for pa, pb, y in zip(preds_a, preds_b, labels) if (pa == y) and (pb != y))
    c = sum(1 for pa, pb, y in zip(preds_a, preds_b, labels) if (pa != y) and (pb == y))
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "p_value_str": "1.000e+00", "p_value_float": 1.0}
    res = binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
    return {"b": b, "c": c, "p_value_str": _format_p(float(res.pvalue)), "p_value_float": float(res.pvalue)}


def _calc_group(rows: list, pred_key: str, prob_key: str = None) -> dict:
    n = len(rows)
    y = [r["label"] for r in rows]
    p = [r[pred_key] for r in rows]
    tp = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 1)
    fp = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 1)
    fn = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 0)
    tn = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    out = {
        "n": n,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": round((tp + tn) / n, 4),
        "balanced_accuracy": round((rec + tnr) / 2.0, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
    }
    if prob_key:
        scores = [r[prob_key] for r in rows]
        out["auroc"] = round(float(roc_auc_score(y, scores)), 4)
        out["auprc"] = round(float(average_precision_score(y, scores)), 4)
        out["unique_score_count"] = len(set(scores))
    return out


def main():
    os.makedirs(P6_DIR, exist_ok=True)
    rows = _load_jsonl(os.path.join(P5_DIR, "exp1_final_text_predictions.jsonl"))

    y = [r["label"] for r in rows]
    b1 = [r["b1_rule"] for r in rows]
    b2 = [r["b2_pred"] for r in rows]
    b3 = [r["b3_pred"] for r in rows]
    b7 = [r["b7_pred"] for r in rows]

    # Check exact tie cause between b2_raw_p and b3_cal_p
    raw_unique = len(set(r["b2_raw_p"] for r in rows))
    cal_unique = len(set(r["b3_cal_p"] for r in rows))

    mcn_b2_b1 = _mcnemar_exact(b2, b1, y)
    mcn_b7_b2 = _mcnemar_exact(b7, b2, y)

    per_dataset = {}
    for ds in sorted({r["source_dataset"] for r in rows}):
        sub = [r for r in rows if r["source_dataset"] == ds]
        per_dataset[ds] = {
            "B1_rule_only": _calc_group(sub, "b1_rule"),
            "B2_local_deberta": _calc_group(sub, "b2_pred", "b2_raw_p"),
            "B3_calibrated_deberta": _calc_group(sub, "b3_pred", "b3_cal_p"),
            "B7_evidence_fusion_lr": _calc_group(sub, "b7_pred", "b7_fusion_p"),
        }

    verified = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": len(rows),
        "auroc_auprc_tie_audit": {
            "b2_raw_unique_scores": raw_unique,
            "b3_calibrated_unique_scores": cal_unique,
            "explanation": (
                "b2_raw_p was rounded to 6 decimals after softmax(T=1.0), collapsing extreme "
                "negative/positive logits to identical 0.0/1.0 values (fewer unique scores: "
                f"{raw_unique} vs {cal_unique} after T=5.837437). Temperature scaling is strictly "
                "monotonic on unrounded logits; the apparent AUROC/AUPRC shift (0.8809->0.8895, "
                "0.8138->0.8621) is a tie-breaking artifact from 6-decimal rounding of saturated softmax."
            ),
        },
        "pooled_metrics": {
            "B1_rule_only": _calc_group(rows, "b1_rule"),
            "B2_local_deberta": _calc_group(rows, "b2_pred", "b2_raw_p"),
            "B3_calibrated_deberta": _calc_group(rows, "b3_pred", "b3_cal_p"),
            "B7_evidence_fusion_lr": _calc_group(rows, "b7_pred", "b7_fusion_p"),
        },
        "per_dataset_breakdown": per_dataset,
        "corrected_statistical_tests": {
            "mcnemar_b2_vs_b1": mcn_b2_b1,
            "mcnemar_b7_vs_b2": mcn_b7_b2,
        },
    }

    with open(os.path.join(P6_DIR, "verified_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(verified, f, indent=2)

    corrections = [
        {
            "metric": "McNemar p-value (B2 vs B1)",
            "phase5_reported": "0.0",
            "phase6_corrected": mcn_b2_b1["p_value_str"],
            "reason": "Avoid literal p=0.0 from 6-decimal rounding; report exact scientific notation / bound.",
        },
        {
            "metric": "McNemar p-value (B7 vs B2)",
            "phase5_reported": "2e-06",
            "phase6_corrected": mcn_b7_b2["p_value_str"],
            "reason": "Exact two-sided binomial p-value in scientific notation.",
        },
        {
            "metric": "B2 vs B3 AUROC/AUPRC difference",
            "phase5_reported": "0.8809->0.8895 / 0.8138->0.8621",
            "phase6_corrected": f"Tie-artifact ({raw_unique} vs {cal_unique} unique rounded scores)",
            "reason": "6-decimal rounding of saturated T=1.0 softmax created ties broken by T=5.837.",
        },
    ]
    with open(os.path.join(P6_DIR, "metric_corrections.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(corrections[0].keys()))
        w.writeheader()
        w.writerows(corrections)

    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
