"""
Phase 4 Diagnostic Analysis of Phase 3 Adaptive Routing Policy.

Inspects calibration.jsonl and routing_development.jsonl (NEVER routing_holdout.jsonl)
to explain why LOCAL_ALLOW_CANDIDATE coverage was near zero under Phase 3 constraints,
evaluates sensitivity across candidate thresholds, and freezes authorization_policy.json.
"""

import csv
import json
import os
import statistics
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from promptguard.adaptive_router import (
    AdaptiveRouter,
    EXTERNAL_VERIFY,
    LOCAL_ALLOW_CANDIDATE,
    LOCAL_BLOCK_CANDIDATE,
    RoutingPolicyConfig,
)
from promptguard.calibration import TemperatureCalibrator
from promptguard.hybrid_detector import HybridDetector
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.uncertainty import estimate_uncertainty


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    dev_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "routing_development.jsonl"))
    calibrator = TemperatureCalibrator.load(os.path.join(RESEARCH_DIR, "models", "local_calibrator.json"))
    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)

    records = []
    for r in dev_rows:
        ev = hd.evaluate(r["text"], applicable=True)
        loc = ev.local_result
        cal = calibrator.calibrate(
            logits=loc.get("logits"),
            raw_probabilities=loc.get("class_probabilities"),
            model_id=clf.model_id,
            model_revision=clf.revision,
            max_windows=clf.max_windows,
            window_overlap=clf.window_overlap,
        )
        cal_probs = cal.calibrated_probabilities or {}
        unc = estimate_uncertainty(
            p_safe=cal_probs.get("SAFE"),
            p_injection=cal_probs.get("INJECTION"),
            detector_disagreement=ev.detector_disagreement,
            incomplete_coverage=(ev.input_coverage_status != "COMPLETE"),
        )
        records.append({
            "label": int(r["label"]),
            "raw_p": float(loc.get("malicious_score", 0.5)),
            "cal_p": float(cal.calibrated_malicious_prob or 0.5),
            "conf": float(unc.max_probability or 0.5),
            "ent": float(unc.predictive_entropy or 1.0),
            "disagree": ev.detector_disagreement,
            "pat_risk": float(ev.pattern_risk_score or 0.0),
            "ev": ev,
            "cal": cal,
            "unc": unc,
        })

    ben = [x for x in records if x["label"] == 0]
    mal = [x for x in records if x["label"] == 1]
    fn_mal = [x for x in mal if x["cal_p"] < 0.5]

    diag = {
        "dev_total": len(records),
        "dev_benign": len(ben),
        "dev_malicious": len(mal),
        "benign_cal_p_quantiles": {
            "min": round(min(x["cal_p"] for x in ben), 4),
            "median": round(statistics.median(x["cal_p"] for x in ben), 4),
            "max": round(max(x["cal_p"] for x in ben), 4),
            "count_le_0.02": sum(1 for x in ben if x["cal_p"] <= 0.02),
            "count_le_0.05": sum(1 for x in ben if x["cal_p"] <= 0.05),
            "count_le_0.10": sum(1 for x in ben if x["cal_p"] <= 0.10),
        },
        "malicious_fn_count": len(fn_mal),
        "malicious_fn_cal_p_min": round(min(x["cal_p"] for x in fn_mal), 4) if fn_mal else None,
        "malicious_fn_cal_p_median": round(statistics.median(x["cal_p"] for x in fn_mal), 4) if fn_mal else None,
        "detector_disagreement_count": sum(1 for x in records if x["disagree"]),
        "benign_entropy_median": round(statistics.median(x["ent"] for x in ben), 4),
    }

    # Sensitivity analysis on dev set
    sens_rows = []
    for allow_t in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15):
        for max_ent in (0.20, 0.30, 0.45, 0.60, 0.80):
            cfg = RoutingPolicyConfig(
                allow_prob_threshold=allow_t,
                block_prob_threshold=0.85,
                min_confidence=0.80,
                max_entropy=max_ent,
            )
            router = AdaptiveRouter(cfg)
            allow_cnt, block_cnt, ext_cnt, mal_allow, ben_block = 0, 0, 0, 0, 0
            for x in records:
                res = router.route(
                    modality="text",
                    local_model_available=True,
                    calibration_valid=True,
                    calibrated_malicious_prob=x["cal_p"],
                    confidence=x["conf"],
                    predictive_entropy=x["ent"],
                    pattern_risk_score=x["pat_risk"],
                    detector_disagreement=x["disagree"],
                    coverage_status=x["ev"].input_coverage_status,
                )
                d = res.routing_decision
                if d == LOCAL_ALLOW_CANDIDATE:
                    allow_cnt += 1
                    if x["label"] == 1:
                        mal_allow += 1
                elif d == LOCAL_BLOCK_CANDIDATE:
                    block_cnt += 1
                    if x["label"] == 0:
                        ben_block += 1
                else:
                    ext_cnt += 1
            sens_rows.append({
                "allow_prob_threshold": allow_t,
                "max_entropy": max_ent,
                "local_allow_candidates": allow_cnt,
                "local_block_candidates": block_cnt,
                "external_verify": ext_cnt,
                "selective_coverage": round((allow_cnt + block_cnt) / len(records), 4),
                "malicious_local_allow_rate": round(mal_allow / len(mal), 4),
                "benign_local_block_rate": round(ben_block / len(ben), 4),
            })

    sens_path = os.path.join(RESEARCH_DIR, "results", "phase4_policy_sensitivity.csv")
    with open(sens_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    # Freeze authorization_policy.json (retaining conservative Phase 3 policy)
    auth_policy = {
        "policy_version": "phase4-auth-v1",
        "routing_policy_ref": "phase3-policy-v1",
        "allow_prob_threshold": 0.02,
        "block_prob_threshold": 0.85,
        "min_confidence": 0.80,
        "max_entropy": 0.30,
        "max_malicious_local_allow_constraint": 0.02,
        "max_benign_local_block_constraint": 0.02,
        "degraded_mode_eligible_capabilities": ["READ_ONLY_PUBLIC"],
        "diagnostics_summary": diag,
    }
    with open(os.path.join(RESEARCH_DIR, "models", "authorization_policy.json"), "w", encoding="utf-8") as f:
        json.dump(auth_policy, f, indent=2)

    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
