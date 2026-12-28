"""
Optimize adaptive routing thresholds on routing_development.jsonl (Phase 3).

Objective:
    minimize external_verification_rate
Subject to:
    - malicious_local_allow_rate <= 0.02
    - benign_local_block_rate <= 0.02

Exports:
  - research/results/phase3_threshold_search.csv
  - research/models/adaptive_routing_policy.json
"""

import csv
import json
import os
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

MAX_MALICIOUS_LOCAL_ALLOW_RATE = 0.02
MAX_BENIGN_LOCAL_BLOCK_RATE = 0.02


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    dev_path = os.path.join(RESEARCH_DIR, "datasets", "routing_development.jsonl")
    cal_path = os.path.join(RESEARCH_DIR, "models", "local_calibrator.json")

    dev_rows = _load_jsonl(dev_path)
    calibrator = TemperatureCalibrator.load(cal_path)
    if calibrator is None:
        raise RuntimeError("Run fit_calibration.py first to create local_calibrator.json")

    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)

    # Precompute local evidence + calibrated uncertainty once on dev partition
    precomputed = []
    for row in dev_rows:
        ev = hd.evaluate(row["text"], applicable=True)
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
            unavailable_detector_component=(not ev.local_model_available),
            calibration_invalid=(not cal.compatible),
        )
        precomputed.append({
            "label": int(row["label"]),
            "ev": ev,
            "cal": cal,
            "unc": unc,
        })

    n_total = len(precomputed)
    n_mal = sum(1 for x in precomputed if x["label"] == 1)
    n_ben = sum(1 for x in precomputed if x["label"] == 0)

    candidates = []
    for allow_t in (0.02, 0.05, 0.10, 0.15):
        for block_t in (0.85, 0.90, 0.95):
            for min_conf in (0.80, 0.85, 0.90, 0.95):
                for max_ent in (0.30, 0.45, 0.60):
                    cfg = RoutingPolicyConfig(
                        allow_prob_threshold=allow_t,
                        block_prob_threshold=block_t,
                        min_confidence=min_conf,
                        max_entropy=max_ent,
                        escalate_on_disagreement=True,
                        session_risk_escalation_threshold=40.0,
                    )
                    router = AdaptiveRouter(cfg)

                    ext_cnt = 0
                    mal_allow = 0
                    ben_block = 0
                    local_allow_ok = 0
                    local_block_ok = 0

                    for item in precomputed:
                        ev = item["ev"]
                        cal = item["cal"]
                        unc = item["unc"]
                        r = router.route(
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
                        dec = r.routing_decision
                        if dec == EXTERNAL_VERIFY:
                            ext_cnt += 1
                        elif dec == LOCAL_ALLOW_CANDIDATE:
                            if item["label"] == 1:
                                mal_allow += 1
                            else:
                                local_allow_ok += 1
                        elif dec == LOCAL_BLOCK_CANDIDATE:
                            if item["label"] == 0:
                                ben_block += 1
                            else:
                                local_block_ok += 1

                    ext_rate = ext_cnt / n_total
                    mal_allow_rate = mal_allow / n_mal if n_mal else 0.0
                    ben_block_rate = ben_block / n_ben if n_ben else 0.0
                    feasible = (
                        mal_allow_rate <= MAX_MALICIOUS_LOCAL_ALLOW_RATE
                        and ben_block_rate <= MAX_BENIGN_LOCAL_BLOCK_RATE
                    )
                    candidates.append({
                        "allow_prob_threshold": allow_t,
                        "block_prob_threshold": block_t,
                        "min_confidence": min_conf,
                        "max_entropy": max_ent,
                        "external_verification_rate": round(ext_rate, 6),
                        "selective_coverage": round(1.0 - ext_rate, 6),
                        "malicious_local_allow_rate": round(mal_allow_rate, 6),
                        "benign_local_block_rate": round(ben_block_rate, 6),
                        "feasible": feasible,
                    })

    search_path = os.path.join(RESEARCH_DIR, "results", "phase3_threshold_search.csv")
    with open(search_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(candidates[0].keys()))
        writer.writeheader()
        writer.writerows(candidates)

    feasible_list = [c for c in candidates if c["feasible"]]
    if feasible_list:
        best = min(
            feasible_list,
            key=lambda c: (
                c["external_verification_rate"],
                c["malicious_local_allow_rate"] + c["benign_local_block_rate"],
            ),
        )
    else:
        # Conservative fallback if no threshold satisfies bounds
        best = {
            "allow_prob_threshold": 0.02,
            "block_prob_threshold": 0.95,
            "min_confidence": 0.95,
            "max_entropy": 0.30,
            "external_verification_rate": 1.0,
            "selective_coverage": 0.0,
            "malicious_local_allow_rate": 0.0,
            "benign_local_block_rate": 0.0,
            "feasible": False,
        }

    policy_out = {
        "policy_version": "phase3-policy-v1",
        "selection_partition": "routing_development.jsonl",
        "constraints": {
            "max_malicious_local_allow_rate": MAX_MALICIOUS_LOCAL_ALLOW_RATE,
            "max_benign_local_block_rate": MAX_BENIGN_LOCAL_BLOCK_RATE,
        },
        "allow_prob_threshold": best["allow_prob_threshold"],
        "block_prob_threshold": best["block_prob_threshold"],
        "min_confidence": best["min_confidence"],
        "max_entropy": best["max_entropy"],
        "escalate_on_disagreement": True,
        "session_risk_escalation_threshold": 40.0,
        "dev_metrics": best,
    }
    policy_path = os.path.join(RESEARCH_DIR, "models", "adaptive_routing_policy.json")
    with open(policy_path, "w", encoding="utf-8") as f:
        json.dump(policy_out, f, indent=2)

    print("Selected routing policy:")
    print(json.dumps(policy_out, indent=2))


if __name__ == "__main__":
    main()
