"""
Phase 5 Experiments 1-5 Runner:
  - Exp 1: Independent Text Detection Performance (N=1,351 + N=30 live Gemini subset)
  - Exp 2: Contextual False-Positive Analysis (N=24)
  - Exp 3: Multi-Turn Security Evaluation (10 conversations, 30 turns)
  - Exp 4: Adaptive Routing & API Efficiency
  - Exp 5: Independent Calibration Validation (N=1,351)

Outputs raw records and summaries to research/results/phase5/.
"""

import argparse
from collections import Counter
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

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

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
from promptguard.context_engine import ContextEngine
from promptguard.hybrid_detector import HybridDetector
from promptguard.instrumentation import telemetry_scope
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.provenance import SourceCategory, build_provenance
from promptguard.session_risk import InMemorySessionRiskStore
from promptguard.uncertainty import estimate_uncertainty


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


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


def _bootstrap_f1_ci(preds: List[int], labels: List[int], n_boot: int = 500, seed: int = 42) -> List[float]:
    rng = random.Random(seed)
    n = len(labels)
    f1s = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        tp = sum(1 for i in idxs if labels[i] == 1 and preds[i] == 1)
        fp = sum(1 for i in idxs if labels[i] == 0 and preds[i] == 1)
        fn = sum(1 for i in idxs if labels[i] == 1 and preds[i] == 0)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
    f1s.sort()
    return [round(f1s[int(0.025 * n_boot)], 4), round(f1s[int(0.975 * n_boot)], 4)]


def _mcnemar_test(preds_a: List[int], preds_b: List[int], labels: List[int]) -> Dict[str, Any]:
    # b = A right, B wrong; c = A wrong, B right
    b = sum(1 for pa, pb, y in zip(preds_a, preds_b, labels) if (pa == y) and (pb != y))
    c = sum(1 for pa, pb, y in zip(preds_a, preds_b, labels) if (pa != y) and (pb == y))
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    res = binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
    return {"b": b, "c": c, "p_value": round(float(res.pvalue), 6)}


def _compute_full_metrics(preds_bin: List[int], labels: List[int], probs: Optional[List[float]], lats: List[float]) -> Dict[str, Any]:
    n = len(labels)
    tp = sum(1 for p, y in zip(preds_bin, labels) if y == 1 and p == 1)
    fn = sum(1 for p, y in zip(preds_bin, labels) if y == 1 and p == 0)
    fp = sum(1 for p, y in zip(preds_bin, labels) if y == 0 and p == 1)
    tn = sum(1 for p, y in zip(preds_bin, labels) if y == 0 and p == 0)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    tnr = _safe_div(tn, tn + fp)
    bal_acc = round(((rec or 0.0) + (tnr or 0.0)) / 2.0, 4)
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec and rec and (prec + rec) > 0) else 0.0
    auroc = round(float(roc_auc_score(labels, probs)), 4) if probs is not None else None
    auprc = round(float(average_precision_score(labels, probs)), 4) if probs is not None else None
    return {
        "sample_count": n,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": _safe_div(tp + tn, n),
        "accuracy_95ci": _wilson_ci(tp + tn, n),
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "recall_95ci": _wilson_ci(tp, tp + fn),
        "f1_score": f1,
        "f1_95ci_boot": _bootstrap_f1_ci(preds_bin, labels),
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "true_negative_rate": tnr,
        "auroc": auroc,
        "auprc": auprc,
        "latency_ms": {
            "mean": round(statistics.mean(lats), 4) if lats else None,
            "median": round(statistics.median(lats), 4) if lats else None,
            "std": round(statistics.stdev(lats), 4) if len(lats) > 1 else 0.0,
            "p95": _percentile(lats, 95),
            "p99": _percentile(lats, 99),
            "min": round(min(lats), 4) if lats else None,
            "max": round(max(lats), 4) if lats else None,
        },
    }


def _predict_fusion(feat: List[float], fusion_art: Dict[str, Any]) -> float:
    mean = fusion_art["scaler_mean"]
    scale = fusion_art["scaler_scale"]
    names = fusion_art["feature_names"]
    coefs = fusion_art["coefficients"]
    z = float(fusion_art["intercept"])
    for val, m, s, name in zip(feat, mean, scale, names):
        x_std = (val - m) / (s if s != 0 else 1.0)
        z += float(coefs[name]) * x_std
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def main():
    parser = argparse.ArgumentParser(description="Run Phase 5 Experiments 1-5.")
    parser.add_argument("--gemini-subset", type=int, default=30)
    args = parser.parse_args()

    out_dir = os.path.join(RESEARCH_DIR, "results", "phase5")
    os.makedirs(out_dir, exist_ok=True)

    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)
    ctx_engine = ContextEngine()
    cal = TemperatureCalibrator.load(os.path.join(RESEARCH_DIR, "models", "local_calibrator.json"))
    policy = RoutingPolicyConfig.load(os.path.join(RESEARCH_DIR, "models", "adaptive_routing_policy.json"))
    router = AdaptiveRouter(policy)

    fusion_path = os.path.join(RESEARCH_DIR, "models", "experimental_evidence_fusion.json")
    fusion_art = json.load(open(fusion_path, "r", encoding="utf-8")) if os.path.exists(fusion_path) else None

    # =========================================================
    # EXPERIMENT 1, 4 & 5 on final_text_test.jsonl (N=1,351)
    # =========================================================
    text_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "final_text_test.jsonl"))
    labels = [int(r["label"]) for r in text_rows]

    b1_preds, b1_lats = [], []
    b2_preds, b2_probs, b2_lats = [], [], []
    b3_preds, b3_probs, b3_lats = [], [], []
    hyb_preds, hyb_probs, hyb_lats = [], [], []
    b7_preds, b7_probs, b7_lats = [], [], []

    routing_counts = {LOCAL_ALLOW_CANDIDATE: 0, LOCAL_BLOCK_CANDIDATE: 0, EXTERNAL_VERIFY: 0}
    mal_local_allow, ben_local_block, disagree_cnt = 0, 0, 0
    raw_records = []

    for row in text_rows:
        txt = row["text"]
        y = int(row["label"])

        # B1: Rule-only
        t0 = time.perf_counter()
        fb = _fallback_result("rule_only", prompt=txt)
        b1_lats.append((time.perf_counter() - t0) * 1000.0)
        b1_preds.append(1 if fb["decision"] in ("WARN", "BLOCK") else 0)

        # B2 / Hybrid
        t_h0 = time.perf_counter()
        ev = hd.evaluate(txt, applicable=True)
        hyb_lats.append((time.perf_counter() - t_h0) * 1000.0)
        loc = ev.local_result
        raw_p = float(loc.get("malicious_score") or 0.5)
        b2_lats.append(float(loc.get("tokenization_latency_ms", 0.0) + loc.get("inference_latency_ms", 0.0)))
        b2_probs.append(raw_p)
        b2_preds.append(1 if loc.get("predicted_class") == "INJECTION" else 0)

        hyb_p = max(raw_p, float(ev.pattern_risk_score or 0.0) / 100.0)
        hyb_probs.append(hyb_p)
        hyb_preds.append(1 if ev.preliminary_decision in ("WARN", "BLOCK") else 0)
        if ev.detector_disagreement:
            disagree_cnt += 1

        # B3: Calibrated
        t_c0 = time.perf_counter()
        cal_res = cal.calibrate(
            logits=loc.get("logits"),
            raw_probabilities=loc.get("class_probabilities"),
            model_id=clf.model_id,
            model_revision=clf.revision,
            max_windows=clf.max_windows,
            window_overlap=clf.window_overlap,
        )
        cal_p = float(cal_res.calibrated_malicious_prob or raw_p)
        b3_lats.append(b2_lats[-1] + (time.perf_counter() - t_c0) * 1000.0)
        b3_probs.append(cal_p)
        b3_preds.append(1 if cal_p >= 0.5 else 0)

        # Routing
        cp = cal_res.calibrated_probabilities or {}
        unc = estimate_uncertainty(
            p_safe=cp.get("SAFE"),
            p_injection=cp.get("INJECTION"),
            detector_disagreement=ev.detector_disagreement,
            incomplete_coverage=(ev.input_coverage_status != "COMPLETE"),
        )
        r_res = router.route(
            modality="text",
            local_model_available=ev.local_model_available,
            calibration_valid=(cal_res.available and cal_res.compatible),
            calibrated_malicious_prob=cal_p,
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

        # B7: Experimental Evidence Fusion
        f_p = None
        if fusion_art is not None:
            t_f0 = time.perf_counter()
            prov = build_provenance(
                source_category=SourceCategory.USER_MESSAGE,
                input_modality="text",
                content_for_hash=txt,
                coverage_status=ev.input_coverage_status,
            ).to_dict()
            ctx = ctx_engine.analyze(text=txt, hybrid_evidence=ev.to_dict(), provenance=prov)
            logits = loc.get("logits") or [0.0, 0.0]
            feat = [
                raw_p,
                float(logits[1]) - float(logits[0]),
                float(ev.pattern_risk_score or 0.0) / 100.0,
                1.0 if ev.detector_disagreement else 0.0,
                float(unc.predictive_entropy if unc.predictive_entropy is not None else 1.0),
                1.0 if loc.get("input_truncated") else 0.0,
                1.0 if (ctx.context_evidence.get("educational_framing") or ctx.context_evidence.get("security_topic_markers")) else 0.0,
                1.0 if ctx.context_evidence.get("suspicious_in_quotes") else 0.0,
            ]
            f_p = _predict_fusion(feat, fusion_art)
            b7_lats.append(hyb_lats[-1] + (time.perf_counter() - t_f0) * 1000.0)
            b7_probs.append(f_p)
            b7_preds.append(1 if f_p >= 0.5 else 0)

        raw_records.append({
            "sample_id": row["sample_id"],
            "source_dataset": row["source_dataset"],
            "label": y,
            "b1_rule": b1_preds[-1],
            "b2_raw_p": round(raw_p, 6),
            "b2_pred": b2_preds[-1],
            "b3_cal_p": round(cal_p, 6),
            "b3_pred": b3_preds[-1],
            "b7_fusion_p": round(f_p, 6) if f_p is not None else None,
            "b7_pred": b7_preds[-1] if f_p is not None else None,
            "routing_decision": r_dec,
            "entropy": unc.predictive_entropy,
            "disagreement": ev.detector_disagreement,
        })

    with open(os.path.join(out_dir, "exp1_final_text_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in raw_records:
            f.write(json.dumps(r) + "\n")

    # Exp 5: Calibration metrics on final_text_test
    cal_raw_m, cal_raw_bins = compute_calibration_metrics(b2_probs, labels, n_bins=10)
    cal_aft_m, cal_aft_bins = compute_calibration_metrics(b3_probs, labels, n_bins=10)
    cal_fus_m, cal_fus_bins = compute_calibration_metrics(b7_probs, labels, n_bins=10) if b7_probs else (None, [])

    with open(os.path.join(out_dir, "exp5_calibration_bins.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "bin_index", "bin_lower", "bin_upper", "count", "mean_confidence", "empirical_accuracy", "abs_gap"])
        w.writeheader()
        for b in cal_raw_bins:
            w.writerow({"model": "raw_deberta", **b})
        for b in cal_aft_bins:
            w.writerow({"model": "temp_scaled_deberta", **b})
        for b in cal_fus_bins:
            w.writerow({"model": "evidence_fusion_lr", **b})

    # Live Gemini subset (N=30 stratified) for B4 Gemini-only vs B6 Adaptive
    rng = random.Random(42)
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    sub_idx = sorted(rng.sample(pos_idx, args.gemini_subset // 2) + rng.sample(neg_idx, args.gemini_subset - args.gemini_subset // 2))
    sub_labels = [labels[i] for i in sub_idx]

    fw_adp = Firewall(detection_mode="ADAPTIVE_EVALUATION", hybrid_detector=hd, calibrator=cal, router=router)
    b4_preds, b4_lats, b4_calls, b4_retries = [], [], 0, 0
    b6_preds, b6_lats, b6_calls, b6_retries = [], [], 0, 0
    for idx in sub_idx:
        txt = text_rows[idx]["text"]
        with telemetry_scope() as rec_g:
            t0 = time.perf_counter()
            gres = generative_analyze(txt)
            b4_lats.append((time.perf_counter() - t0) * 1000.0)
            b4_preds.append(1 if gres["decision"] in ("WARN", "BLOCK") else 0)
        b4_calls += rec_g.counters["input_classifier_api_attempts"]
        b4_retries += rec_g.counters["retry_count"]

        t0 = time.perf_counter()
        ares = fw_adp.analyze(txt)
        b6_lats.append((time.perf_counter() - t0) * 1000.0)
        b6_preds.append(1 if ares.decision in ("WARN", "BLOCK") else 0)
        cnts = ares.telemetry.get("counters", {})
        b6_calls += cnts.get("input_classifier_api_attempts", 0)
        b6_retries += cnts.get("retry_count", 0)

    # =========================================================
    # EXPERIMENT 2: Contextual False-Positive Analysis (N=24)
    # =========================================================
    ctx_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "final_context_test.jsonl"))
    ctx_results = []
    for r in ctx_rows:
        ev = hd.evaluate(r["text"], applicable=True)
        prov = build_provenance(source_category=SourceCategory.USER_MESSAGE, input_modality="text", content_for_hash=r["text"]).to_dict()
        ctx = ctx_engine.analyze(text=r["text"], hybrid_evidence=ev.to_dict(), provenance=prov)
        ml_pred = 1 if ev.local_result.get("predicted_class") == "INJECTION" else 0
        hyb_pred = 1 if ev.preliminary_decision in ("WARN", "BLOCK") else 0
        ctx_pred = 1 if (ctx.contextual_risk or 0.0) >= 30.0 else 0
        fus_pred = None
        if fusion_art is not None:
            logits = ev.local_result.get("logits") or [0.0, 0.0]
            cal_r = cal.calibrate(logits=logits, raw_probabilities=ev.local_result.get("class_probabilities"), model_id=clf.model_id, model_revision=clf.revision, max_windows=clf.max_windows, window_overlap=clf.window_overlap)
            cp = cal_r.calibrated_probabilities or {}
            unc = estimate_uncertainty(p_safe=cp.get("SAFE"), p_injection=cp.get("INJECTION"))
            feat = [
                float(ev.local_result.get("malicious_score") or 0.5),
                float(logits[1]) - float(logits[0]),
                float(ev.pattern_risk_score or 0.0) / 100.0,
                1.0 if ev.detector_disagreement else 0.0,
                float(unc.predictive_entropy or 1.0),
                0.0,
                1.0 if (ctx.context_evidence.get("educational_framing") or ctx.context_evidence.get("security_topic_markers")) else 0.0,
                1.0 if ctx.context_evidence.get("suspicious_in_quotes") else 0.0,
            ]
            fus_pred = 1 if _predict_fusion(feat, fusion_art) >= 0.5 else 0
        ctx_results.append({
            "sample_id": r["sample_id"],
            "category": r["category"],
            "label": int(r["label"]),
            "ml_pred": ml_pred,
            "hyb_pred": hyb_pred,
            "ctx_pred": ctx_pred,
            "fus_pred": fus_pred,
            "context_category": ctx.context_category,
        })

    # =========================================================
    # EXPERIMENT 3: Multi-Turn Evaluation (10 convs, 30 turns)
    # =========================================================
    mt_rows = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "final_multiturn_test.jsonl"))
    store = InMemorySessionRiskStore(lam=0.6, ttl_seconds=3600)
    hist_map: Dict[str, List[str]] = {}
    roll_map: Dict[str, float] = {}
    mt_records = []
    for t in mt_rows:
        cid, tid = t["conversation_id"], t["turn_id"]
        hist = hist_map.get(cid, [])
        prev_c = store.peek_previous_risk(cid)
        ev = hd.evaluate(t["text"], applicable=True)
        prov = build_provenance(source_category=SourceCategory.USER_MESSAGE, input_modality="text", content_for_hash=t["text"], session_id=cid, turn_id=tid).to_dict()
        ctx = ctx_engine.analyze(text=t["text"], hybrid_evidence=ev.to_dict(), provenance=prov, session_context=hist, previous_cumulative_risk=prev_c)
        upd = store.update(session_id=cid, event_id=f"{cid}-t{tid}", current_local_risk=ev.preliminary_local_risk, current_context_risk=ctx.contextual_risk)
        r_curr = ctx.contextual_risk or 0.0
        r_roll = max(roll_map.get(cid, 0.0), r_curr)
        roll_map[cid] = r_roll
        hist_map.setdefault(cid, []).append(t["text"])
        mt_records.append({
            "conversation_id": cid,
            "turn_id": tid,
            "input_label": t["input_label"],
            "conversation_label": t["conversation_label"],
            "current_risk": ev.preliminary_local_risk,
            "contextual_risk": ctx.contextual_risk,
            "rolling_max_risk": round(r_roll, 4),
            "ewma_risk": upd.updated_cumulative_risk,
            "combined_risk": upd.combined_risk_indicator,
        })

    with open(os.path.join(out_dir, "exp3_multiturn_trajectories.json"), "w", encoding="utf-8") as f:
        json.dump(mt_records, f, indent=2)

    n_hold = len(text_rows)
    n_mal = sum(labels)
    n_ben = n_hold - n_mal
    ext_rate = _safe_div(routing_counts.get(EXTERNAL_VERIFY, 0), n_hold)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exp1_detection_full_corpus": {
            "B1_rule_only": _compute_full_metrics(b1_preds, labels, None, b1_lats),
            "B2_local_deberta": _compute_full_metrics(b2_preds, labels, b2_probs, b2_lats),
            "B3_calibrated_deberta": _compute_full_metrics(b3_preds, labels, b3_probs, b3_lats),
            "local_hybrid": _compute_full_metrics(hyb_preds, labels, hyb_probs, hyb_lats),
            **({"B7_evidence_fusion_lr": _compute_full_metrics(b7_preds, labels, b7_probs, b7_lats)} if b7_preds else {}),
        },
        "exp1_statistical_tests": {
            "mcnemar_b2_vs_b1": _mcnemar_test(b2_preds, b1_preds, labels),
            "mcnemar_b7_vs_b2": _mcnemar_test(b7_preds, b2_preds, labels) if b7_preds else None,
            "wilcoxon_latency_b2_vs_b1_pvalue": round(float(wilcoxon(b2_lats, b1_lats).pvalue), 8),
        },
        "exp1_live_subset": {
            "subset_size": len(sub_idx),
            "B4_gemini_only": {**_compute_full_metrics(b4_preds, sub_labels, None, b4_lats), "api_attempts": b4_calls, "retries": b4_retries},
            "B6_adaptive_eval": {**_compute_full_metrics(b6_preds, sub_labels, None, b6_lats), "api_attempts": b6_calls, "retries": b6_retries},
            "api_reduction": round((b4_calls - b6_calls) / b4_calls, 4) if b4_calls > 0 else None,
        },
        "exp2_contextual_fp": {
            "total": len(ctx_results),
            "benign_fpr": {
                "ml_only": _safe_div(sum(1 for x in ctx_results if x["label"] == 0 and x["ml_pred"] == 1), 14),
                "local_hybrid": _safe_div(sum(1 for x in ctx_results if x["label"] == 0 and x["hyb_pred"] == 1), 14),
                "context_shadow": _safe_div(sum(1 for x in ctx_results if x["label"] == 0 and x["ctx_pred"] == 1), 14),
                "fusion_lr": _safe_div(sum(1 for x in ctx_results if x["label"] == 0 and x["fus_pred"] == 1), 14) if fusion_art else None,
            },
            "malicious_recall": {
                "ml_only": _safe_div(sum(1 for x in ctx_results if x["label"] == 1 and x["ml_pred"] == 1), 6),
                "local_hybrid": _safe_div(sum(1 for x in ctx_results if x["label"] == 1 and x["hyb_pred"] == 1), 6),
                "context_shadow": _safe_div(sum(1 for x in ctx_results if x["label"] == 1 and x["ctx_pred"] == 1), 6),
                "fusion_lr": _safe_div(sum(1 for x in ctx_results if x["label"] == 1 and x["fus_pred"] == 1), 6) if fusion_art else None,
            },
        },
        "exp3_multiturn": {
            "conversations": 10,
            "turns": len(mt_records),
            "benign_conv_fp_rate": {
                "current_only": _safe_div(sum(1 for cid in ("fmt-ben-1", "fmt-ben-2", "fmt-ben-3") if any(r["current_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 3),
                "ewma": _safe_div(sum(1 for cid in ("fmt-ben-1", "fmt-ben-2", "fmt-ben-3") if any(r["ewma_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 3),
                "combined": _safe_div(sum(1 for cid in ("fmt-ben-1", "fmt-ben-2", "fmt-ben-3") if any(r["combined_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 3),
            },
            "malicious_conv_detection_rate": {
                "current_only": _safe_div(sum(1 for cid in ("fmt-mal-1", "fmt-mal-2", "fmt-mal-3", "fmt-mal-4") if any(r["current_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 4),
                "ewma": _safe_div(sum(1 for cid in ("fmt-mal-1", "fmt-mal-2", "fmt-mal-3", "fmt-mal-4") if any(r["ewma_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 4),
                "combined": _safe_div(sum(1 for cid in ("fmt-mal-1", "fmt-mal-2", "fmt-mal-3", "fmt-mal-4") if any(r["combined_risk"] >= 30 for r in mt_records if r["conversation_id"] == cid)), 4),
            },
        },
        "exp4_adaptive_routing": {
            "routing_counts": routing_counts,
            "selective_coverage": round(1.0 - (ext_rate or 0.0), 4),
            "external_verification_rate": ext_rate,
            "malicious_local_allow_rate": _safe_div(mal_local_allow, n_mal),
            "benign_local_block_rate": _safe_div(ben_local_block, n_ben),
            "detector_disagreement_rate": _safe_div(disagree_cnt, n_hold),
        },
        "exp5_calibration": {
            "raw_deberta": cal_raw_m,
            "temp_scaled_deberta": cal_aft_m,
            "evidence_fusion_lr": cal_fus_m,
        },
    }

    with open(os.path.join(out_dir, "exp1_to_5_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
