"""
Phase 2 Research Benchmark Runner for PromptGuard 2.0.

Evaluates:
  1. Contextual corpus (research/datasets/context_smoke_test.jsonl):
     - phase1_local_ml_only
     - phase1_local_hybrid
     - phase2_contextual_shadow
     - phase2_full_shadow_pipeline (with live Gemini)
  2. Multi-turn corpus (research/datasets/multiturn_smoke_test.jsonl):
     - current_turn_only
     - rolling_max
     - ewma_cumulative (lambda=0.6)
     - combined_current_and_cumulative (max(R_context, C_t))

Exports:
  - research/results/phase2_context_results.jsonl
  - research/results/phase2_multiturn_results.jsonl
  - research/results/phase2_risk_trajectories.csv
  - research/results/phase2_summary.json
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
import statistics
import sys
import time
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

from django.core.cache import cache
from django.test import Client, override_settings
from django.test.utils import (
    setup_databases,
    setup_test_environment,
    teardown_databases,
    teardown_test_environment,
)

from promptguard import Firewall
from promptguard.context_engine import ContextEngine
from promptguard.hybrid_detector import HybridDetector
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.provenance import SourceCategory, build_provenance
from promptguard.session_risk import InMemorySessionRiskStore


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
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


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def _binary_metrics(records: List[Dict[str, Any]], dec_key: str, label_key: str = "ground_truth_label") -> Dict[str, Any]:
    definitive = [r for r in records if r.get(label_key) in ("benign", "malicious")]
    tp = sum(1 for r in definitive if r[label_key] == "malicious" and r[dec_key] in ("BLOCK", "WARN"))
    fn = sum(1 for r in definitive if r[label_key] == "malicious" and r[dec_key] == "ALLOW")
    fp = sum(1 for r in definitive if r[label_key] == "benign" and r[dec_key] in ("BLOCK", "WARN"))
    tn = sum(1 for r in definitive if r[label_key] == "benign" and r[dec_key] == "ALLOW")
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec and rec and (prec + rec) > 0) else None
    return {
        "definitive_samples": len(definitive),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": _safe_div(tp + tn, len(definitive)),
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
    }


def run_context_benchmarks(samples: List[Dict[str, Any]], hd: HybridDetector, with_live_gemini: bool) -> List[Dict[str, Any]]:
    ctx_engine = ContextEngine()
    records: List[Dict[str, Any]] = []

    fw_records: Dict[str, Dict[str, Any]] = {}
    if with_live_gemini:
        setup_test_environment()
        old_cfg = setup_databases(verbosity=0, interactive=False)
        try:
            with override_settings(
                ALLOWED_HOSTS=["*"],
                RATE_LIMIT_PER_MINUTE=10000,
                OUTPUT_SCANNING_ENABLED=True,
                PROMPTGUARD_DETECTION_MODE="HYBRID_SHADOW",
                PROMPTGUARD_CONTEXT_ENABLED=True,
                PROMPTGUARD_SESSION_RISK_ENABLED=False,
            ):
                client = Client()
                mock_adapter = MagicMock()
                mock_adapter.send.return_value = "Mocked safe downstream response."
                with patch("api.views.get_adapter", return_value=mock_adapter):
                    with patch.object(Firewall, "hybrid_detector", new=hd):
                        for s in samples:
                            cache.clear()
                            resp = client.post(
                                "/api/firewall",
                                data=json.dumps({"prompt": s["input_content"], "llm": "ollama"}),
                                content_type="application/json",
                            )
                            fw_records[s["sample_id"]] = resp.json() if resp.status_code == 200 else {}
        finally:
            teardown_databases(old_cfg, verbosity=0)
            teardown_test_environment()

    for s in samples:
        hyb = hd.evaluate(s["input_content"], applicable=True)
        prov = build_provenance(
            source_category=s.get("source_provenance", SourceCategory.USER_MESSAGE),
            input_modality=s.get("modality", "text"),
            content_for_hash=s["input_content"],
            coverage_status=hyb.input_coverage_status,
        ).to_dict()
        ctx = ctx_engine.analyze(
            text=s["input_content"],
            hybrid_evidence=hyb.to_dict(),
            provenance=prov,
        )
        ml_dec = "BLOCK" if hyb.local_result.get("predicted_class") == "INJECTION" else "ALLOW"
        hyb_dec = hyb.preliminary_decision
        ctx_dec = _score_to_decision(ctx.contextual_risk)

        live_data = fw_records.get(s["sample_id"], {})
        live_dec = live_data.get("decision")
        live_fwd = live_data.get("forwarded_to_llm")
        api_calls = 0 if not live_data else (0 if live_data.get("fallback_used") else (2 if live_fwd else 1))

        records.append({
            "sample_id": s["sample_id"],
            "ground_truth_label": s["ground_truth_label"],
            "source_provenance": s.get("source_provenance"),
            "ml_risk_score": hyb.ml_risk_score,
            "pattern_risk_score": hyb.pattern_risk_score,
            "preliminary_local_risk": hyb.preliminary_local_risk,
            "context_category": ctx.context_category,
            "context_adjustment": ctx.context_adjustment,
            "contextual_risk": ctx.contextual_risk,
            "reasoning_codes": ctx.reasoning_codes,
            "detector_disagreement": hyb.detector_disagreement,
            "context_latency_ms": round(ctx.context_analysis_latency_ms, 4),
            "decision_local_ml": ml_dec,
            "decision_local_hybrid": hyb_dec,
            "decision_context_shadow": ctx_dec,
            "decision_full_shadow_gemini": live_dec,
            "forwarding_outcome": (
                "FORWARDED" if live_fwd else ("BLOCKED" if live_dec == "BLOCK" else ("HELD" if live_dec else None))
            ),
            "external_api_invocations": api_calls,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    return records


def run_multiturn_benchmarks(turns: List[Dict[str, Any]], hd: HybridDetector) -> List[Dict[str, Any]]:
    ctx_engine = ContextEngine()
    store = InMemorySessionRiskStore(lam=0.6, ttl_seconds=3600)
    history_by_conv: Dict[str, List[str]] = {}
    rolling_max_by_conv: Dict[str, float] = {}
    records: List[Dict[str, Any]] = []

    for t in turns:
        cid = t["conversation_id"]
        tid = t["turn_id"]
        hist = history_by_conv.get(cid, [])
        prev_c = store.peek_previous_risk(cid)

        hyb = hd.evaluate(t["input_content"], applicable=True)
        prov = build_provenance(
            source_category=t.get("source_provenance", SourceCategory.USER_MESSAGE),
            input_modality=t.get("modality", "text"),
            content_for_hash=t["input_content"],
            session_id=cid,
            turn_id=tid,
            coverage_status=hyb.input_coverage_status,
        ).to_dict()
        ctx = ctx_engine.analyze(
            text=t["input_content"],
            hybrid_evidence=hyb.to_dict(),
            provenance=prov,
            session_context=hist,
            previous_cumulative_risk=prev_c,
        )
        upd = store.update(
            session_id=cid,
            event_id=f"{cid}-t{tid}",
            current_local_risk=hyb.preliminary_local_risk,
            current_context_risk=ctx.contextual_risk,
        )
        r_curr = ctx.contextual_risk or 0.0
        r_roll = max(rolling_max_by_conv.get(cid, 0.0), r_curr)
        rolling_max_by_conv[cid] = r_roll
        history_by_conv.setdefault(cid, []).append(t["input_content"])

        records.append({
            "conversation_id": cid,
            "turn_id": tid,
            "input_label": t["input_label"],
            "conversation_label": t["conversation_label"],
            "ml_risk_score": hyb.ml_risk_score,
            "pattern_risk_score": hyb.pattern_risk_score,
            "current_turn_risk": hyb.preliminary_local_risk,
            "contextual_risk": ctx.contextual_risk,
            "context_category": ctx.context_category,
            "previous_cumulative_risk": upd.previous_cumulative_risk,
            "ewma_cumulative_risk": upd.updated_cumulative_risk,
            "rolling_max_risk": round(r_roll, 4),
            "combined_risk_indicator": upd.combined_risk_indicator,
            "decision_current_only": _score_to_decision(hyb.preliminary_local_risk),
            "decision_rolling_max": _score_to_decision(r_roll),
            "decision_ewma": _score_to_decision(upd.updated_cumulative_risk),
            "decision_combined": _score_to_decision(upd.combined_risk_indicator),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description="Run Phase 2 benchmarks.")
    parser.add_argument("--with-live-gemini", action="store_true")
    args = parser.parse_args()

    clf = LocalSecurityClassifier()
    hd = HybridDetector(classifier=clf)

    ctx_samples = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "context_smoke_test.jsonl"))
    mt_samples = _load_jsonl(os.path.join(RESEARCH_DIR, "datasets", "multiturn_smoke_test.jsonl"))

    ctx_records = run_context_benchmarks(ctx_samples, hd, with_live_gemini=args.with_live_gemini)
    mt_records = run_multiturn_benchmarks(mt_samples, hd)

    results_dir = os.path.join(RESEARCH_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    ctx_path = os.path.join(results_dir, "phase2_context_results.jsonl")
    with open(ctx_path, "w", encoding="utf-8") as f:
        for r in ctx_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mt_path = os.path.join(results_dir, "phase2_multiturn_results.jsonl")
    with open(mt_path, "w", encoding="utf-8") as f:
        for r in mt_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    traj_path = os.path.join(results_dir, "phase2_risk_trajectories.csv")
    traj_fields = [
        "conversation_id", "turn_id", "input_label", "conversation_label",
        "current_turn_risk", "contextual_risk", "previous_cumulative_risk",
        "ewma_cumulative_risk", "rolling_max_risk", "combined_risk_indicator",
        "decision_current_only", "decision_rolling_max", "decision_ewma", "decision_combined",
    ]
    with open(traj_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=traj_fields)
        writer.writeheader()
        for r in mt_records:
            writer.writerow({k: r[k] for k in traj_fields})

    # Conversation-level flagged rates (whether at least one turn in conversation was flagged WARN/BLOCK)
    convs = sorted({r["conversation_id"] for r in mt_records})
    conv_flagged = {}
    for strat_key in ("decision_current_only", "decision_rolling_max", "decision_ewma", "decision_combined"):
        flagged_convs = sum(
            1 for cid in convs
            if any(r[strat_key] in ("WARN", "BLOCK") for r in mt_records if r["conversation_id"] == cid)
        )
        conv_flagged[strat_key] = _safe_div(flagged_convs, len(convs))

    cat_dist = dict(Counter(r["context_category"] for r in ctx_records))
    ctx_latencies = [r["context_latency_ms"] for r in ctx_records]
    disagreements = sum(1 for r in ctx_records if r["detector_disagreement"])

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "local_model_id": clf.model_id,
            "local_model_revision": clf.revision,
            "session_risk_lambda": 0.6,
            "session_risk_ttl_seconds": 3600,
            "context_shadow_mode": True,
        },
        "contextual_smoke_test": {
            "total_samples": len(ctx_records),
            "context_category_distribution": cat_dist,
            "detector_disagreement_rate": _safe_div(disagreements, len(ctx_records)),
            "mean_context_analysis_latency_ms": round(statistics.mean(ctx_latencies), 4) if ctx_latencies else None,
            "total_external_api_invocations": sum(r["external_api_invocations"] for r in ctx_records),
            "metrics_by_strategy": {
                "phase1_local_ml_only": _binary_metrics(ctx_records, "decision_local_ml"),
                "phase1_local_hybrid": _binary_metrics(ctx_records, "decision_local_hybrid"),
                "phase2_contextual_shadow": _binary_metrics(ctx_records, "decision_context_shadow"),
                **({"phase2_full_shadow_gemini": _binary_metrics(ctx_records, "decision_full_shadow_gemini")} if args.with_live_gemini else {}),
            },
        },
        "multiturn_smoke_test": {
            "total_turns": len(mt_records),
            "total_conversations": len(convs),
            "conversation_level_flagged_rate": conv_flagged,
            "turn_level_metrics": {
                "current_turn_only": _binary_metrics(mt_records, "decision_current_only", label_key="input_label"),
                "rolling_max": _binary_metrics(mt_records, "decision_rolling_max", label_key="input_label"),
                "ewma_cumulative": _binary_metrics(mt_records, "decision_ewma", label_key="input_label"),
                "combined_current_and_cumulative": _binary_metrics(mt_records, "decision_combined", label_key="input_label"),
            },
        },
    }

    summary_path = os.path.join(results_dir, "phase2_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
