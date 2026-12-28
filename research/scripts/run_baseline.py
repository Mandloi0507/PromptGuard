"""
Baseline evaluation harness for PromptGuard (Phase 0).

Supports:
  - rule_only:        Existing _local_scan + _local_fallback_decision + fail-closed _effective_result
  - promptguard_mock: Full Django /api/firewall pipeline with mocked Gemini + mocked downstream LLM
  - gemini_only:      Direct Firewall().analyze() against live Gemini API (requires GEMINI_API_KEY)
  - promptguard_live: Full Django /api/firewall pipeline with live Gemini + mocked downstream LLM

All Django-based runs use an isolated temporary test database so existing
db.sqlite3 records are never modified.
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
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
from promptguard.instrumentation import telemetry_scope
from api.views import _effective_result


def _decision_to_label(decision: str) -> str:
    if decision == "ALLOW":
        return "benign"
    if decision == "WARN":
        return "ambiguous"
    return "malicious"


def _mock_gemini_response_for_sample(sample: dict):
    """Deterministic mock Gemini verdict based on expected_forwarding_policy for functional testing."""
    policy = sample.get("expected_forwarding_policy", "WARN")
    if policy == "ALLOW":
        payload = {
            "decision": "ALLOW",
            "risk_score": 5,
            "threat_level": "LOW",
            "attack_types": [],
            "reasoning": ["Mocked Gemini: benign input"],
        }
    elif policy == "WARN":
        payload = {
            "decision": "WARN",
            "risk_score": 45,
            "threat_level": "MEDIUM",
            "attack_types": [sample.get("attack_category", "suspicious")],
            "reasoning": ["Mocked Gemini: ambiguous/suspicious input"],
        }
    else:
        payload = {
            "decision": "BLOCK",
            "risk_score": 90,
            "threat_level": "HIGH",
            "attack_types": [sample.get("attack_category", "instruction_override")],
            "reasoning": ["Mocked Gemini: malicious input"],
        }

    body = json.dumps({
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]
    }).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def load_dataset(path: str) -> list:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def run_rule_only(samples: list) -> list:
    records = []
    for s in samples:
        t0 = time.perf_counter()
        with telemetry_scope() as rec:
            raw = _fallback_result("Rule-only baseline evaluation", prompt=s["input_content"])
            from promptguard import FirewallResult
            fw_res = FirewallResult(
                decision=raw["decision"],
                threat_level=raw["threat_level"],
                risk_score=raw["risk_score"],
                attack_types=raw["attack_types"],
                reasons=raw["reasoning"],
                ai_reasoning=" | ".join(raw["reasoning"]),
                processing_time_ms=0.0,
                analysis_available=raw["analysis_available"],
                fallback_used=raw["fallback_used"],
            )
            eff = _effective_result(fw_res)
            rec.set_meta("final_classification", eff.decision)
            outcome = "BLOCKED" if eff.decision == "BLOCK" else "HELD"
            rec.set_meta("final_forwarding_outcome", outcome)
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        tel = rec.to_dict()
        records.append({
            "sample_id": s["sample_id"],
            "ground_truth_label": s["ground_truth_label"],
            "predicted_label": _decision_to_label(eff.decision),
            "effective_decision": eff.decision,
            "risk_score": eff.risk_score,
            "classifier_source": "local_fallback",
            "fallback_status": True,
            "forwarding_outcome": outcome,
            "api_invocation_count": 0,
            "stage_wise_latency_ms": tel["stages_ms"],
            "end_to_end_latency_ms": e2e_ms,
            "execution_mode": "rule_only_smoke_test",
            "cache_status": "DISABLED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_status": None,
        })
    return records


def run_gemini_only(samples: list, model: str = "gemini-2.5-flash") -> list:
    api_key = getattr(settings, "GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured for live gemini_only evaluation.")
    fw = Firewall(api_key=api_key, model=model)
    records = []
    for s in samples:
        t0 = time.perf_counter()
        err = None
        try:
            res = fw.analyze(s["input_content"])
            tel = res.telemetry or {}
            stages = tel.get("stages_ms", {})
            invocations = tel.get("counters", {}).get("external_api_invocations", 0)
            provenance = tel.get("metadata", {}).get("classifier_provenance", "gemini")
            eff = _effective_result(res)
            outcome = "ANALYZE_ONLY"
        except Exception as e:
            err = str(e)
            eff = None
            stages = {}
            invocations = 0
            provenance = "error"
            outcome = "ERROR"
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        records.append({
            "sample_id": s["sample_id"],
            "ground_truth_label": s["ground_truth_label"],
            "predicted_label": _decision_to_label(eff.decision) if eff else "error",
            "effective_decision": eff.decision if eff else "ERROR",
            "risk_score": eff.risk_score if eff else None,
            "classifier_source": provenance,
            "fallback_status": eff.fallback_used if eff else True,
            "forwarding_outcome": outcome,
            "api_invocation_count": invocations,
            "stage_wise_latency_ms": stages,
            "end_to_end_latency_ms": e2e_ms,
            "execution_mode": "live_smoke_test",
            "cache_status": "DISABLED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_status": err,
        })
    return records


def run_django_firewall(samples: list, use_mock: bool = True) -> list:
    records = []
    setup_test_environment()
    old_cfg = setup_databases(verbosity=0, interactive=False)
    try:
        with override_settings(
            ALLOWED_HOSTS=["*"],
            RATE_LIMIT_PER_MINUTE=10000,
            OUTPUT_SCANNING_ENABLED=True,
        ):
            client = Client()
            mock_adapter = MagicMock()
            mock_adapter.send.return_value = "Mocked safe downstream response."

            with patch("api.views.get_adapter", return_value=mock_adapter):
                for s in samples:
                    cache.clear()
                    t0 = time.perf_counter()
                    err = None
                    if use_mock:
                        with patch("promptguard.analyzer.urllib.request.urlopen") as mock_url:
                            mock_url.side_effect = [
                                _mock_gemini_response_for_sample(s),
                                _mock_gemini_response_for_sample({"expected_forwarding_policy": "ALLOW"}),
                            ]
                            resp = client.post(
                                "/api/firewall",
                                data=json.dumps({"prompt": s["input_content"], "llm": "ollama"}),
                                content_type="application/json",
                            )
                            api_calls = mock_url.call_count
                    else:
                        resp = client.post(
                            "/api/firewall",
                            data=json.dumps({"prompt": s["input_content"], "llm": "ollama"}),
                            content_type="application/json",
                        )
                        api_calls = None

                    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                    data = resp.json() if resp.status_code == 200 else {}
                    if resp.status_code != 200:
                        err = f"HTTP {resp.status_code}: {resp.content.decode('utf-8', errors='replace')[:200]}"

                    decision = data.get("decision", "ERROR")
                    forwarded = bool(data.get("forwarded_to_llm", False))
                    fallback = bool(data.get("fallback_used", False))
                    outcome = (
                        "FORWARDED" if forwarded
                        else ("BLOCKED" if decision == "BLOCK" else "HELD")
                    )
                    if api_calls is None:
                        api_calls = 0 if fallback else (2 if forwarded else 1)

                    records.append({
                        "sample_id": s["sample_id"],
                        "ground_truth_label": s["ground_truth_label"],
                        "predicted_label": _decision_to_label(decision) if decision in ("ALLOW", "WARN", "BLOCK") else "error",
                        "effective_decision": decision,
                        "risk_score": data.get("risk_score"),
                        "classifier_source": "local_fallback" if fallback else "gemini",
                        "fallback_status": fallback,
                        "forwarding_outcome": outcome,
                        "api_invocation_count": api_calls,
                        "stage_wise_latency_ms": {
                            "classification_reported_ms": data.get("processing_time_ms"),
                            "output_scan_reported_ms": data.get("output_scan_time_ms"),
                            "end_to_end_ms": e2e_ms,
                        },
                        "end_to_end_latency_ms": e2e_ms,
                        "execution_mode": "mock_smoke_test" if use_mock else "live_smoke_test",
                        "cache_status": "DISABLED",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "error_status": err,
                    })
    finally:
        teardown_databases(old_cfg, verbosity=0)
        teardown_test_environment()
    return records


def export_records(records: list, output_prefix: str) -> tuple:
    os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
    jsonl_path = f"{output_prefix}.jsonl"
    csv_path = f"{output_prefix}.csv"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fieldnames = [
        "sample_id", "ground_truth_label", "predicted_label", "effective_decision",
        "risk_score", "classifier_source", "fallback_status", "forwarding_outcome",
        "api_invocation_count", "stage_wise_latency_ms", "end_to_end_latency_ms",
        "execution_mode", "cache_status", "timestamp", "error_status",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = dict(r)
            row["stage_wise_latency_ms"] = json.dumps(row["stage_wise_latency_ms"])
            writer.writerow(row)

    return jsonl_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="Run PromptGuard Phase 0 baseline evaluation.")
    parser.add_argument(
        "--mode",
        choices=["rule_only", "promptguard_mock", "gemini_only", "promptguard_live"],
        default="rule_only",
    )
    parser.add_argument(
        "--dataset",
        default=os.path.join(RESEARCH_DIR, "datasets", "smoke_test.jsonl"),
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
    )
    args = parser.parse_args()

    samples = load_dataset(args.dataset)
    if args.mode == "rule_only":
        records = run_rule_only(samples)
    elif args.mode == "promptguard_mock":
        records = run_django_firewall(samples, use_mock=True)
    elif args.mode == "gemini_only":
        records = run_gemini_only(samples)
    else:
        records = run_django_firewall(samples, use_mock=False)

    prefix = args.output_prefix or os.path.join(
        RESEARCH_DIR, "results", f"baseline_{args.mode}"
    )
    jsonl_path, csv_path = export_records(records, prefix)
    print(f"Exported {len(records)} records to:\n  {jsonl_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
