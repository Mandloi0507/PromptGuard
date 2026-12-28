# PromptGuard 2.0 — Phase 1 Implementation Report: Local-First Hybrid Security Detection

**Date:** 2026-12-28  
**Branch:** `promptguard-2.0-dev` (preserving `main` @ `59126ba` and nested `django_app` @ `6c4d6d4`)  
**Status:** COMPLETED

---

## 1. Local Model Selection & Substitution Rationale

- **Preferred Model:** `meta-llama/Llama-Prompt-Guard-2-86M` (`a8ded8e697ce`)
  - **Status:** Inaccessible — `gated: manual`, `license: other`, raises `GatedRepoError (401 Client Error)` because no `HF_TOKEN` is configured (`HF_TOKEN_PRESENT: False`).
- **Selected Open Alternative:** `protectai/deberta-v3-base-prompt-injection-v2`
  - **Pinned Revision:** `90c9989b1a342275dd0d1a95aad283c04e075671`
  - **License:** `apache-2.0`
  - **Architecture:** `DebertaV2ForSequenceClassification` (`184,423,682` parameters)
  - **Label Mapping:** `id2label = {"0": "SAFE", "1": "INJECTION"}` (`malicious_label = "INJECTION"`)
  - **Input Limit:** `max_position_embeddings = 512` (`510` content tokens per window + `[CLS]`/`[SEP]`)
  - **Manifest:** [local_model_manifest.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/baseline/local_model_manifest.json)
  - **Paper Implications:** `deberta-v3-base-prompt-injection-v2` (184.4M params) is larger than `Llama-Prompt-Guard-2-86M` (86M params), so CPU warm inference (~136–149 ms) is slightly higher than an 86M model, while remaining ~15–17x faster than live Gemini API calls (~2,336 ms mean in Phase 0).

---

## 2. Implemented Architecture & Legacy Compatibility

1. **`promptguard/local_classifier.py`** ([local_classifier.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/local_classifier.py)):
   - `LocalSecurityClassifier`: Lazy, thread-safe (`threading.Lock`) model loading via `huggingface_hub.snapshot_download(..., local_files_only=True)` so production requests never download weights dynamically.
   - Executes in `model.eval()` + `torch.inference_mode()` on CPU by default (`PROMPTGUARD_LOCAL_DEVICE=cpu`).
   - Long-input handling: Tokenizes without truncation, divides into overlapping token windows (`chunk_size = 510`, `window_overlap = 64`, `max_windows = 8`), aggregates conservatively via `max(window_malicious_scores)`, and explicitly marks `coverage_complete = False` / `input_truncated = True` if `max_windows` is exceeded.
   - Returns `LocalClassifierResult` with uncalibrated `malicious_score` / `raw_confidence`.
2. **`promptguard/hybrid_detector.py`** ([hybrid_detector.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/hybrid_detector.py)):
   - `HybridDetector.evaluate()` runs both `_local_scan()` (deterministic pattern detector) and `LocalSecurityClassifier.classify()`, preserving both individual scores (`ml_risk_score`, `pattern_risk_score`), `detector_disagreement`, `input_coverage_status`, and `preliminary_local_risk = max(available scores)` (never replacing `None` with `0`).
3. **Detection Modes in `Firewall` & Django (`promptguard/__init__.py`, `django_app/api/views.py`)**:
   - `LEGACY` (default): Identical to Phase 0 baseline.
   - `HYBRID_SHADOW`: Runs `HybridDetector` before Gemini; attaches `local_evidence` and Phase 1 telemetry while keeping Gemini classification and `_classifier_trusted()` fail-closed authorization authoritative.
   - `LOCAL_EVALUATION`: Runs `HybridDetector` only for research without calling Gemini; sets `analysis_available=False, fallback_used=True` so forwarding is never authorized.
   - Images: `Firewall.analyze_image()` preserves Gemini multimodal analysis and marks `local_evidence.input_coverage_status = "NOT_APPLICABLE"`.

---

## 3. Regression & Unit Test Evidence

| Suite | Scope | Result |
|---|---|---|
| [test_phase1_local_hybrid.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/tests/test_phase1_local_hybrid.py) | Mocked model lifecycle, windowing, truncation, hybrid disagreement, `HYBRID_SHADOW` & `LOCAL_EVALUATION` security regression | **12/12 PASS** |
| [test_baseline_verification.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/tests/test_baseline_verification.py) | Phase 0 input/file/image, failure handling, policy gates, rate limit, webhooks | **16/16 PASS** |
| [test_output_scanning.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/tests/test_output_scanning.py) | Output scanner regex/substring fallback | **20/20 PASS** |
| [test_analyzer_prompt_wrapping.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/test_analyzer_prompt_wrapping.py) | `UNTRUSTED_PROMPT_JSON` wrapping | **1/1 PASS** |

---

## 4. Real-Model Smoke-Test Results (`smoke_test.jsonl`, N=12, 9 definitive)

Executed via [run_phase1_benchmarks.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/scripts/run_phase1_benchmarks.py) on CPU (`AMD Ryzen 7 7435HS`, `torch 2.11.0+cpu`):

| Configuration | Definitive Acc | Precision | Recall | F1 | FPR | Disagreement Rate | Cold Load (ms) | Warm Inference Mean / P50 / P95 (ms) |
|---|---|---|---|---|---|---|---|---|
| `local_ml_only` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | N/A | 14,996.64 | 149.38 / 148.60 / 159.89 |
| `local_hybrid` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1667 | warm | 144.01 / 143.38 / 152.01 |
| `promptguard_hybrid_shadow` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1667 | warm | 135.79 / 136.71 / 177.17 |

*(Disclaimer: `smoke_test.jsonl` has only 12 synthetic samples; these results verify end-to-end feasibility and latency, not statistical superiority. Ambiguous samples (3/12) are excluded from binary precision/recall/F1.)*

---

## 5. Paper-to-Code Traceability Update (Phase 1)

| Requirement | Implementation | Evidence |
|---|---|---|
| Lightweight local security classifier | `LocalSecurityClassifier` (`protectai/deberta-v3-base-prompt-injection-v2`) | [local_classifier.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/local_classifier.py), [test_phase1_local_hybrid.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/tests/test_phase1_local_hybrid.py) |
| Local-first hybrid evidence collection | `HybridDetector.evaluate()` combining DeBERTa-v3 + `_local_scan()` | [hybrid_detector.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/hybrid_detector.py), [phase1_local_hybrid.jsonl](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase1_local_hybrid.jsonl) |
| Safe shadow integration (`HYBRID_SHADOW`) | `Firewall.analyze()` + `api/views.py` keeping Gemini authoritative | [__init__.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/__init__.py), [views.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/django_app/api/views.py) |
| Stage-wise local telemetry | `local_model_load_ms`, `local_tokenization_ms`, `local_inference_ms`, `hybrid_evidence_ms` | [instrumentation.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/instrumentation.py), [phase1_summary.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase1_summary.json) |
