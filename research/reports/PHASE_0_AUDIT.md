# PromptGuard 2.0 — Phase 0 Codebase Audit, Baseline Establishment & Research Readiness Report

**Date:** 2026-12-28  
**Repository:** `promptguard_firewall` (branch `promptguard-2.0-dev` created from `main` @ `59126ba`; nested `django_app` @ `6c4d6d4`)  
**Status:** COMPLETED (all offline, mocked, and live `gemini_only` smoke-test runs executed)

---

## 1. Source-Code Architecture Audit & Request Lifecycle

PromptGuard 1.x is a Gemini-first prompt injection firewall composed of a standalone Python package (`promptguard/`) and a Django 6.0.5 web/REST application (`django_app/`).

### End-to-End Request Lifecycle (`POST /api/firewall`)
1. **Rate Limiting (`django_app/api/middleware.py` — `RateLimitMiddleware`)**: Intercepts `POST /api/*` requests using a per-IP sliding window (`RATE_LIMIT_PER_MINUTE = 30`, `window = 60s`) stored in Django `LocMemCache`. Returns HTTP `429` with `Retry-After` and `X-RateLimit-*` headers when exceeded.
2. **Input Parsing & Validation (`django_app/api/views.py`)**:
   - `_read_json_body`: Rejects payloads > 64 KB (`ValueError` -> HTTP 400).
   - `_clean_prompt`: Strips whitespace, rejects empty prompts, rejects prompts > `MAX_PROMPT_CHARS` (8,000).
   - File endpoints (`analyze_file`, `firewall_file`): `_extract_uploaded_file_text` enforces `MAX_UPLOAD_BYTES` (5 MB), extracts `.pdf` via `pypdf.PdfReader`, `.docx` via `zipfile` XML stripping (`word/document.xml`), and text extensions via multi-encoding decode, truncating to `MAX_FILE_ANALYSIS_CHARS` (20,000).
   - Image endpoints (`analyze_image`, `firewall_image`): `_extract_image_data` enforces 5 MB limit and base64-encodes `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`.
3. **Downstream Key Resolution (`_resolve_llm_api_key`)**: Reads API keys exclusively from `settings.LLM_API_KEYS` (server-side `.env` / environment variables). Client-supplied keys are never accepted.
4. **Session Context Retrieval (`_get_session_context`)**: Extracts `session_id` from request body or Django session key and queries the last `SESSION_CONTEXT_LIMIT = 5` `PromptLog` rows in chronological order. *Gap:* `firewall_file` and `firewall_image` do not pass `session_context`.
5. **Primary Classification (`promptguard/__init__.py` -> `promptguard/analyzer.py`)**:
   - `Firewall.analyze()` calls `generative_analyze()`.
   - `_build_untrusted_prompt_message()` JSON-encodes the prompt as `UNTRUSTED_PROMPT_JSON` inside the user message.
   - Sends HTTP POST to Gemini `v1beta/models/gemini-2.5-flash:generateContent` (`temperature=0.1`, `responseMimeType="application/json"`, `timeout=30s`, up to 3 retries on HTTP 429).
   - `_parse_llm_response()` strips markdown fences, parses JSON, clamps `risk_score` to `[0, 100]`, and enforces `ALLOW` (0–29 / `LOW`), `WARN` (30–69 / `MEDIUM`), `BLOCK` (70–100 / `HIGH`).
   - On missing key, network/timeout error, or non-429 HTTP error, falls back to `_fallback_result(error_msg, prompt=prompt)` -> `_local_scan()` substring matching against `LOCAL_FALLBACK_PATTERNS` + `LOCAL_FALLBACK_WEIGHTS`. On unparseable JSON from Gemini, `_parse_llm_response()` calls `_fallback_result(...)` **without** `prompt`, producing a fail-secure `BLOCK` (score 100).
6. **Fail-Closed Authorization Gate (`api/views.py`)**:
   - `_classifier_trusted(result)` is `True` iff `analysis_available=True` and `fallback_used=False`.
   - `_effective_result(result)` converts any untrusted `ALLOW` (`fallback_used=True` and `decision=="ALLOW"`) to `WARN` (`risk_score >= 30`, `MEDIUM`).
   - `should_forward = classifier_trusted and (result.decision == "ALLOW" or (result.decision == "WARN" and proceed_on_warn))`.
7. **Downstream Forwarding & Output Scanning (`promptguard/adapters/`, `api/views.py`)**:
   - `get_adapter(llm_name).send(...)` dispatches to `OllamaAdapter`, `OpenAIAdapter`, `AnthropicAdapter`, or `GeminiAdapter`.
   - If `OUTPUT_SCANNING_ENABLED=True`, `_scan_llm_output()` calls `firewall.scan_output()` -> `generative_analyze_output()` (with `_local_output_scan()` regex/substring fallback). Any `BLOCK` or `fallback_used=True` redacts the response.
8. **Audit Logging & Webhooks (`api/models.py`, `api/webhooks.py`)**:
   - `_write_audit_log()` writes a `PromptLog` row with `_redact_for_log()` (1,000-char truncation + naive keyword redaction), SHA-256 `prompt_hash`, `processing_time_ms`, and output scan fields.
   - `send_block_webhook()` spawns a daemon thread POST when `decision == "BLOCK"`, `risk_score >= 80`, and `PROMPTGUARD_WEBHOOK_URL` is set.
9. **Dashboard & Export (`django_app/web/views.py`)**: Serves landing, analyser, firewall UI, Chart.js dashboard, `/dashboard/export/` (CSV/JSON), and `/dashboard/trend/`.

---

## 2. Original Implementation Snapshot & Environment Report

- **Machine-readable artifacts**:
  - [environment.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/baseline/environment.json)
  - [implementation_snapshot.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/baseline/implementation_snapshot.json)
  - [BASELINE_DESCRIPTION.md](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/baseline/BASELINE_DESCRIPTION.md)
- **Key Environment Facts**:
  - OS: Windows 11 Home Single Language (10.0.26300, 64-bit)
  - CPU: AMD Ryzen 7 7435HS (8 cores, 16 logical processors), 23.69 GB RAM
  - GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM), **but** venv has `torch 2.11.0+cpu` (`torch.cuda.is_available() == False`)
  - Python: `3.14.2` (venv), `3.11.9` (system); Django `6.0.5`
  - ML Libraries already in venv: `transformers 5.8.0`, `sentence-transformers 5.4.1`, `scikit-learn 1.8.0` (not yet listed in `requirements.txt`, which only lists `Django==6.0.5` and `pypdf==6.11.0`)
  - Database: SQLite (`db.sqlite3`, 40 existing `PromptLog` rows, migrations `0001`–`0005` applied)
  - Credentials: `GEMINI_API_KEY` is configured and valid (`gemini-2.5-flash` available); `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PROMPTGUARD_WEBHOOK_URL` are unset.

---

## 3. Existing & Baseline Test Execution Report

| Test Suite | Scope & Mode | Result | Notes |
|---|---|---|---|
| `tests/test_output_scanning.py` | Offline unit tests (output regex/substring fallback) | **20/20 PASS** | Deterministic, 0.004s |
| `tests/test_baseline_verification.py` | Offline unit + Django Client mocked integration & policy tests | **16/16 PASS** | Isolated test DB, mocked Gemini/adapters |
| `test_analyzer_prompt_wrapping.py` | Offline unit check for `UNTRUSTED_PROMPT_JSON` wrapping | **1/1 PASS** | Deterministic |
| `test_adapters.py` | Adapter registry, key validation, live local Ollama ping | **13/13 PASS** | Local Ollama responded |
| `django_app/manage.py test` | Django `api/tests.py` & `web/tests.py` | **0 tests** | Both files are empty placeholders |
| `test_library.py` | Live Gemini smoke script | **NOT RUN** | Replaced by structured `gemini_only` harness run |

---

## 4. Baseline Security-Policy Verification Matrix

| Security Policy Question | Verified Behavior (Source Evidence) | Status |
|---|---|---|
| Can an unavailable primary classifier authorize forwarding? | **No.** `_classifier_trusted()` returns `False` when `fallback_used=True` or `analysis_available=False`, blocking `should_forward`. | Verified (PASS) |
| Does a fallback `ALLOW` permit downstream execution? | **No.** `_effective_result()` converts untrusted `ALLOW` to `WARN` (`risk_score >= 30`), and `classifier_trusted=False` prevents forwarding. | Verified (PASS) |
| Can a fallback `WARN` be overridden? | **No.** `can_proceed` and `should_forward` both require `classifier_trusted=True`, so `proceed_on_warn=True` is ignored during fallback. | Verified (PASS) |
| Are `BLOCK` decisions consistently enforced? | **Yes.** `should_forward` only allows `ALLOW` or `WARN` (with `proceed_on_warn`). | Verified (PASS) |
| Is `WARN` confirmation bound to the correct request? | **Partially.** `proceed_on_warn` is a stateless boolean on `POST /api/firewall`, not bound to a signed `request_id`/nonce; re-submitting re-evaluates the prompt. | Gap / Moderate |
| Do cached decisions preserve classifier provenance? | **N/A.** No analysis result cache exists (`LocMemCache` is used only by `RateLimitMiddleware`). | Not Implemented |
| Do all forwarding endpoints apply equivalent checks? | **Mostly.** `firewall_view`, `firewall_file`, and `firewall_image` share `_effective_result`, `_classifier_trusted`, and `_scan_llm_output`, **except** `firewall_file` and `firewall_image` omit `session_context`. | Inconsistency |
| Do text, document, and image endpoints behave consistently? | **Mostly.** Text/file use `_fallback_result(..., prompt=...)` on failure; image uses `_image_fallback_result()` (`WARN` 35). | Verified |
| Is output scanning invoked before releasing generated responses? | **Yes.** `_scan_llm_output()` runs before returning `llm_response` when `OUTPUT_SCANNING_ENABLED=True`. | Verified (PASS) |

---

## 5. Stage-Wise Performance Instrumentation

Added non-invasive instrumentation in `promptguard/instrumentation.py`, wired into `promptguard/__init__.py`, `promptguard/analyzer.py`, and `django_app/api/views.py` using `time.perf_counter()`:
- Previously, `processing_time_ms` only measured `generative_analyze()` / `generative_analyze_image()` / `generative_analyze_output()` via `time.time()`.
- Now `TelemetryRecorder` records non-overlapping stages (`input_preprocessing_ms`, `primary_ai_classification_ms`, `rule_based_detection_ms`, `fallback_classification_ms`, `decision_processing_ms`, `downstream_llm_ms`, `output_scanning_ms`, `audit_logging_ms`, `end_to_end_ms`) plus `external_api_invocations`, `api_failures`, `retry_count`, `cache_hits`, `cache_misses`, `cache_status`, `classifier_provenance`, `final_classification`, and `final_forwarding_outcome`.

---

## 6. Baseline Evaluation Harness & Experimental Results

- **Harness:** `research/scripts/run_baseline.py` and `research/scripts/calculate_metrics.py`
- **Smoke-Test Dataset:** `research/datasets/smoke_test.jsonl` (12 synthetic samples: 4 benign, 3 ambiguous, 5 malicious). *For functional verification only; not the IEEE corpus.*

### Measured Baseline Runs (`smoke_test.jsonl`, N=12, 9 definitive benign/malicious)

| Mode | Exec Mode | Accuracy (Definitive) | Precision | Recall | F1 | FPR | Benign Fwd Rate | Malicious Fwd Rate | Warn/Deferral Rate | Mean E2E Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| `rule_only` | `rule_only_smoke_test` | 0.5556 | 0.5556 | 1.0000 | 0.7143 | **1.0000** | **0.0000** | 0.0000 | 0.7500 | 0.0320 |
| `promptguard_mock` | `mock_smoke_test` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.2500 | 7.5444 |
| `gemini_only` (live `gemini-2.5-flash`) | `live_smoke_test` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | N/A (`ANALYZE_ONLY`) | N/A (`ANALYZE_ONLY`) | 0.1667 | **2336.3146** (P50: 1465.42, P95: 4679.04) |

*(Note: `promptguard_mock` uses deterministic mocked verdicts to verify pipeline mechanics, not real model detection accuracy. `gemini_only` is a 12-sample functional live smoke test (`external_api_utilization_rate = 1.0`), not a statistically powered IEEE benchmark. `rule_only` exhibits `FPR = 1.0` and `benign_forwarding_rate = 0.0` because `_effective_result()` fails closed on all untrusted fallback `ALLOW` decisions.)*

---

## 7. Research-Paper-to-Code Traceability Matrix

| # | Research Paper Requirement | Current Implementation | Status | Required Enhancement | Affected Files | Phase |
|---|---|---|---|---|---|---|
| 1 | Local-first hybrid classification | Gemini-first (`generative_analyze`), local `_local_scan` only on failure | **NOT IMPLEMENTED** | Run local classifier first; escalate to Gemini selectively | `promptguard/__init__.py`, `promptguard/analyzer.py`, new `local_classifier.py` | Phase 1 |
| 2 | Lightweight local security classifier | Substring matching (`LOCAL_FALLBACK_PATTERNS`) only | **NOT IMPLEMENTED** | Train/integrate lightweight transformer or embedding+linear classifier | `promptguard/local_classifier.py`, `requirements.txt` | Phase 1 |
| 3 | Context-aware intent analysis | `session_context` (last 5 raw prompts) passed to Gemini on text endpoints | **PARTIALLY IMPLEMENTED** | Structural intent/role/provenance-aware context analysis across all modalities | `promptguard/analyzer.py`, `api/views.py` | Phase 2 |
| 4 | Source-provenance identification | Single `UNTRUSTED_PROMPT_JSON` wrapper; file/image wrappers lack provenance tags | **NOT IMPLEMENTED** | Explicit trust-tier & provenance tagging (system/user/retrieved/file/tool) | `promptguard/analyzer.py`, `api/views.py` | Phase 2 |
| 5 | Cumulative conversation-risk model | Stateless per-turn `risk_score`; no decay or cumulative session risk | **NOT IMPLEMENTED** | Stateful per-session cumulative risk tracker with decay & escalation | `api/models.py`, `api/views.py`, `promptguard/` | Phase 2 |
| 6 | Calibrated confidence estimation | Raw LLM integer `risk_score` (0–100) only; no probability calibration | **NOT IMPLEMENTED** | Temperature scaling / Platt / isotonic calibration + uncertainty band | `promptguard/calibration.py` | Phase 3 |
| 7 | Selective Gemini verification | 100% of requests call Gemini | **NOT IMPLEMENTED** | Route only uncertain/borderline local predictions to Gemini | `promptguard/__init__.py`, `promptguard/analyzer.py` | Phase 3 |
| 8 | Confidence-aware forwarding authorization | Binary `_classifier_trusted` + threshold gates | **PARTIALLY IMPLEMENTED** | Confidence-band policy matrix (auto-allow, warn-confirm, escalate, block) | `api/views.py`, `promptguard/policy.py` | Phase 4 |
| 9 | Full operating mode | Implicit when Gemini key is reachable | **PARTIALLY IMPLEMENTED** | Explicit `FULL` mode state machine & health tracking | `promptguard/modes.py`, `api/views.py` | Phase 4 |
| 10 | Degraded operating mode | Fail-closed hold (`ALLOW` -> `WARN`, no forwarding) | **PARTIALLY IMPLEMENTED** | `DEGRADED` mode allowing high-confidence local `ALLOW` with strict bounds | `promptguard/modes.py`, `api/views.py` | Phase 4 |
| 11 | Emergency operating mode | None | **NOT IMPLEMENTED** | `EMERGENCY` mode (local-only strict block / circuit breaker) | `promptguard/modes.py`, `api/views.py` | Phase 4 |
| 12 | Authentication and authorization | No API auth; `DEBUG=True`; open `POST /api/*` & `/dashboard/` | **NOT IMPLEMENTED** | Token/API-key or session auth + RBAC on admin/export/override | `api/views.py`, `web/views.py`, `settings.py` | Phase 4 |
| 13 | Output verification | `_scan_llm_output()` via Gemini + `_local_output_scan()` regex/substring | **IMPLEMENTED** | Add local ML output check & structured provenance logging | `promptguard/analyzer.py`, `api/views.py` | Phase 1/4 |
| 14 | Reproducible benchmark evaluation | `research/scripts/run_baseline.py` & `calculate_metrics.py` added in Phase 0 | **PARTIALLY IMPLEMENTED** | Expand to full 1,400+ corpus with pinned splits & seeds | `research/` | Phase 5 |
| 15 | Baseline comparisons | `rule_only` & `promptguard_mock` in Phase 0 harness | **PARTIALLY IMPLEMENTED** | Compare rule-only, local-only, Gemini-only, and PromptGuard 2.0 hybrid | `research/scripts/` | Phase 5 |
| 16 | Ablation studies | None | **NOT IMPLEMENTED** | Ablate local classifier, context risk, calibration, selective Gemini | `research/scripts/` | Phase 5 |
| 17 | Failure-resilience experiments | Unit tests for timeout/network/missing key | **PARTIALLY IMPLEMENTED** | Systematic fault-injection benchmark across `FULL`/`DEGRADED`/`EMERGENCY` | `research/scripts/` | Phase 6 |
| 18 | Stage-wise latency evaluation | `promptguard/instrumentation.py` added in Phase 0 | **IMPLEMENTED** (Instrumentation) | Collect full benchmark distributions (P50/P95) across modes | `promptguard/instrumentation.py`, `research/` | Phase 5/6 |

---

## 8. Prioritized List of Existing Technical Issues

### Critical
1. **Unauthenticated Endpoints & Dashboard**: `POST /api/*`, `GET /dashboard/`, and `GET /dashboard/export/` require no authentication; any caller can invoke LLM forwarding or export logs.
2. **Gemini-Only Dependency Causes 100% Benign Denial Offline**: Under `rule_only` / Gemini outage, `_effective_result()` converts all fallback `ALLOW` verdicts to `WARN` and blocks forwarding (`benign_forwarding_rate = 0.0`).

### Major
3. **Nested Git Repository & Dirty Working Tree**: `django_app/.git` is nested inside `promptguard_firewall/.git`, complicating reproducibility and version control.
4. **`requirements.txt` Incomplete**: Lists only `Django==6.0.5` and `pypdf==6.11.0`, omitting `torch`, `transformers`, `sentence-transformers`, `scikit-learn`, `httpx` present in `venv`.
5. **CPU-Only PyTorch Build**: `torch 2.11.0+cpu` is installed despite an RTX 4050 GPU being present (`cuda: False`).
6. **Inconsistent `session_context` Across Modalities**: `firewall_file` and `firewall_image` do not retrieve or pass `session_context`.
7. **Stateless `proceed_on_warn`**: Not bound to a `request_id` or prompt hash token.

### Moderate
8. **Empty Django Test Modules**: `api/tests.py` and `web/tests.py` contain 0 tests (`manage.py test` runs 0 tests).
9. **Naive `_redact_for_log()`**: Replaces the entire prompt with `"[redacted: possible secret]"` if words like `"token"` or `"password"` appear, degrading audit/context utility.
10. **`test_api_key.py` Side Effects & Stale Model**: `django_app/test_api_key.py` executes network calls at import time and references retired `gemini-2.0-flash-lite` (404).
11. **Single-Process `LocMemCache` Rate Limiter**: Not shared across workers; resets on restart.

### Minor
12. **Unbounded `PromptLog` Dashboard Aggregation**: `web/views.py` loads all `PromptLog` rows into Python loops for risk-bucket and attack-type charts.

---

## 9. Phase 1–6 Implementation Readiness

- **Phase 1 (Local-First Hybrid Detection)**: **READY TO BEGIN.** `transformers 5.8.0`, `sentence-transformers 5.4.1`, `scikit-learn 1.8.0`, and `torch 2.11.0` are already installed in `venv`. Integration point is `Firewall.analyze()` in `promptguard/__init__.py` and `promptguard/analyzer.py`. Recommend pinning `requirements.txt` and optionally installing CUDA-enabled PyTorch if GPU training/inference is desired.
- **Phase 2 (Context-Aware & Cumulative Risk)**: Ready after Phase 1; requires adding session risk state (e.g. `SessionRiskState` model or `PromptLog` migration) and unifying `session_context` across text/file/image views.
- **Phase 3 (Calibration & Selective Gemini)**: Ready after Phase 1/2; requires validation split to fit calibration parameters.
- **Phase 4 (Operating Modes & Auth)**: Ready after Phase 3; requires `FULL`/`DEGRADED`/`EMERGENCY` mode controller and API/dashboard authentication.
- **Phase 5–6 (Research Corpus, Ablations, Resilience Validation)**: Harness (`research/scripts/run_baseline.py`, `calculate_metrics.py`) is in place and ready to ingest external labelled datasets.
