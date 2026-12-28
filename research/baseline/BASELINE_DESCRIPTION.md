# PromptGuard 1.x Baseline Description

## Overview
PromptGuard is currently a Gemini-first prompt injection firewall consisting of:
1. A Python detection library (`promptguard/`) exposing `Firewall` and `FirewallResult`, backed by `promptguard/analyzer.py` and downstream adapters in `promptguard/adapters/`.
2. A Django 6.0.5 web & REST backend (`django_app/`) with `api` (6 POST endpoints, `PromptLog` SQLite model, `RateLimitMiddleware`, `webhooks.py`) and `web` (landing, analyser, firewall UI, Chart.js dashboard, CSV/JSON export, trend API).

## Request Lifecycle (Text Firewall: `POST /api/firewall`)
1. **Rate Limiting (`api/middleware.py`)**: `RateLimitMiddleware` checks per-IP sliding window (`RATE_LIMIT_PER_MINUTE = 30`, `LocMemCache`) for all `POST /api/*` requests.
2. **Input Parsing & Validation (`api/views.py`)**: `_read_json_body` enforces 64 KB max body; `_clean_prompt` strips whitespace, rejects empty prompts, and rejects prompts > 8,000 chars (`ValueError` -> HTTP 400).
3. **Downstream Key Resolution (`_resolve_llm_api_key`)**: Resolves server-side API keys from `settings.LLM_API_KEYS`; client-supplied keys are never accepted.
4. **Session Context Retrieval (`_get_session_context`)**: Reads `session_id` from request body or Django session key and queries the last `SESSION_CONTEXT_LIMIT = 5` `PromptLog` rows (chronological order) for that `session_id`. Note: `firewall_file` and `firewall_image` do not pass `session_context`.
5. **Primary Classification (`Firewall.analyze` -> `generative_analyze`)**:
   - Wraps user prompt as `UNTRUSTED_PROMPT_JSON` via `_build_untrusted_prompt_message`.
   - If `GEMINI_API_KEY` / `GOOGLE_API_KEY` is present, sends HTTP POST to Gemini `gemini-2.5-flash:generateContent` (`temperature=0.1`, `timeout=30s`, up to 3 retries on HTTP 429).
   - Parses JSON verdict (`_parse_llm_response`), clamping `risk_score` to `[0, 100]` and enforcing threshold consistency (`ALLOW` 0-29, `WARN` 30-69, `BLOCK` 70-100).
   - On missing key, network error, non-429 HTTP error, or unparseable JSON, falls back to `_fallback_result` (`_local_scan` substring matching against `LOCAL_FALLBACK_PATTERNS` + `LOCAL_FALLBACK_WEIGHTS`).
6. **Fail-Closed Gate (`_effective_result` & `_classifier_trusted`)**:
   - `_classifier_trusted(result)` is `True` only if `analysis_available` is `True` and `fallback_used` is `False`.
   - `_effective_result(result)` converts any untrusted `ALLOW` (`fallback_used=True` and `decision == "ALLOW"`) into `WARN` (risk >= 30).
   - `should_forward` requires `classifier_trusted and (decision == "ALLOW" or (decision == "WARN" and proceed_on_warn))`.
7. **Downstream Forwarding & Output Scanning**:
   - Calls `get_adapter(llm_name).send(prompt, api_key=api_key)`.
   - If `OUTPUT_SCANNING_ENABLED` is `True`, calls `_scan_llm_output(raw_response)` -> `firewall.scan_output()` -> `generative_analyze_output()` (with `_local_output_scan` regex/substring fallback).
   - Redacts response if `output_result.decision == "BLOCK"` or `output_result.fallback_used` is `True`.
8. **Audit Logging & Webhooks**:
   - `_write_audit_log` persists a `PromptLog` row with redacted prompt/response, SHA-256 `prompt_hash`, `processing_time_ms` (measured inside `Firewall.analyze` via `time.time()`), and output scan fields.
   - `_maybe_send_webhook` dispatches async daemon thread POST if `decision == "BLOCK"` and `risk_score >= 80` and `PROMPTGUARD_WEBHOOK_URL` is set.
