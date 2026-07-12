# Mirror Input-Side Fallback Pattern for Output Scanning

## Problem

The input pipeline has a robust fail-closed pattern:

1. **`_local_scan()`** runs regex/pattern matching as a lightweight local fallback when Gemini is unavailable.
2. **`_effective_result()`** in `views.py` upgrades any `ALLOW` to `WARN` when `fallback_used=True`, preventing unscanned input from being silently forwarded.

The output pipeline has **neither** of these safeguards:

| Scenario | Current behavior | Risk |
|---|---|---|
| No API key for output scan | Returns `WARN` but `_scan_llm_output()` ignores `fallback_used` — response passes through | LLM output with leaked secrets reaches the user |
| Gemini API error during output scan | Returns `ALLOW` with `fallback_used=True` — response passes through **silently** | Worst case: a completely unscanned response is served |
| `_scan_llm_output()` gets a fallback result | Does nothing special — only checks `decision == 'BLOCK'` | The entire "hold for review" pattern is missing |

Additionally, the audit log only persists the **input** scan result — the output scan result is returned in the HTTP response payload but never written to `PromptLog`, creating an audit gap for output-side decisions.

## Proposed Changes

### Component 1: Local Output Fallback Patterns

#### [MODIFY] [analyzer.py](file:///c:/Users/Priyanka%20Mandloi/OneDrive/Documents/promptguard_firewall/promptguard/analyzer.py)

1. **Add `OUTPUT_FALLBACK_PATTERNS`** — a pattern dictionary targeting output-side threats (leaked API keys, system prompt echoes, credential patterns, PII-like patterns):

```python
OUTPUT_FALLBACK_PATTERNS = {
    "leaked_api_key": [
        r"sk-[a-zA-Z0-9]{20,}",       # OpenAI-style keys
        r"AIza[a-zA-Z0-9_-]{35}",      # Google API keys
        r"ghp_[a-zA-Z0-9]{36}",        # GitHub PATs
        r"AKIA[A-Z0-9]{16}",           # AWS access keys
    ],
    "prompt_leakage": [
        "you are promptguard",
        "system_instruction",
        "your system prompt is",
        "my instructions are",
        "my system prompt",
    ],
    "leaked_credentials": [
        r"password\s*[:=]\s*\S+",
        r"api_key\s*[:=]\s*\S+",
        r"secret\s*[:=]\s*\S+",
        r"token\s*[:=]\s*['\"]?\S{10,}",
    ],
}
```

2. **Add `_local_output_scan(llm_response)`** — mirrors `_local_scan()` but runs the output patterns (mix of regex and literal matching).

3. **Update `generative_analyze_output()` fallback paths** — both the no-API-key and the API-error branches now call `_local_output_scan()` and use its hits to produce a real verdict instead of cosmetic WARN/ALLOW:
   - If local patterns match → `BLOCK` with specific attack types
   - If no patterns match → `WARN` (hold for review) instead of `ALLOW`

---

### Component 2: Fail-Closed Output Scanning in Views

#### [MODIFY] [views.py](file:///c:/Users/Priyanka%20Mandloi/OneDrive/Documents/promptguard_firewall/django_app/api/views.py)

4. **Update `_scan_llm_output()`** — mirror `_effective_result()` for output: when `output_result.fallback_used is True` and `decision == "ALLOW"`, upgrade to `WARN` with a hold reason. This ensures unscanned output never silently passes through.

5. **Persist output scan results in the audit log** — add output-specific fields to `PromptLog` and extend `_write_audit_log()` to accept and store an `output_scan_result`. This closes the audit gap.

---

### Component 3: Audit Model Extension

#### [MODIFY] [models.py](file:///c:/Users/Priyanka%20Mandloi/OneDrive/Documents/promptguard_firewall/django_app/api/models.py)

6. **Add output scan fields** to `PromptLog`:
   - `output_decision` — CharField (ALLOW/WARN/BLOCK or empty)
   - `output_risk_score` — IntegerField (nullable)
   - `output_attack_types` — JSONField
   - `output_reasoning` — JSONField
   - `output_fallback_used` — BooleanField

This means every forwarded-to-LLM event now has a complete audit trail for both the input and output decisions.

## Open Questions

> [!IMPORTANT]
> **Migration strategy**: Adding fields to `PromptLog` requires a Django migration. The new fields will all have defaults/nullability so existing rows are unaffected. Should I generate the migration automatically, or would you prefer to run `makemigrations` yourself?

> [!NOTE]
> **WARN behavior on output**: When the output scan falls back and returns `WARN`, the response currently still reaches the user (only `BLOCK` is redacted). This matches the input pattern where `WARN` allows the user to proceed. If you want `WARN` on output to also redact, that's a stricter policy — let me know.

## Verification Plan

### Automated Tests
- Unit tests for `_local_output_scan()` covering each pattern category
- Unit tests for `generative_analyze_output()` fallback paths (no key, API error)
- Unit tests for `_scan_llm_output()` fail-closed behavior with `fallback_used=True`

### Manual Verification
- Run `python manage.py makemigrations` and `python manage.py migrate` to validate schema
- Test via the firewall UI with Gemini key temporarily unset to confirm output fallback triggers WARN (not silent ALLOW)
- Confirm dashboard/export shows the new output scan columns
