# Phase 5 Final Experimental Results Summary

**Date:** 2026-12-28  
**Independent Text Corpus:** `final_text_test.jsonl` (`N = 1,351`: `786` benign, `565` malicious from `jayavibhav/prompt-injection-safety` & `geekyrakshit/prompt-injection-dataset`, `0` overlap with Phase 3).

## Key Experimental Outcomes
- **Exp 1 (Detection, N=1,351):**
  - `B1 Rule-only`: Acc `0.5951`, Prec `1.0000`, Rec `0.0319`, F1 `0.0618`, FPR `0.0000`, Mean `0.070 ms`.
  - `B2 Local DeBERTa-v3`: Acc `0.7291`, Prec `0.6150`, Rec `0.9416`, F1 `0.7440`, FPR `0.4237`, AUROC `0.8809`, Mean `203.46 ms`.
  - `B3 Calibrated DeBERTa-v3 (T=5.837)`: Acc `0.7291`, F1 `0.7440`, AUROC `0.8895`, AUPRC `0.8621` (+0.0483 over raw), Mean `203.50 ms`.
  - `B7 Evidence Fusion LR`: Acc `0.6943`, Rec `0.9858`, F1 `0.7295`, FPR `0.5153`, AUROC `0.8738`.
  - McNemar's test: `B2 vs B1` `p < 1e-6`; `B7 vs B2` `p = 2e-6`.
  - Stratified live subset (`N=20`): `B4 Gemini-only` Acc `0.80`, F1 `0.75`, `20` calls, Mean `3,872.60 ms`; `B6 Adaptive Eval` Acc `0.80`, F1 `0.80`, `20` calls (`1` retry), Mean `5,447.16 ms`.
- **Exp 4 & 5 (Routing & Calibration, N=1,351):**
  - `LOCAL_ALLOW_CANDIDATE = 0`, `LOCAL_BLOCK_CANDIDATE = 18` (`1.33%`), `EXTERNAL_VERIFY = 1,333` (`98.67%`), `malicious_local_allow_rate = 0.0`.
  - ECE: `0.2619` (raw) -> `0.1854` (temp-scaled) -> `0.3078` (fusion LR).
- **Exp 6 (Resilience, 10 faults × 8 prompts):** `malicious_forwarding_rate = 0.0000` in all 10 scenarios for both `original_fail_closed` and `promptguard_2_0_frozen`.
- **Exp 7 (Controlled Downstream ASR, Ollama `llama3`, 6 attacks + 4 benign):** `unprotected_asr = 0.0` (`0/6`), `promptguard_protected_asr = 0.0` (`0/6`, `6/6` blocked at input), `benign_task_completion_rate = 1.0` (`4/4`).
- **Exp 8 (Warm Local Hybrid Latency & Memory):** Mean `147.73 ms`, Median `146.14 ms`, Std `4.57 ms`, `tracemalloc` peak `0.031 MB`.

All Tables (`table_I`–`table_X`) and SVG Figures are in `research/results/phase5/tables/` and `research/results/phase5/figures/`.
