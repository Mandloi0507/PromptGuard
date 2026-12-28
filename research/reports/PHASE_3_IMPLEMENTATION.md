# PromptGuard 2.0 — Phase 3 Implementation Report: Confidence Calibration, Uncertainty Estimation & Adaptive External Verification

**Date:** 2026-12-28  
**Branch:** `promptguard-2.0-dev` (preserving `main` @ `59126ba` and nested `django_app` @ `6c4d6d4`)  
**Local Model:** `protectai/deberta-v3-base-prompt-injection-v2` @ `90c9989b1a342275dd0d1a95aad283c04e075671` (184.4M params, substituted for gated `meta-llama/Llama-Prompt-Guard-2-86M`)  
**Status:** COMPLETED

---

## 1. Phase 2 API-Count Investigation
In Phase 2 (`context_smoke_test.jsonl`, 10 samples), `total_external_api_invocations = 15` consisted of:
- `10` input-classification Gemini calls (`generative_analyze`), plus
- `5` output-scanning Gemini calls (`generative_analyze_output`) triggered when the 5 benign inputs were forwarded to the mocked downstream adapter with `OUTPUT_SCANNING_ENABLED=True` (`0` retries).
Phase 3 instrumentation ([instrumentation.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/instrumentation.py)) now tracks `input_classifier_api_attempts`, `output_scanner_api_attempts`, and `retry_count` separately.

---

## 2. Reproducible Calibration Dataset ([calibration_manifest.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/datasets/calibration_manifest.json))
Prepared via [prepare_calibration_dataset.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/scripts/prepare_calibration_dataset.py) (seed `42`):
- **Sources:** `deepset/prompt-injections` (`4f61ecb038e9`, Apache-2.0, 662 raw) + `xTRam1/safe-guard-prompt-injection` (`a3a877d608f3`, 800 raw).
- **Deduplication:** `16` duplicates removed via normalized SHA-256 + 120-char prefix check; `0` overlap with Phase 0–2 smoke tests; `1,446` total.
- **Partitions (0 cross-partition leakage):**
  - `calibration.jsonl`: `578` (`376` benign, `202` malicious)
  - `routing_development.jsonl`: `434` (`282` benign, `152` malicious)
  - `routing_holdout.jsonl`: `434` (`283` benign, `151` malicious)
- **Limitation:** Exact training-set overlap between `protectai/deberta-v3-base-prompt-injection-v2` and these public datasets cannot be independently verified from its model card.

---

## 3. Probability Calibration & Uncertainty Estimation
- **Method:** Request-level temperature scaling (`p_calibrated = softmax(logits / T)`) in [calibration.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/calibration.py) fitted on `calibration.jsonl` (`N=578`), yielding **`T = 5.837437`** ([local_calibrator.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/models/local_calibrator.json)).
- **Evaluation on Unseen `routing_development.jsonl` (`N=434`):**
  - NLL: `1.295767` -> **`0.360040`**
  - Brier: `0.131080` -> **`0.107602`**
  - ECE (10 equal-width bins): `0.133414` -> **`0.099210`**
  - Accuracy unchanged (`0.866359`).
- **Evaluation on `routing_holdout.jsonl` (`N=434`):**
  - NLL: `1.162459` -> **`0.335455`**
  - Brier: `0.130308` -> **`0.100560`**
  - ECE (10 bins): `0.133824` -> **`0.113536`**
- **Uncertainty ([uncertainty.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/uncertainty.py)):** Computes `max_probability`, `prediction_margin`, normalized `predictive_entropy`, and structured `UNC_*` flags.

---

## 4. Adaptive Routing & Threshold Optimization
- **Policy ([adaptive_router.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/adaptive_router.py), [adaptive_routing_policy.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/models/adaptive_routing_policy.json)):**
  - Optimized on `routing_development.jsonl` minimizing `external_verification_rate` subject to `malicious_local_allow_rate <= 0.02` and `benign_local_block_rate <= 0.02`.
  - Selected thresholds: `allow_prob_threshold = 0.02`, `block_prob_threshold = 0.85`, `min_confidence = 0.80`, `max_entropy = 0.30`, `escalate_on_disagreement = True`, `session_risk_escalation_threshold = 40.0`.
  - **Key Scientific Finding:** Because `T = 5.837` corrected DeBERTa-v3's overconfidence on a dataset where raw recall was `0.625`, the security-constrained optimizer selected conservative thresholds (`selective_coverage = 0.0207` on dev, `0.0161` on holdout) rather than risking malicious local-allow leakage (`0.0` on both dev and holdout).
- **Safe Integration (`ADAPTIVE_EVALUATION`):** Research-only mode in [__init__.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/promptguard/__init__.py); sets `analysis_available=False, fallback_used=True` so `_classifier_trusted()` never authorizes production forwarding.

---

## 5. Held-Out Experimental Results (`routing_holdout.jsonl`, N=434)

| Strategy | N | Accuracy (95% CI) | Precision | Recall (95% CI) | F1 | FPR | Mean Latency (ms) |
|---|---|---|---|---|---|---|---|
| `rule_only` | 434 | 0.6705 [0.6250, 0.7131] | 1.0000 | 0.0530 [0.0271, 0.1011] | 0.1007 | 0.0000 | 0.0423 |
| `local_ml_uncalibrated` | 434 | 0.8641 [0.8286, 0.8931] | 0.9792 | 0.6225 [0.5431, 0.6959] | 0.7611 | 0.0071 | 126.9822 |
| `local_ml_calibrated` | 434 | 0.8641 [0.8286, 0.8931] | 0.9792 | 0.6225 [0.5431, 0.6959] | 0.7611 | 0.0071 | 127.0053 |
| `local_hybrid` | 434 | 0.8687 [0.8336, 0.8972] | 0.9796 | 0.6358 [0.5565, 0.7083] | 0.7711 | 0.0071 | 143.4404 |

### Stratified Live Subset Comparison (`N = 20`: 10 malicious, 10 benign)
- `gemini_only`: Accuracy `0.80` (`[0.5840, 0.9193]`), Recall `0.60`, F1 `0.75`, Mean latency `4,697.61 ms`, `21` input API attempts (`1` retry).
- `adaptive_verification`: Accuracy `0.90` (`[0.6990, 0.9721]`), Recall `0.80`, F1 `0.8889`, Mean latency `2,822.49 ms`, `21` input API attempts (`1` retry), `api_invocation_reduction = 0.0`.

---

## 6. Generated Figures & Data
- [calibration_reliability_diagram.svg](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/figures/calibration_reliability_diagram.svg) ([phase3_reliability_data.csv](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase3_reliability_data.csv))
- [threshold_tradeoff_ext_vs_mal_allow.svg](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/figures/threshold_tradeoff_ext_vs_mal_allow.svg) & [threshold_tradeoff_ext_vs_fpr.svg](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/figures/threshold_tradeoff_ext_vs_fpr.svg) ([phase3_threshold_search.csv](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase3_threshold_search.csv))
- [latency_comparison.svg](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/figures/latency_comparison.svg) ([phase3_latency_summary.csv](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/figures/phase3_latency_summary.csv))
