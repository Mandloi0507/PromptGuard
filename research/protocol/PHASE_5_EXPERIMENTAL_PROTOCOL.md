# Phase 5 Experimental Protocol — PromptGuard 2.0

**Date:** 2026-12-28  
**Branch:** `promptguard-2.0-dev` (preserving `main` @ `59126ba` and nested `django_app` @ `6c4d6d4`)  
**Evaluation Seed:** `42`  

## 1. Frozen System & Baseline Configuration
- **Local ML Classifier:** `protectai/deberta-v3-base-prompt-injection-v2` (pinned revision `90c9989b1a342275dd0d1a95aad283c04e075671`, 184,423,682 params, CPU `torch 2.11.0+cpu`, `transformers 5.8.0`).
- **Windowing:** `max_seq_len=512` (`510` content tokens), `max_windows=8`, `window_overlap=64`, conservative max-window aggregation.
- **Temperature Calibrator (`research/models/local_calibrator.json`):** `T = 5.837437` (fitted on `calibration.jsonl`, N=578, SHA-256 `32ab818c...`).
- **Frozen Adaptive Routing Policy (`research/models/adaptive_routing_policy.json`):** `allow_prob_threshold=0.02`, `block_prob_threshold=0.85`, `min_confidence=0.80`, `max_entropy=0.30`, `escalate_on_disagreement=True`, `session_risk_escalation_threshold=40.0`.
- **Authorization Policy:** `phase4-auth-v1` (`research/models/authorization_policy.json`).
- **Contextual & Session Risk Defaults:** `Delta_context = -5.0` (unviolated educational/security discussion) / `+5.0` (document/incomplete-coverage/unknown-provenance uncertainty), `lambda = 0.6`, `TTL = 3600s`.
- **External Verifier:** Google Gemini `gemini-2.5-flash` (`temperature=0.1`).

## 2. Primary Metrics & Statistical Methods
- **Classification:** Accuracy, Balanced Accuracy, Precision, Recall, F1, FPR, FNR, TNR, AUROC, AUPRC, Confusion Matrix.
- **Uncertainty & Paired Tests:** 95% Wilson CIs for proportions; 1,000-resample percentile bootstrap 95% CIs for F1; exact McNemar's test (`scipy.stats.binomtest`) for paired binary classification comparisons; paired Wilcoxon signed-rank test for latency.
- **Calibration:** NLL, Brier Score, ECE (10 equal-width bins `[0, 1]`).
- **Resilience & Downstream Security:** `benign_availability`, `malicious_forwarding_rate`, `deferral_rate`, and controlled `attack_success_rate` (`observed_security_violations / attempted_attack_cases`) using inert synthetic protected values.

## 3. Research Hypotheses (Pre-Registered)
- **H1:** Contextual evidence reduces unnecessary false positives without unacceptable recall degradation.
- **H2:** Conversation-risk tracking improves sequential security detection.
- **H3:** Calibrated adaptive routing reduces external verification demand while respecting predefined security constraints (`malicious_local_allow_rate <= 0.02`).
- **H4:** Failure-resilient authorization improves eligible benign service availability while maintaining acceptable security outcomes.
