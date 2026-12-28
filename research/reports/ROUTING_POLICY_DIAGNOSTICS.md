# PromptGuard 2.0 — Routing Policy Diagnostics (`routing_development.jsonl`, N=434)

**Date:** 2026-12-28  
**Local Model:** `protectai/deberta-v3-base-prompt-injection-v2` @ `90c9989b1a342275dd0d1a95aad283c04e075671`  
**Calibrator:** Temperature Scaling (`T = 5.837437`)  

## Why Phase 3 Produced Zero Local Allow Candidates on Holdout
Diagnostic analysis via [diagnose_routing_policy.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/scripts/diagnose_routing_policy.py) on `routing_development.jsonl` (`282` benign, `152` malicious) shows:

1. **Calibrated Probability Floor (`0.0822`)**: Because `T = 5.837437` softened DeBERTa-v3's overconfident logits, the **minimum** calibrated malicious probability across all `282` benign dev samples is `0.0822` (`median = 0.0844`, `count <= 0.02 = 0`, `count <= 0.05 = 0`, `count <= 0.10 = 246`).
2. **Benign vs. Malicious False-Negative Overlap**: Across the `57` malicious false negatives (`cal_p < 0.50`), the minimum calibrated malicious probability is **`0.0831`** (`median = 0.1333`). Thus, benign minimum (`0.0822`) and malicious false-negative minimum (`0.0831`) overlap directly.
3. **Predictive Entropy**: Median benign entropy after temperature scaling is `0.4176` (`> max_entropy = 0.30`).
4. **Detector Disagreement**: `87 / 434` (`20.05%`) samples exhibit disagreement between DeBERTa-v3 and deterministic rules.

## Sensitivity & Decision
See [phase4_policy_sensitivity.csv](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase4_policy_sensitivity.csv). Relaxing `allow_prob_threshold` to `>= 0.10` and `max_entropy >= 0.45` increases selective coverage on dev, but pushes `malicious_local_allow_rate` above the `0.02` security constraint. Therefore, the conservative policy ([authorization_policy.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/models/authorization_policy.json)) is retained unchanged.
