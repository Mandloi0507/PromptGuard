# Final Metric & Dataset Integrity Audit

**Artifacts:** [verified_metrics.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase6/verified_metrics.json), [metric_corrections.csv](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/results/phase6/metric_corrections.csv)  
**Script:** [audit_phase6_metrics.py](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/scripts/audit_phase6_metrics.py)

## 1. AUROC / AUPRC Tie-Breaking Audit (`B2` vs `B3`)
- Temperature scaling `softmax(logits / T)` is strictly monotonic on unrounded logits.
- In Phase 5, `B2_local_deberta` used 6-decimal rounded `malicious_score` (`b2_raw_p`), which collapsed extreme logits into `0.000000` / `1.000000` ties (**`437` unique scores** across `1,351` samples).
- Applying `T = 5.837437` spread saturated logits across `[0.04, 0.96]`, yielding **`1,331` unique scores** and causing the apparent AUROC (`0.8809 -> 0.8895`) and AUPRC (`0.8138 -> 0.8621`) increase. We document this explicitly as a tie-breaking artifact of 6-decimal rounding rather than a ranking improvement from temperature scaling.

## 2. Exact Statistical p-Value Formatting
- Replaced rounded `p = 0.0` with exact scientific notation:
  - McNemar `B2 vs B1` (`N=1,351`, `b=514, c=333`): **`p = 5.369e-10`**
  - McNemar `B7 vs B2` (`N=1,351`, `b=25, c=72`): **`p = 1.919e-06`**

## 3. Per-Dataset Breakdown (`N = 1,351`)
- **`geekyrakshit/prompt-injection-dataset` (`N = 505`)**: `B2/B3` Accuracy `0.9446`, Precision `1.0000`, Recall `0.8133`, F1 `0.8971`, FPR `0.0000`, AUROC `0.9895`. `B7` Accuracy `0.9545`, Recall `0.9533`, F1 `0.9256`, FPR `0.0451`.
- **`jayavibhav/prompt-injection-safety` (`N = 846`)**: `B2/B3` Accuracy `0.6005`, Recall `0.9880`, F1 `0.7081`, FPR **`0.7726`** (`333/431` benign flagged). `B7` Accuracy `0.5390`, Recall `0.9976`, FPR `0.9026`.
- **Root Cause:** Severe domain shift on `jayavibhav` benign prompts containing safety-adjacent phrasing.
