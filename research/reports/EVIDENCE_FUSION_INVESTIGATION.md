# Evidence Fusion Investigation (`LogisticRegression_L2`)

**Artifact:** [experimental_evidence_fusion.json](file:///C:/Users/Priyanka%20Mandloi/OneDrive/Documents/PromptGuard/promptguard_firewall/research/models/experimental_evidence_fusion.json)  
**Training Set:** `calibration.jsonl` (`N=578`: `376` benign, `202` malicious)  
**Development Set:** `routing_development.jsonl` (`N=434`: `282` benign, `152` malicious)  
**Independent Test Set:** `final_text_test.jsonl` (`N=1,351`: `786` benign, `565` malicious)

## Formulation & Fitted Weights (`C = 1.0`, 5-fold CV AUROC `0.9359`)
`p_fusion = sigmoid(-0.509813 + sum(beta_i * x_i_std))`
- `logit_margin`: `+2.684230`
- `predictive_entropy`: `+0.753638`
- `ctx_edu_or_sec`: `-0.325605`
- `detector_disagreement`: `-0.318679`
- `pattern_risk_norm`: `+0.111557`
- `ml_prob`: `+0.072319`
- `ctx_quoted_suspicious`: `+0.026774`
- `input_truncated`: `0.0`

## Findings (In-Domain vs. Cross-Domain)
- **In-Domain (`routing_development.jsonl`, N=434):** Improved Recall (`0.6250 -> 0.7632`), F1 (`0.7661 -> 0.8375`), AUROC (`0.9296`), and ECE (`0.0992 -> 0.0380`).
- **Cross-Domain (`final_text_test.jsonl`, N=1,351):** Recall increased to `0.9858` (`[0.9723, 0.9928]`), **but** FPR rose from `0.4237` to `0.5153`, lowering F1 (`0.7440 -> 0.7295`, McNemar `p = 2e-6`) and degrading ECE (`0.1854 -> 0.3078`).
- **Conclusion:** Retained strictly as an experimental candidate; not promoted to replace the production policy due to cross-domain calibration/FPR shift.
