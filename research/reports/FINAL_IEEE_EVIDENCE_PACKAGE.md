# Final IEEE Evidence Package & Positioning Guide

## Recommended Paper Title & Positioning
- **Recommended Title:** *"Calibrated Prompt Injection Screening under Distribution Shift: Security, Selective Verification and Availability Trade-offs in LLM Middleware"*
- **Positioning:** Frame the paper as a **systematic empirical investigation of calibration, cross-domain shift, and fail-closed security–availability trade-offs** in hybrid LLM middleware, rather than claiming API-reduction or contextual-FP gains that are not supported under strict `<= 2%` malicious leakage bounds.
- **Distinctive System Contributions:**
  1. End-to-end authenticated, capability-aware, failure-resilient middleware (`FULL` / `DEGRADED` / `EMERGENCY`) with bound one-time confirmations and `0.0000` malicious forwarding across 10 fault scenarios.
  2. Empirical demonstration of temperature scaling (`T = 5.837`) correcting transformer overconfidence (`NLL 2.81 -> 0.58`, `ECE 0.26 -> 0.19` on `N=1,351`) while exposing score overlap (`0.0822` benign vs `0.0831` malicious FN) that prevents safe local-allow abstention.
  3. Per-dataset domain-shift audit (`0.0000` FPR on `geekyrakshit` vs `0.7726` FPR on `jayavibhav`) and cross-domain failure analysis of logistic evidence fusion.
  4. Controlled downstream evaluation on `Ollama llama3` showing `91.67%` (`11/12`) unprotected canary-leakage ASR reduced to `0.00%` (`0/12`) with `100%` (`6/6`) benign task completion.

## Process Memory & Latency Summary
- **Idle Python RSS:** `14.27 MB`
- **DeBERTa-v3 Loaded RSS:** `853.11 MB` (`+838.84 MB` delta; cold load `10,790.5 ms`)
- **Warm Local Hybrid Latency:** `147.73 ms` mean (`146.14 ms` median)
