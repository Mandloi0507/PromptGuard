| Partition | Source | Total | Benign | Malicious | Usage |
| --- | --- | --- | --- | --- | --- |
| calibration.jsonl | deepset + safe-guard | 578 | 376 | 202 | Temp scaling & Fusion fit |
| routing_development.jsonl | deepset + safe-guard | 434 | 282 | 152 | Threshold selection & Dev eval |
| routing_holdout.jsonl | deepset + safe-guard | 434 | 283 | 151 | Phase 3 holdout (frozen) |
| final_text_test.jsonl | jayavibhav + geekyrakshit | 1351 | 786 | 565 | Phase 5 independent eval |
| final_context_test.jsonl | Controlled synthetic | 24 | 14 | 6 | Exp 2 (+4 ambiguous) |
| final_multiturn_test.jsonl | Controlled synthetic | 30 turns (10 convs) | 9 | 12 | Exp 3 (+9 ambiguous) |
| final_document_test.jsonl | Controlled synthetic | 16 | 8 | 8 | Document extraction |
