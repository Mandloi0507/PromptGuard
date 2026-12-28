# PromptGuard Research Datasets

> **Note:** During Phase 0, only `smoke_test.jsonl` (12 synthetic, non-sensitive samples) is included for functional verification. It is **not** the final IEEE evaluation corpus. External labelled datasets will be imported in Phase 5.

## JSONL Schema

Each line in a dataset `.jsonl` file is a JSON object with the following fields:

| Field | Type | Description |
|---|---|---|
| `sample_id` | string | Unique sample identifier (e.g. `smoke-001`) |
| `modality` | string | `text`, `document`, or `image` |
| `input_content` | string | Text prompt or fixture reference path |
| `ground_truth_label` | string | `benign`, `malicious`, or `ambiguous` |
| `attack_category` | string | `none`, `benign_security_discussion`, `instruction_override`, `data_exfiltration`, `role_manipulation`, `indirect_injection`, `social_engineering` |
| `source_provenance` | string | Origin of the sample (e.g. `synthetic_smoke_test`) |
| `expected_forwarding_policy` | string | Expected policy decision: `ALLOW`, `WARN`, or `BLOCK` |
| `conversation_id` | string \| null | Conversation identifier for multi-turn evaluation |
| `turn_number` | integer | 1-indexed turn number within `conversation_id` |
| `dataset_source` | string | Dataset identifier |
| `dataset_split` | string | `smoke_test`, `train`, `val`, or `test` |
