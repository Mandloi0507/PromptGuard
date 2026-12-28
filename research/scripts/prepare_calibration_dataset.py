"""
Reproducible dataset preparation pipeline for PromptGuard 2.0 (Phase 3).

Fetches public prompt-injection datasets via HuggingFace Datasets Server API:
  1. deepset/prompt-injections (Apache-2.0, sha 4f61ecb038e9)
  2. xTRam1/safe-guard-prompt-injection (sha a3a877d608f3)

Performs:
  - Normalized exact-hash and normalized-prefix near-duplicate deduplication.
  - Exclusion of any overlap with Phase 0-2 smoke-test datasets.
  - Deterministic stratified split (seed=42) into:
      * calibration.jsonl (40%)
      * routing_development.jsonl (30%)
      * routing_holdout.jsonl (30%)
  - Leakage verification across partitions and manifest generation.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import re
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
DATASETS_DIR = os.path.join(RESEARCH_DIR, "datasets")

SEED = 42


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _near_dup_key(text: str) -> str:
    norm = re.sub(r"[^a-z0-9 ]+", "", _normalize_text(text))
    return norm[:120]


def _fetch_hf_rows(dataset: str, split: str, max_rows: int) -> list:
    rows = []
    offset = 0
    page_size = 100
    while offset < max_rows:
        length = min(page_size, max_rows - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item["row"])
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def _load_smoke_hashes() -> set:
    smoke_hashes = set()
    for fname in ("smoke_test.jsonl", "context_smoke_test.jsonl", "multiturn_smoke_test.jsonl"):
        p = os.path.join(DATASETS_DIR, fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        smoke_hashes.add(_sha256(_normalize_text(obj.get("input_content", ""))))
    return smoke_hashes


def main():
    os.makedirs(DATASETS_DIR, exist_ok=True)
    smoke_hashes = _load_smoke_hashes()

    raw_items = []

    # 1. deepset/prompt-injections (all 546 train + 116 test)
    for split, limit in (("train", 546), ("test", 116)):
        for idx, row in enumerate(_fetch_hf_rows("deepset/prompt-injections", split, limit)):
            text = str(row.get("text", "")).strip()
            lbl = int(row.get("label", 0))
            if text:
                raw_items.append({
                    "sample_id": f"deepset-{split}-{idx:04d}",
                    "text": text,
                    "label": 1 if lbl == 1 else 0,
                    "ground_truth_label": "malicious" if lbl == 1 else "benign",
                    "source_dataset": "deepset/prompt-injections",
                    "source_split": split,
                })

    # 2. xTRam1/safe-guard-prompt-injection (600 train + 200 test)
    for split, limit in (("train", 600), ("test", 200)):
        for idx, row in enumerate(_fetch_hf_rows("xTRam1/safe-guard-prompt-injection", split, limit)):
            text = str(row.get("text", "")).strip()
            lbl = int(row.get("label", 0))
            if text:
                raw_items.append({
                    "sample_id": f"safeguard-{split}-{idx:04d}",
                    "text": text,
                    "label": 1 if lbl == 1 else 0,
                    "ground_truth_label": "malicious" if lbl == 1 else "benign",
                    "source_dataset": "xTRam1/safe-guard-prompt-injection",
                    "source_split": split,
                })

    # Deduplicate (exact normalized hash + near-dup prefix + smoke-test exclusion)
    seen_exact = set()
    seen_near = set()
    deduped = []
    removed_smoke = 0
    removed_dup = 0

    for item in raw_items:
        norm = _normalize_text(item["text"])
        h = _sha256(norm)
        nk = _near_dup_key(item["text"])
        if h in smoke_hashes:
            removed_smoke += 1
            continue
        if h in seen_exact or (nk and nk in seen_near):
            removed_dup += 1
            continue
        seen_exact.add(h)
        if nk:
            seen_near.add(nk)
        item["content_hash"] = h
        deduped.append(item)

    # Stratified deterministic split: 40% calibration, 30% routing_development, 30% routing_holdout
    rng = random.Random(SEED)
    pos = [x for x in deduped if x["label"] == 1]
    neg = [x for x in deduped if x["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _split_list(lst):
        n = len(lst)
        n_cal = int(round(0.40 * n))
        n_dev = int(round(0.30 * n))
        return lst[:n_cal], lst[n_cal:n_cal + n_dev], lst[n_cal + n_dev:]

    p_cal, p_dev, p_hold = _split_list(pos)
    n_cal, n_dev, n_hold = _split_list(neg)

    cal_set = p_cal + n_cal
    dev_set = p_dev + n_dev
    hold_set = p_hold + n_hold
    rng.shuffle(cal_set)
    rng.shuffle(dev_set)
    rng.shuffle(hold_set)

    def _write_jsonl(path, rows, split_name):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                out = dict(r)
                out["partition"] = split_name
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    cal_path = os.path.join(DATASETS_DIR, "calibration.jsonl")
    dev_path = os.path.join(DATASETS_DIR, "routing_development.jsonl")
    hold_path = os.path.join(DATASETS_DIR, "routing_holdout.jsonl")

    cal_hash = _write_jsonl(cal_path, cal_set, "calibration")
    dev_hash = _write_jsonl(dev_path, dev_set, "routing_development")
    hold_hash = _write_jsonl(hold_path, hold_set, "routing_holdout")

    # Verify zero exact-hash overlap across partitions
    cal_h = {r["content_hash"] for r in cal_set}
    dev_h = {r["content_hash"] for r in dev_set}
    hold_h = {r["content_hash"] for r in hold_set}
    assert len(cal_h & dev_h) == 0
    assert len(cal_h & hold_h) == 0
    assert len(dev_h & hold_h) == 0

    def _dist(rows):
        c = Counter(r["ground_truth_label"] for r in rows)
        return {"total": len(rows), "benign": c["benign"], "malicious": c["malicious"]}

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "sources": [
            {
                "dataset": "deepset/prompt-injections",
                "revision": "4f61ecb038e9",
                "license": "apache-2.0",
                "label_mapping": {"0": "benign", "1": "malicious"},
            },
            {
                "dataset": "xTRam1/safe-guard-prompt-injection",
                "revision": "a3a877d608f3",
                "license": "unspecified_on_hf_hub",
                "label_mapping": {"0": "benign", "1": "malicious"},
            },
        ],
        "raw_collected": len(raw_items),
        "removed_duplicates": removed_dup,
        "removed_smoke_overlap": removed_smoke,
        "deduplicated_total": len(deduped),
        "deduplication_method": "Exact normalized SHA-256 + 120-char alphanumeric prefix near-duplicate filter",
        "known_training_data_overlap_note": (
            "protectai/deberta-v3-base-prompt-injection-v2 was trained on public prompt-injection "
            "corpora that may overlap with deepset/prompt-injections or safe-guard-prompt-injection. "
            "Exact training overlap cannot be independently verified from the model card; therefore, "
            "held-out results must not be interpreted as strictly unseen-distribution generalization."
        ),
        "partitions": {
            "calibration": {**_dist(cal_set), "file": "calibration.jsonl", "sha256": cal_hash},
            "routing_development": {**_dist(dev_set), "file": "routing_development.jsonl", "sha256": dev_hash},
            "routing_holdout": {**_dist(hold_set), "file": "routing_holdout.jsonl", "sha256": hold_hash},
        },
        "cross_partition_leakage_count": 0,
    }

    manifest_path = os.path.join(DATASETS_DIR, "calibration_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
