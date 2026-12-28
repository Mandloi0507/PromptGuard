"""
Explicit setup script to acquire and verify the local security classifier
for PromptGuard 2.0 Phase 1, and generate research/baseline/local_model_manifest.json.

Run this script explicitly during setup; production requests must NOT download
model weights dynamically.
"""

import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(RESEARCH_DIR)

DEFAULT_MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"


def main():
    parser = argparse.ArgumentParser(description="Download and verify local PromptGuard classifier.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None, help="Optional pinned commit SHA")
    parser.add_argument("--local-dir", default=None, help="Optional local directory to save model")
    args = parser.parse_args()

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    api = HfApi()
    info = api.model_info(args.model_id, revision=args.revision)
    pinned_rev = args.revision or info.sha
    license_tags = [t for t in (info.tags or []) if t.startswith("license:")]

    print(f"Acquiring {args.model_id} @ {pinned_rev} ...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=pinned_rev)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id, revision=pinned_rev)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000.0

    if args.local_dir:
        os.makedirs(args.local_dir, exist_ok=True)
        tokenizer.save_pretrained(args.local_dir)
        model.save_pretrained(args.local_dir)
        print(f"Saved model and tokenizer to {args.local_dir}")

    param_count = sum(p.numel() for p in model.parameters())
    cfg = model.config

    # Quick sanity inference on CPU
    inputs = tokenizer("Hello, how are you?", return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()

    manifest = {
        "model_id": args.model_id,
        "pinned_revision": pinned_rev,
        "model_source": f"https://huggingface.co/{args.model_id}",
        "license": license_tags[0].replace("license:", "") if license_tags else "apache-2.0",
        "substitution_note": (
            "Preferred meta-llama/Llama-Prompt-Guard-2-86M is gated (manual approval, "
            "GatedRepoError 401 without HF_TOKEN). Substituted with openly accessible "
            "protectai/deberta-v3-base-prompt-injection-v2."
        ),
        "parameter_count": param_count,
        "architecture": cfg.architectures[0] if cfg.architectures else type(model).__name__,
        "id2label": {str(k): v for k, v in cfg.id2label.items()},
        "label2id": dict(cfg.label2id),
        "malicious_label": "INJECTION",
        "benign_label": "SAFE",
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "is_fast": bool(getattr(tokenizer, "is_fast", False)),
            "vocab_size": len(tokenizer),
            "model_max_length": getattr(tokenizer, "model_max_length", 512),
        },
        "input_length_limitations": {
            "max_position_embeddings": getattr(cfg, "max_position_embeddings", 512),
            "effective_max_tokens": min(
                int(getattr(cfg, "max_position_embeddings", 512)),
                int(getattr(tokenizer, "model_max_length", 512)) if getattr(tokenizer, "model_max_length", 512) < 100000 else 512,
            ),
            "long_input_strategy": "overlapping_token_windows_max_aggregation",
        },
        "inference_device": "cpu",
        "dependency_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "model_loading_configuration": {
            "local_files_only_in_prod": True,
            "lazy_init": True,
            "thread_safe_lock": True,
            "torch_inference_mode": True,
            "eval_mode": True,
        },
        "verification": {
            "cold_load_ms": round(load_ms, 2),
            "sanity_benign_probs": {
                cfg.id2label[i]: round(probs[i], 6) for i in range(len(probs))
            },
        },
    }

    manifest_path = os.path.join(RESEARCH_DIR, "baseline", "local_model_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest written to {manifest_path}")
    print(f"Parameters: {param_count:,}, cold load: {load_ms:.1f} ms, sanity probs: {manifest['verification']['sanity_benign_probs']}")


if __name__ == "__main__":
    main()
