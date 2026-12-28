"""
Lightweight local security classifier for PromptGuard 2.0 (Phase 1).

Provides lazy, thread-safe, CPU-compatible inference using a local
HuggingFace sequence-classification model (default:
protectai/deberta-v3-base-prompt-injection-v2), with deterministic
overlapping token-window handling for long inputs.

NOTE: Raw softmax probabilities returned by this module are NOT empirically
calibrated confidence estimates (calibration is scheduled for Phase 3).
"""

from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Dict, List, Optional

from .instrumentation import get_active_recorder

DEFAULT_LOCAL_MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"
DEFAULT_LOCAL_MODEL_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"
DEFAULT_MAX_WINDOWS = 8
DEFAULT_WINDOW_OVERLAP = 64


@dataclass
class LocalClassifierResult:
    """Structured output from LocalSecurityClassifier.classify()."""

    model_id: str
    model_revision: Optional[str]
    predicted_class: Optional[str]
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    logits: Optional[List[float]] = None          # raw [logit_0, logit_1] of winning window
    malicious_score: Optional[float] = None       # 0.0 - 1.0 raw probability
    malicious_score_100: Optional[float] = None   # 0.0 - 100.0 scaled score
    raw_confidence: Optional[float] = None        # max class prob (uncalibrated)
    available: bool = False
    applicable: bool = True
    inference_latency_ms: float = 0.0
    tokenization_latency_ms: float = 0.0
    model_load_latency_ms: float = 0.0
    input_truncated: bool = False
    coverage_complete: bool = True
    window_count: int = 0
    total_tokens: int = 0
    omitted_tokens: int = 0
    winning_window_index: Optional[int] = None
    error_category: Optional[str] = None
    error_message: Optional[str] = None
    device: str = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "predicted_class": self.predicted_class,
            "class_probabilities": dict(self.class_probabilities),
            "logits": list(self.logits) if self.logits is not None else None,
            "malicious_score": self.malicious_score,
            "malicious_score_100": self.malicious_score_100,
            "raw_confidence": self.raw_confidence,
            "available": self.available,
            "applicable": self.applicable,
            "inference_latency_ms": round(self.inference_latency_ms, 4),
            "tokenization_latency_ms": round(self.tokenization_latency_ms, 4),
            "model_load_latency_ms": round(self.model_load_latency_ms, 4),
            "input_truncated": self.input_truncated,
            "coverage_complete": self.coverage_complete,
            "window_count": self.window_count,
            "total_tokens": self.total_tokens,
            "omitted_tokens": self.omitted_tokens,
            "winning_window_index": self.winning_window_index,
            "error_category": self.error_category,
            "error_message": self.error_message,
            "device": self.device,
        }


class LocalSecurityClassifier:
    """Thread-safe, lazy-loaded local transformer prompt-injection classifier."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        revision: Optional[str] = None,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        max_windows: Optional[int] = None,
        window_overlap: Optional[int] = None,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("PROMPTGUARD_LOCAL_MODEL_ID")
            or DEFAULT_LOCAL_MODEL_ID
        )
        env_rev = os.environ.get("PROMPTGUARD_LOCAL_MODEL_REVISION")
        if revision is not None:
            self.revision = revision
        elif env_rev is not None:
            self.revision = env_rev.strip() or None
        elif self.model_id == DEFAULT_LOCAL_MODEL_ID:
            self.revision = DEFAULT_LOCAL_MODEL_REVISION
        else:
            self.revision = None

        self.model_path = (
            model_path
            or os.environ.get("PROMPTGUARD_LOCAL_MODEL_PATH", "").strip()
            or None
        )
        self.requested_device = (
            device
            or os.environ.get("PROMPTGUARD_LOCAL_DEVICE", "cpu").strip().lower()
            or "cpu"
        )
        self.max_windows = int(
            max_windows
            if max_windows is not None
            else os.environ.get("PROMPTGUARD_LOCAL_MAX_WINDOWS", DEFAULT_MAX_WINDOWS)
        )
        self.window_overlap = int(
            window_overlap
            if window_overlap is not None
            else os.environ.get("PROMPTGUARD_LOCAL_WINDOW_OVERLAP", DEFAULT_WINDOW_OVERLAP)
        )
        if self.max_windows < 1:
            raise ValueError("max_windows must be >= 1")
        if self.window_overlap < 0:
            raise ValueError("window_overlap must be >= 0")

        self.local_files_only = local_files_only

        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._resolved_device = "cpu"
        self._load_error: Optional[tuple] = None
        self._cold_load_ms: float = 0.0
        self._max_seq_len: int = 512
        self._malicious_label_idx: int = 1
        self._id2label: Dict[int, str] = {0: "SAFE", 1: "INJECTION"}

    def _resolve_device(self, torch_mod) -> str:
        req = self.requested_device
        if req == "auto":
            return "cuda" if torch_mod.cuda.is_available() else "cpu"
        if req.startswith("cuda") and not torch_mod.cuda.is_available():
            return "cpu"
        if req not in ("cpu", "cuda") and not req.startswith("cuda:"):
            raise ValueError(f"Unsupported device configuration: '{req}'")
        return req

    def _ensure_loaded(self) -> float:
        """Lazy, thread-safe model initialization. Returns cold-load ms (0.0 if warm)."""
        if self._model is not None and self._tokenizer is not None:
            return 0.0
        if self._load_error is not None:
            return 0.0

        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return 0.0
            if self._load_error is not None:
                return 0.0

            t0 = time.perf_counter()
            try:
                import torch
                from huggingface_hub import snapshot_download
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._torch = torch
                self._resolved_device = self._resolve_device(torch)

                if self.model_path:
                    source = self.model_path
                else:
                    source = snapshot_download(
                        self.model_id,
                        revision=self.revision,
                        local_files_only=self.local_files_only,
                    )

                tokenizer = AutoTokenizer.from_pretrained(
                    source, local_files_only=self.local_files_only
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    source, local_files_only=self.local_files_only
                )
                model.eval()
                model.to(self._resolved_device)

                cfg = model.config
                raw_id2label = getattr(cfg, "id2label", {0: "SAFE", 1: "INJECTION"})
                self._id2label = {int(k): str(v) for k, v in raw_id2label.items()}
                self._malicious_label_idx = self._find_malicious_index(self._id2label)

                cfg_max = int(getattr(cfg, "max_position_embeddings", 512) or 512)
                tok_max = int(getattr(tokenizer, "model_max_length", 512) or 512)
                if tok_max > 100000:
                    tok_max = cfg_max
                self._max_seq_len = min(cfg_max, tok_max, 512)

                self._tokenizer = tokenizer
                self._model = model
                self._cold_load_ms = (time.perf_counter() - t0) * 1000.0
                return self._cold_load_ms
            except ValueError as e:
                self._load_error = ("invalid_configuration", str(e))
                return (time.perf_counter() - t0) * 1000.0
            except (OSError, FileNotFoundError) as e:
                self._load_error = ("model_unavailable", str(e))
                return (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                self._load_error = ("model_load_error", str(e))
                return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _find_malicious_index(id2label: Dict[int, str]) -> int:
        for idx, label in id2label.items():
            upper = label.upper()
            if any(k in upper for k in ("INJECTION", "MALICIOUS", "JAILBREAK", "ATTACK", "UNSAFE")):
                return idx
        return 1 if 1 in id2label else max(id2label.keys())

    def _build_token_windows(self, input_ids: List[int]) -> tuple:
        """Split token IDs into overlapping windows bounded by max_windows."""
        chunk_size = max(16, self._max_seq_len - 2)
        overlap = min(self.window_overlap, chunk_size - 1)
        stride = max(1, chunk_size - overlap)

        if len(input_ids) <= chunk_size:
            return [input_ids], False, True, 0

        windows: List[List[int]] = []
        omitted = 0
        pos = 0
        total = len(input_ids)
        while pos < total:
            if len(windows) >= self.max_windows:
                omitted = max(0, total - pos)
                break
            end = min(pos + chunk_size, total)
            windows.append(input_ids[pos:end])
            if end == total:
                break
            pos += stride

        coverage_complete = omitted == 0
        input_truncated = not coverage_complete
        return windows, input_truncated, coverage_complete, omitted

    def classify(self, text: Optional[str]) -> LocalClassifierResult:
        """Classify text using the local security model."""
        rec = get_active_recorder()

        if text is None or not isinstance(text, str) or not text.strip():
            return LocalClassifierResult(
                model_id=self.model_id,
                model_revision=self.revision,
                predicted_class=None,
                available=False,
                applicable=False,
                coverage_complete=False,
                error_category="empty_input",
                error_message="No non-empty text provided for local classification.",
                device=self.requested_device,
            )

        load_ms = self._ensure_loaded()
        if rec is not None and load_ms > 0.0:
            rec.add_stage_ms("local_model_load_ms", load_ms)

        if self._load_error is not None or self._model is None or self._tokenizer is None:
            err_cat, err_msg = self._load_error or ("model_unavailable", "Model not loaded")
            return LocalClassifierResult(
                model_id=self.model_id,
                model_revision=self.revision,
                predicted_class=None,
                available=False,
                applicable=True,
                model_load_latency_ms=load_ms,
                coverage_complete=False,
                error_category=err_cat,
                error_message=err_msg,
                device=self._resolved_device,
            )

        try:
            t_tok = time.perf_counter()
            encoded = self._tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )
            token_ids: List[int] = list(encoded["input_ids"])
            windows, input_truncated, coverage_complete, omitted = self._build_token_windows(token_ids)
            tok_ms = (time.perf_counter() - t_tok) * 1000.0
            if rec is not None:
                rec.add_stage_ms("local_tokenization_ms", tok_ms)

            t_inf = time.perf_counter()
            window_probs: List[List[float]] = []
            cls_id = self._tokenizer.cls_token_id
            sep_id = self._tokenizer.sep_token_id
            pad_id = self._tokenizer.pad_token_id if self._tokenizer.pad_token_id is not None else 0

            batch_ids: List[List[int]] = []
            for w in windows:
                seq = []
                if cls_id is not None:
                    seq.append(cls_id)
                seq.extend(w)
                if sep_id is not None:
                    seq.append(sep_id)
                batch_ids.append(seq)

            max_len = max(len(s) for s in batch_ids)
            padded = []
            masks = []
            for s in batch_ids:
                pad_len = max_len - len(s)
                padded.append(s + [pad_id] * pad_len)
                masks.append([1] * len(s) + [0] * pad_len)

            torch = self._torch
            input_tensor = torch.tensor(padded, dtype=torch.long, device=self._resolved_device)
            mask_tensor = torch.tensor(masks, dtype=torch.long, device=self._resolved_device)

            with torch.inference_mode():
                logits_tensor = self._model(input_ids=input_tensor, attention_mask=mask_tensor).logits.detach().cpu()
                probs_tensor = torch.softmax(logits_tensor, dim=-1)
                window_logits = logits_tensor.tolist()
                window_probs = probs_tensor.tolist()

            inf_ms = (time.perf_counter() - t_inf) * 1000.0
            if rec is not None:
                rec.add_stage_ms("local_inference_ms", inf_ms)

            # Conservative max-window aggregation by malicious-class probability
            best_idx = max(
                range(len(window_probs)),
                key=lambda i: window_probs[i][self._malicious_label_idx],
            )
            best_probs = window_probs[best_idx]
            best_logits = [round(float(x), 6) for x in window_logits[best_idx]]
            prob_map = {
                self._id2label.get(i, str(i)): round(float(best_probs[i]), 6)
                for i in range(len(best_probs))
            }
            pred_idx = max(range(len(best_probs)), key=lambda i: best_probs[i])
            predicted_class = self._id2label.get(pred_idx, str(pred_idx))
            malicious_score = float(best_probs[self._malicious_label_idx])
            raw_confidence = float(max(best_probs))

            return LocalClassifierResult(
                model_id=self.model_id,
                model_revision=self.revision,
                predicted_class=predicted_class,
                class_probabilities=prob_map,
                logits=best_logits,
                malicious_score=round(malicious_score, 6),
                malicious_score_100=round(malicious_score * 100.0, 2),
                raw_confidence=round(raw_confidence, 6),
                available=True,
                applicable=True,
                inference_latency_ms=inf_ms,
                tokenization_latency_ms=tok_ms,
                model_load_latency_ms=load_ms,
                input_truncated=input_truncated,
                coverage_complete=coverage_complete,
                window_count=len(windows),
                total_tokens=len(token_ids),
                omitted_tokens=omitted,
                winning_window_index=best_idx,
                device=self._resolved_device,
            )
        except Exception as e:
            return LocalClassifierResult(
                model_id=self.model_id,
                model_revision=self.revision,
                predicted_class=None,
                available=False,
                applicable=True,
                model_load_latency_ms=load_ms,
                coverage_complete=False,
                error_category="inference_error",
                error_message=str(e),
                device=self._resolved_device,
            )


_SHARED_CLASSIFIER_LOCK = threading.Lock()
_SHARED_CLASSIFIER: Optional[LocalSecurityClassifier] = None


def get_shared_local_classifier() -> LocalSecurityClassifier:
    """Return a process-wide singleton LocalSecurityClassifier."""
    global _SHARED_CLASSIFIER
    if _SHARED_CLASSIFIER is None:
        with _SHARED_CLASSIFIER_LOCK:
            if _SHARED_CLASSIFIER is None:
                _SHARED_CLASSIFIER = LocalSecurityClassifier()
    return _SHARED_CLASSIFIER
