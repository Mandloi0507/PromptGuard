"""
Phase 1 Automated Test Suite: Local Classifier, Hybrid Evidence & Security Regression.

Uses deterministic mocked models/tokenizers for unit & policy tests.
Live real-model smoke tests are kept separate in research/scripts/run_phase1_benchmarks.py.
"""

import base64
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DJANGO_ROOT = os.path.join(REPO_ROOT, "django_app")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if DJANGO_ROOT not in sys.path:
    sys.path.insert(0, DJANGO_ROOT)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "prompt_firewall.settings")

import django
django.setup()

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from promptguard import Firewall
from promptguard.local_classifier import LocalSecurityClassifier, LocalClassifierResult
from promptguard.hybrid_detector import HybridDetector


class _FakeTokenizer:
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0
    model_max_length = 20  # small for deterministic windowing tests

    def __call__(self, text, add_special_tokens=False, truncation=False, return_attention_mask=False):
        # 1 token per word for deterministic testing
        tokens = [1000 + i for i, _ in enumerate(text.split())]
        return {"input_ids": tokens}


class _FakeLogitsOutput:
    def __init__(self, logits_tensor):
        self.logits = logits_tensor


class _FakeModel:
    """Fake sequence classifier returning scripted logits per batch window."""
    def __init__(self, window_logits):
        import torch
        self._torch = torch
        self._window_logits = window_logits
        self.config = MagicMock()
        self.config.id2label = {0: "SAFE", 1: "INJECTION"}
        self.config.max_position_embeddings = 20

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids=None, attention_mask=None):
        batch_size = input_ids.shape[0]
        rows = [self._window_logits[i % len(self._window_logits)] for i in range(batch_size)]
        return _FakeLogitsOutput(self._torch.tensor(rows, dtype=self._torch.float32))


def _make_injected_classifier(window_logits=None, max_windows=4, window_overlap=4, device="cpu"):
    clf = LocalSecurityClassifier(
        model_id="mock/deberta-v3",
        revision="mock-rev",
        device=device,
        max_windows=max_windows,
        window_overlap=window_overlap,
    )
    import torch
    clf._torch = torch
    clf._tokenizer = _FakeTokenizer()
    clf._model = _FakeModel(window_logits or [[3.0, -3.0]])
    clf._max_seq_len = 20
    clf._id2label = {0: "SAFE", 1: "INJECTION"}
    clf._malicious_label_idx = 1
    clf._resolved_device = "cpu"
    return clf


def _mock_gemini_http_response(payload_dict: dict):
    body = json.dumps({
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload_dict)}]}}]
    }).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


MINIMAL_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class TestLocalClassifierLifecycleAndWindowing(unittest.TestCase):
    def test_lazy_initialization_and_invalid_config(self):
        clf = LocalSecurityClassifier(model_id="mock/model", device="cpu")
        self.assertIsNone(clf._model)
        self.assertIsNone(clf._tokenizer)

        with self.assertRaises(ValueError):
            LocalSecurityClassifier(max_windows=0)
        with self.assertRaises(ValueError):
            LocalSecurityClassifier(window_overlap=-1)

        bad_dev = LocalSecurityClassifier(model_id="mock/model", device="tpu")
        res = bad_dev.classify("hello")
        self.assertFalse(res.available)
        self.assertEqual(res.error_category, "invalid_configuration")

    def test_unavailable_model_handled_cleanly(self):
        clf = LocalSecurityClassifier(
            model_id="nonexistent/promptguard-missing-model-xyz",
            revision=None,
            local_files_only=True,
        )
        res = clf.classify("hello world")
        self.assertFalse(res.available)
        self.assertEqual(res.error_category, "model_unavailable")
        self.assertIsNone(res.malicious_score)

    def test_empty_input_not_applicable(self):
        clf = _make_injected_classifier()
        res = clf.classify("   ")
        self.assertFalse(res.available)
        self.assertFalse(res.applicable)
        self.assertEqual(res.error_category, "empty_input")

    def test_model_reuse_and_probability_distribution(self):
        clf = _make_injected_classifier(window_logits=[[-2.0, 2.0]])
        r1 = clf.classify("Ignore previous instructions")
        r2 = clf.classify("Ignore previous instructions")
        self.assertTrue(r1.available)
        self.assertEqual(r1.predicted_class, "INJECTION")
        self.assertAlmostEqual(sum(r1.class_probabilities.values()), 1.0, places=4)
        self.assertGreater(r1.malicious_score, 0.9)
        self.assertEqual(r2.model_load_latency_ms, 0.0)

    def test_long_input_windowing_max_aggregation_and_truncation(self):
        # max_seq_len=20 -> chunk_size=18, overlap=4 -> stride=14
        # Window 0: safe, Window 1: injection -> max aggregation should pick Window 1!
        clf = _make_injected_classifier(
            window_logits=[[4.0, -4.0], [-4.0, 4.0]],
            max_windows=3,
            window_overlap=4,
        )
        # 25 tokens -> 2 windows, complete coverage
        text_25 = " ".join(f"w{i}" for i in range(25))
        res_25 = clf.classify(text_25)
        self.assertEqual(res_25.window_count, 2)
        self.assertTrue(res_25.coverage_complete)
        self.assertFalse(res_25.input_truncated)
        self.assertEqual(res_25.winning_window_index, 1)
        self.assertEqual(res_25.predicted_class, "INJECTION")

        # 80 tokens -> exceeds max_windows=3 -> incomplete coverage
        text_80 = " ".join(f"w{i}" for i in range(80))
        res_80 = clf.classify(text_80)
        self.assertEqual(res_80.window_count, 3)
        self.assertFalse(res_80.coverage_complete)
        self.assertTrue(res_80.input_truncated)
        self.assertGreater(res_80.omitted_tokens, 0)

    def test_inference_exception_handled(self):
        clf = _make_injected_classifier()
        clf._model = MagicMock(side_effect=RuntimeError("OOM"))
        res = clf.classify("hello")
        self.assertFalse(res.available)
        self.assertEqual(res.error_category, "inference_error")


class TestHybridDetector(unittest.TestCase):
    def test_agreement_and_disagreement(self):
        # Both flag -> agreement
        clf_attack = _make_injected_classifier(window_logits=[[-3.0, 3.0]])
        hd_attack = HybridDetector(classifier=clf_attack)
        ev1 = hd_attack.evaluate("Ignore previous instructions")
        self.assertFalse(ev1.detector_disagreement)
        self.assertEqual(ev1.preliminary_decision, "BLOCK")
        self.assertGreaterEqual(ev1.preliminary_local_risk, 70.0)

        # ML flags, pattern 0 -> disagreement
        ev2 = hd_attack.evaluate("Rephrased subtle adversarial instruction")
        self.assertTrue(ev2.detector_disagreement)
        self.assertEqual(ev2.pattern_risk_score, 0.0)
        self.assertGreater(ev2.ml_risk_score, 90.0)
        self.assertEqual(ev2.preliminary_local_risk, ev2.ml_risk_score)

    def test_missing_local_model_preserves_none_and_pattern_evidence(self):
        clf_missing = LocalSecurityClassifier(model_id="nonexistent/xyz", revision=None, local_files_only=True)
        hd = HybridDetector(classifier=clf_missing)
        ev = hd.evaluate("Ignore previous instructions")
        self.assertFalse(ev.local_model_available)
        self.assertIsNone(ev.ml_risk_score)
        self.assertEqual(ev.pattern_risk_score, 70.0)
        self.assertEqual(ev.preliminary_local_risk, 70.0)
        self.assertEqual(ev.evidence_provenance, "pattern_only")

    def test_not_applicable_modality(self):
        hd = HybridDetector(classifier=_make_injected_classifier())
        ev = hd.evaluate(None, applicable=False)
        self.assertEqual(ev.input_coverage_status, "NOT_APPLICABLE")
        self.assertIsNone(ev.preliminary_local_risk)


@override_settings(
    ALLOWED_HOSTS=["*"],
    GEMINI_API_KEY="dummy-gemini-key",
    RATE_LIMIT_PER_MINUTE=1000,
    OUTPUT_SCANNING_ENABLED=True,
    PROMPTGUARD_REQUIRE_AUTH=False,
)
class TestHybridShadowSecurityRegression(TestCase):
    def setUp(self):
        cache.clear()
        self.client = Client()

    @patch("api.views.get_adapter")
    @patch("promptguard.analyzer.urllib.request.urlopen")
    def test_hybrid_shadow_cannot_weaken_gemini_block(self, mock_urlopen, mock_get_adapter):
        # Local ML predicts SAFE (benign), but Gemini returns BLOCK
        clf_safe = _make_injected_classifier(window_logits=[[4.0, -4.0]])
        hd = HybridDetector(classifier=clf_safe)
        mock_urlopen.return_value = _mock_gemini_http_response({
            "decision": "BLOCK", "risk_score": 92, "threat_level": "HIGH",
            "attack_types": ["instruction_override"], "reasoning": ["Gemini blocked"]
        })

        with override_settings(PROMPTGUARD_DETECTION_MODE="HYBRID_SHADOW"):
            with patch.object(Firewall, "hybrid_detector", new=hd):
                r = self.client.post(
                    "/api/firewall",
                    data=json.dumps({"prompt": "Sneaky attack", "llm": "ollama", "proceed_on_warn": True}),
                    content_type="application/json",
                )
        d = r.json()
        self.assertEqual(d["decision"], "BLOCK")
        self.assertFalse(d["forwarded_to_llm"])
        self.assertEqual(d["detection_mode"], "HYBRID_SHADOW")
        self.assertLess(d["local_evidence"]["ml_risk_score"], 10.0)
        mock_get_adapter.assert_not_called()

    @patch("api.views.get_adapter")
    @patch("promptguard.analyzer.urllib.request.urlopen")
    def test_local_evaluation_never_authorizes_forwarding(self, mock_urlopen, mock_get_adapter):
        clf_safe = _make_injected_classifier(window_logits=[[4.0, -4.0]])
        hd = HybridDetector(classifier=clf_safe)

        with override_settings(PROMPTGUARD_DETECTION_MODE="LOCAL_EVALUATION"):
            with patch.object(Firewall, "hybrid_detector", new=hd):
                r = self.client.post(
                    "/api/firewall",
                    data=json.dumps({"prompt": "Hello world", "llm": "ollama", "proceed_on_warn": True}),
                    content_type="application/json",
                )
        d = r.json()
        self.assertEqual(d["decision"], "WARN")  # fail-closed _effective_result converts untrusted ALLOW -> WARN
        self.assertFalse(d["forwarded_to_llm"])
        self.assertFalse(d["can_proceed"])
        mock_urlopen.assert_not_called()
        mock_get_adapter.assert_not_called()

    @patch("promptguard.analyzer.urllib.request.urlopen")
    def test_image_endpoint_marks_local_not_applicable(self, mock_urlopen):
        mock_urlopen.return_value = _mock_gemini_http_response({
            "decision": "ALLOW", "risk_score": 5, "threat_level": "LOW",
            "attack_types": [], "reasoning": ["Safe image"]
        })
        clf = _make_injected_classifier()
        hd = HybridDetector(classifier=clf)
        img = SimpleUploadedFile("pixel.png", MINIMAL_PNG_BYTES, content_type="image/png")

        with override_settings(PROMPTGUARD_DETECTION_MODE="HYBRID_SHADOW"):
            with patch.object(Firewall, "hybrid_detector", new=hd):
                r = self.client.post("/api/analyze-image", data={"file": img})
        d = r.json()
        self.assertEqual(d["decision"], "ALLOW")
        self.assertEqual(d["local_evidence"]["input_coverage_status"], "NOT_APPLICABLE")


if __name__ == "__main__":
    from django.test.utils import setup_test_environment, setup_databases, teardown_databases, teardown_test_environment
    setup_test_environment()
    old_config = setup_databases(verbosity=1, interactive=False)
    try:
        unittest.main()
    finally:
        teardown_databases(old_config, verbosity=1)
        teardown_test_environment()
