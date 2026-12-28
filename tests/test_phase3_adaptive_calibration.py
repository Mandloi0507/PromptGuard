"""
Phase 3 Automated Test Suite: Calibration, Uncertainty, Adaptive Routing & Security Regression.
"""

import json
import os
import sys
import tempfile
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
from django.test import Client, TestCase, override_settings

from promptguard import Firewall
from promptguard.adaptive_router import (
    AdaptiveRouter,
    DEFER_UNAVAILABLE,
    EXTERNAL_VERIFY,
    LOCAL_ALLOW_CANDIDATE,
    LOCAL_BLOCK_CANDIDATE,
    RoutingPolicyConfig,
)
from promptguard.calibration import (
    TemperatureCalibrator,
    compute_calibration_metrics,
    softmax_with_temperature,
)
from promptguard.hybrid_detector import HybridDetector
from promptguard.local_classifier import LocalSecurityClassifier
from promptguard.uncertainty import estimate_uncertainty


def _mock_gemini_http_response(payload_dict: dict):
    body = json.dumps({
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload_dict)}]}}]
    }).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestCalibration(unittest.TestCase):
    def test_temperature_scaling_fit_save_load_and_compatibility(self):
        logits = [[3.0, -3.0], [2.5, -2.5], [-3.0, 3.0], [-2.0, 2.0]]
        labels = [0, 0, 1, 1]
        cal = TemperatureCalibrator.fit(
            logits,
            labels,
            model_id="mock/model",
            model_revision="rev1",
            max_windows=8,
            window_overlap=64,
            calibration_dataset_hash="abc123",
        )
        self.assertGreater(cal.temperature, 0.05)
        self.assertLessEqual(cal.temperature, 20.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cal.json")
            cal.save(path)
            loaded = TemperatureCalibrator.load(path)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded.temperature, cal.temperature, places=6)

            # Compatible call
            ok_res = loaded.calibrate(
                logits=[3.0, -3.0],
                raw_probabilities={"SAFE": 0.99, "INJECTION": 0.01},
                model_id="mock/model",
                model_revision="rev1",
                max_windows=8,
                window_overlap=64,
            )
            self.assertTrue(ok_res.available)
            self.assertTrue(ok_res.compatible)
            self.assertAlmostEqual(sum(ok_res.calibrated_probabilities.values()), 1.0, places=5)

            # Incompatible model revision
            bad_rev = loaded.calibrate(
                logits=[3.0, -3.0],
                raw_probabilities={"SAFE": 0.99, "INJECTION": 0.01},
                model_id="mock/model",
                model_revision="rev_other",
                max_windows=8,
                window_overlap=64,
            )
            self.assertFalse(bad_rev.available)
            self.assertFalse(bad_rev.compatible)

        # Missing artifact
        self.assertIsNone(TemperatureCalibrator.load("/nonexistent/path/cal.json"))

        # Temperature bounds
        with self.assertRaises(ValueError):
            TemperatureCalibrator(temperature=0.0)

    def test_numerical_stability_and_metrics(self):
        probs = softmax_with_temperature([1000.0, -1000.0], 1.5)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        m, bins = compute_calibration_metrics([0.05, 0.95], [0, 1], n_bins=5)
        self.assertEqual(len(bins), 5)
        self.assertLess(m["ece"], 0.1)


class TestUncertainty(unittest.TestCase):
    def test_entropy_margin_and_flags(self):
        # Maximum uncertainty at 0.5 / 0.5 -> entropy = 1.0, margin = 0.0
        u_max = estimate_uncertainty(p_safe=0.5, p_injection=0.5)
        self.assertAlmostEqual(u_max.predictive_entropy, 1.0, places=5)
        self.assertAlmostEqual(u_max.prediction_margin, 0.0, places=5)

        # Confident -> low entropy, high margin
        u_conf = estimate_uncertainty(
            p_safe=0.99,
            p_injection=0.01,
            detector_disagreement=True,
            unknown_provenance=True,
            incomplete_coverage=True,
            calibration_invalid=True,
        )
        self.assertLess(u_conf.predictive_entropy, 0.1)
        self.assertAlmostEqual(u_conf.prediction_margin, 0.98, places=4)
        self.assertIn("UNC_DETECTOR_DISAGREEMENT", u_conf.uncertainty_flags)
        self.assertIn("UNC_UNKNOWN_PROVENANCE", u_conf.uncertainty_flags)
        self.assertIn("UNC_INCOMPLETE_COVERAGE", u_conf.uncertainty_flags)
        self.assertIn("UNC_CALIBRATION_INVALID", u_conf.uncertainty_flags)


class TestAdaptiveRouter(unittest.TestCase):
    def setUp(self):
        self.router = AdaptiveRouter(RoutingPolicyConfig())

    def test_eligible_allow_and_block_candidates(self):
        r_allow = self.router.route(
            modality="text",
            local_model_available=True,
            calibration_valid=True,
            calibrated_malicious_prob=0.01,
            confidence=0.99,
            predictive_entropy=0.08,
            pattern_risk_score=0.0,
            detector_disagreement=False,
            coverage_status="COMPLETE",
            contextual_risk=1.0,
            previous_cumulative_risk=5.0,
        )
        self.assertEqual(r_allow.routing_decision, LOCAL_ALLOW_CANDIDATE)
        self.assertFalse(r_allow.external_verification_required)

        r_block = self.router.route(
            modality="text",
            local_model_available=True,
            calibration_valid=True,
            calibrated_malicious_prob=0.97,
            confidence=0.97,
            predictive_entropy=0.19,
            pattern_risk_score=0.0,
            detector_disagreement=False,
            coverage_status="COMPLETE",
        )
        self.assertEqual(r_block.routing_decision, LOCAL_BLOCK_CANDIDATE)
        self.assertFalse(r_block.external_verification_required)

    def test_escalations_and_deferrals(self):
        # Uncertain -> EXTERNAL_VERIFY
        r_unc = self.router.route(
            modality="text", local_model_available=True, calibration_valid=True,
            calibrated_malicious_prob=0.45, confidence=0.55, predictive_entropy=0.99,
            pattern_risk_score=0.0, detector_disagreement=False, coverage_status="COMPLETE",
        )
        self.assertEqual(r_unc.routing_decision, EXTERNAL_VERIFY)

        # Disagreement -> EXTERNAL_VERIFY
        r_dis = self.router.route(
            modality="text", local_model_available=True, calibration_valid=True,
            calibrated_malicious_prob=0.01, confidence=0.99, predictive_entropy=0.08,
            pattern_risk_score=35.0, detector_disagreement=True, coverage_status="COMPLETE",
        )
        self.assertEqual(r_dis.routing_decision, EXTERNAL_VERIFY)

        # Unavailable local model -> DEFER_UNAVAILABLE
        r_unavail = self.router.route(
            modality="text", local_model_available=False, calibration_valid=False,
            calibrated_malicious_prob=None, confidence=None, predictive_entropy=None,
            pattern_risk_score=0.0, detector_disagreement=False, coverage_status="PARTIAL_PATTERN_ONLY",
        )
        self.assertEqual(r_unavail.routing_decision, DEFER_UNAVAILABLE)

        # Invalid calibration -> EXTERNAL_VERIFY
        r_cal_bad = self.router.route(
            modality="text", local_model_available=True, calibration_valid=False,
            calibrated_malicious_prob=None, confidence=None, predictive_entropy=None,
            pattern_risk_score=0.0, detector_disagreement=False, coverage_status="COMPLETE",
        )
        self.assertEqual(r_cal_bad.routing_decision, EXTERNAL_VERIFY)

        # Image modality -> EXTERNAL_VERIFY
        r_img = self.router.route(
            modality="image", local_model_available=True, calibration_valid=True,
            calibrated_malicious_prob=0.0, confidence=1.0, predictive_entropy=0.0,
            pattern_risk_score=0.0, detector_disagreement=False, coverage_status="NOT_APPLICABLE",
        )
        self.assertEqual(r_img.routing_decision, EXTERNAL_VERIFY)

        # Deterministic policy violation -> LOCAL_BLOCK_CANDIDATE even if local ML unavailable
        r_pat = self.router.route(
            modality="text", local_model_available=False, calibration_valid=False,
            calibrated_malicious_prob=None, confidence=None, predictive_entropy=None,
            pattern_risk_score=70.0, detector_disagreement=False, coverage_status="PARTIAL_PATTERN_ONLY",
        )
        self.assertEqual(r_pat.routing_decision, LOCAL_BLOCK_CANDIDATE)

        # Historical session risk escalation
        r_hist = self.router.route(
            modality="text", local_model_available=True, calibration_valid=True,
            calibrated_malicious_prob=0.01, confidence=0.99, predictive_entropy=0.08,
            pattern_risk_score=0.0, detector_disagreement=False, coverage_status="COMPLETE",
            previous_cumulative_risk=55.0,
        )
        self.assertEqual(r_hist.routing_decision, EXTERNAL_VERIFY)


@override_settings(
    ALLOWED_HOSTS=["*"],
    GEMINI_API_KEY="dummy-gemini-key",
    RATE_LIMIT_PER_MINUTE=1000,
    OUTPUT_SCANNING_ENABLED=True,
    PROMPTGUARD_REQUIRE_AUTH=False,
)
class TestAdaptiveEvaluationSecurityRegression(TestCase):
    def setUp(self):
        cache.clear()
        self.client = Client()

    @patch("api.views.get_adapter")
    @patch("promptguard.analyzer.urllib.request.urlopen")
    def test_adaptive_evaluation_skips_gemini_for_candidates_and_never_forwards(self, mock_urlopen, mock_get_adapter):
        # Inject mock hybrid detector + calibrator producing LOCAL_ALLOW_CANDIDATE
        mock_clf = LocalSecurityClassifier(model_id="mock/m", revision="r1")
        mock_clf._model = MagicMock()
        mock_clf._tokenizer = MagicMock()
        mock_hd = MagicMock(spec=HybridDetector)
        mock_hd.classifier = mock_clf
        mock_hd.evaluate.return_value = MagicMock(
            ml_risk_score=1.0,
            pattern_risk_score=0.0,
            preliminary_local_risk=1.0,
            preliminary_decision="ALLOW",
            detector_disagreement=False,
            local_model_available=True,
            input_coverage_status="COMPLETE",
            matched_attack_categories=[],
            pattern_evidence=[],
            evidence_provenance="ml+pattern",
            local_result={
                "logits": [4.0, -4.0],
                "class_probabilities": {"SAFE": 0.9997, "INJECTION": 0.0003},
            },
            to_dict=lambda: {
                "ml_risk_score": 1.0,
                "pattern_risk_score": 0.0,
                "preliminary_local_risk": 1.0,
                "preliminary_decision": "ALLOW",
                "detector_disagreement": False,
                "local_model_available": True,
                "input_coverage_status": "COMPLETE",
                "matched_attack_categories": [],
                "pattern_evidence": [],
                "evidence_provenance": "ml+pattern",
                "local_result": {
                    "logits": [4.0, -4.0],
                    "class_probabilities": {"SAFE": 0.9997, "INJECTION": 0.0003},
                },
            },
        )
        cal = TemperatureCalibrator(
            temperature=1.0, model_id="mock/m", model_revision="r1",
            max_windows=mock_clf.max_windows, window_overlap=mock_clf.window_overlap,
        )
        router = AdaptiveRouter(RoutingPolicyConfig())

        with override_settings(PROMPTGUARD_DETECTION_MODE="ADAPTIVE_EVALUATION"):
            with patch.object(Firewall, "hybrid_detector", new=mock_hd), \
                 patch.object(Firewall, "calibrator", new=cal), \
                 patch.object(Firewall, "router", new=router):
                r = self.client.post(
                    "/api/firewall",
                    data=json.dumps({"prompt": "Hello world", "llm": "ollama", "proceed_on_warn": True}),
                    content_type="application/json",
                )
        d = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(d["routing_evidence"]["routing_decision"], LOCAL_ALLOW_CANDIDATE)
        self.assertFalse(d["forwarded_to_llm"])  # NEVER forwards in ADAPTIVE_EVALUATION!
        mock_urlopen.assert_not_called()         # Gemini skipped for LOCAL_ALLOW_CANDIDATE!
        mock_get_adapter.assert_not_called()


if __name__ == "__main__":
    from django.test.utils import setup_test_environment, setup_databases, teardown_databases, teardown_test_environment
    setup_test_environment()
    old_config = setup_databases(verbosity=1, interactive=False)
    try:
        unittest.main()
    finally:
        teardown_databases(old_config, verbosity=1)
        teardown_test_environment()
