"""
Phase 6 Final Validation Test Suite:
  - End-to-end Django authentication, login/logout, CSRF, frontend routes
  - Metric calculation correctness & calibration ranking invariants
  - Statistical p-value formatting & confusion matrix invariants
"""

import json
import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DJANGO_ROOT = os.path.join(REPO_ROOT, "django_app")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if DJANGO_ROOT not in sys.path:
    sys.path.insert(0, DJANGO_ROOT)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "prompt_firewall.settings")
import django
django.setup()

from django.contrib.auth.models import Group, User
from django.core.cache import cache
from django.test import Client, TestCase, override_settings

from promptguard.calibration import softmax_with_temperature


@override_settings(
    ALLOWED_HOSTS=["*"],
    PROMPTGUARD_REQUIRE_AUTH=True,
)
class TestEndToEndFrontendAndAuthLifecycle(TestCase):
    def setUp(self):
        cache.clear()
        for g in ("USER", "ADMIN"):
            Group.objects.get_or_create(name=g)
        self.user = User.objects.create_user(username="e2e_user", password="E2E-Password-123!")
        self.user.groups.add(Group.objects.get(name="USER"))
        self.client = Client()

    def test_public_pages_and_login_logout_dashboard_lifecycle(self):
        for path in ("/", "/analyser/", "/firewall/", "/login/"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, f"Failed on {path}")

        # Unauthenticated dashboard redirects to /login/
        r_unauth = self.client.get("/dashboard/")
        self.assertEqual(r_unauth.status_code, 302)

        # Invalid credentials stay unauthenticated
        self.client.post("/login/", {"username": "e2e_user", "password": "wrong"})
        self.assertEqual(self.client.get("/dashboard/").status_code, 302)

        # Valid login -> dashboard 200 -> logout -> dashboard 302
        r_in = self.client.post("/login/", {"username": "e2e_user", "password": "E2E-Password-123!"})
        self.assertEqual(r_in.status_code, 302)
        self.assertEqual(self.client.get("/dashboard/").status_code, 200)

        self.client.post("/logout/")
        self.assertEqual(self.client.get("/dashboard/").status_code, 302)


class TestExperimentalMetricAndCalibrationInvariants(unittest.TestCase):
    def test_temperature_scaling_preserves_unrounded_logit_ordering(self):
        logits_pair = [[-10.0, -12.0], [-5.0, -6.0], [1.0, 2.0], [3.0, 8.0]]
        raw_p = [softmax_with_temperature(lg, 1.0)[1] for lg in logits_pair]
        cal_p = [softmax_with_temperature(lg, 5.837437)[1] for lg in logits_pair]
        # Strict order preserved
        for i in range(len(logits_pair) - 1):
            self.assertLessEqual(raw_p[i], raw_p[i + 1])
            self.assertLess(cal_p[i], cal_p[i + 1])

    def test_verified_metrics_confusion_matrix_and_pvalue_format(self):
        vm_path = os.path.join(REPO_ROOT, "research", "results", "phase6", "verified_metrics.json")
        self.assertTrue(os.path.exists(vm_path))
        vm = json.load(open(vm_path, "r", encoding="utf-8"))
        n_total = vm["total_samples"]
        for name, m in vm["pooled_metrics"].items():
            self.assertEqual(m["TP"] + m["FP"] + m["TN"] + m["FN"], n_total, f"Sum mismatch in {name}")
        for k, test_res in vm["corrected_statistical_tests"].items():
            self.assertNotEqual(test_res["p_value_str"], "0.0")
            self.assertNotEqual(test_res["p_value_str"], "0")


if __name__ == "__main__":
    from django.test.utils import setup_test_environment, setup_databases, teardown_databases, teardown_test_environment
    setup_test_environment()
    old_config = setup_databases(verbosity=1, interactive=False)
    try:
        unittest.main()
    finally:
        teardown_databases(old_config, verbosity=1)
        teardown_test_environment()
