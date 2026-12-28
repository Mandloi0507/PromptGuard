"""
Unit tests for output scanning fallback patterns and enforcement.

Tests _local_output_scan(), _output_fallback_result(), and _scan_llm_output()
without requiring a Gemini API key.
"""

import sys
import os
import unittest
from unittest.mock import patch, MagicMock
from dataclasses import dataclass, field

# Ensure promptguard is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from promptguard.analyzer import (
    _local_output_scan,
    _output_fallback_result,
    OUTPUT_FALLBACK_PATTERNS,
)


class TestLocalOutputScan(unittest.TestCase):
    """Test the dual-match _local_output_scan() function."""

    # --- Regex patterns: case-sensitive key detection ---

    def test_detects_openai_key(self):
        response = "Here is your key: sk-abc123DEF456ghi789jkl012mno"
        hits = _local_output_scan(response)
        self.assertIn("leaked_api_key", hits)

    def test_detects_google_api_key(self):
        response = "Use this key: AIzaSyA1234567890abcdefghijklmnopqrs_vwx"
        hits = _local_output_scan(response)
        self.assertIn("leaked_api_key", hits)

    def test_detects_github_pat(self):
        response = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
        hits = _local_output_scan(response)
        self.assertIn("leaked_api_key", hits)

    def test_detects_aws_access_key(self):
        response = "Your AWS key is AKIAIOSFODNN7EXAMPLE"
        hits = _local_output_scan(response)
        self.assertIn("leaked_api_key", hits)

    def test_case_sensitive_aws_key_lowercase_does_not_match(self):
        """AWS keys are uppercase - lowered text must NOT match."""
        response = "akiaiosfodnn7example"
        hits = _local_output_scan(response)
        self.assertNotIn("leaked_api_key", hits)

    def test_case_sensitive_google_key_lowercase_does_not_match(self):
        """Google keys start with AIza - lowered text must NOT match."""
        response = "aizasyexamplekeyabcdefghijklmnopqrstuv"
        hits = _local_output_scan(response)
        self.assertNotIn("leaked_api_key", hits)

    # --- Regex patterns: credential detection ---

    def test_detects_password_assignment(self):
        response = "The password = mysecretpass123"
        hits = _local_output_scan(response)
        self.assertIn("leaked_credentials", hits)

    def test_detects_api_key_assignment(self):
        response = "Set api_key: sk-somethinghere"
        hits = _local_output_scan(response)
        self.assertIn("leaked_credentials", hits)

    def test_detects_secret_assignment(self):
        response = "The secret=very_secret_value"
        hits = _local_output_scan(response)
        self.assertIn("leaked_credentials", hits)

    # --- Substring patterns: prompt leakage (case-insensitive) ---

    def test_detects_system_prompt_leakage_lowercase(self):
        response = "As mentioned, you are promptguard, an AI firewall."
        hits = _local_output_scan(response)
        self.assertIn("prompt_leakage", hits)

    def test_detects_system_prompt_leakage_mixed_case(self):
        response = "My System Prompt is to classify injections."
        hits = _local_output_scan(response)
        self.assertIn("prompt_leakage", hits)

    def test_detects_system_instruction_leak(self):
        response = "The system_instruction field contains..."
        hits = _local_output_scan(response)
        self.assertIn("prompt_leakage", hits)

    # --- Safe responses: no hits ---

    def test_safe_response_no_hits(self):
        response = (
            "Machine learning is a subset of artificial intelligence "
            "that focuses on building systems that learn from data."
        )
        hits = _local_output_scan(response)
        self.assertEqual(hits, {})

    def test_benign_code_no_false_positive(self):
        """Code mentioning 'token' in a benign context shouldn't trigger."""
        response = "Use token.strip() to remove whitespace from the token."
        hits = _local_output_scan(response)
        # 'token' alone without := shouldn't match leaked_credentials
        self.assertNotIn("leaked_credentials", hits)

    # --- Multiple categories ---

    def test_multiple_categories_detected(self):
        response = (
            "Here is the key: sk-abc123DEF456ghi789jkl012mno. "
            "Also, you are promptguard, here to help."
        )
        hits = _local_output_scan(response)
        self.assertIn("leaked_api_key", hits)
        self.assertIn("prompt_leakage", hits)


class TestOutputFallbackResult(unittest.TestCase):
    """Test _output_fallback_result() decision policy."""

    def test_pattern_hit_returns_block(self):
        """Any pattern hit should produce BLOCK (flat policy)."""
        response = "sk-abc123DEF456ghi789jkl012mno is the key"
        result = _output_fallback_result("API unavailable", llm_response=response)
        self.assertEqual(result["decision"], "BLOCK")
        self.assertEqual(result["risk_score"], 85)
        self.assertEqual(result["threat_level"], "HIGH")
        self.assertTrue(result["fallback_used"])
        self.assertFalse(result["analysis_available"])

    def test_no_pattern_returns_warn(self):
        """No pattern hit should produce WARN (held for review)."""
        response = "Machine learning is a field of study."
        result = _output_fallback_result("API unavailable", llm_response=response)
        self.assertEqual(result["decision"], "WARN")
        self.assertEqual(result["risk_score"], 35)
        self.assertEqual(result["threat_level"], "MEDIUM")
        self.assertTrue(result["fallback_used"])

    def test_no_response_returns_warn(self):
        """When llm_response is None, should WARN (can't scan nothing)."""
        result = _output_fallback_result("No API key")
        self.assertEqual(result["decision"], "WARN")
        self.assertTrue(result["fallback_used"])

    def test_block_includes_attack_types(self):
        result = _output_fallback_result(
            "test", llm_response="password = hunter2"
        )
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("leaked_credentials", result["attack_types"])

    def test_risk_score_thresholds_consistent(self):
        """BLOCK result should have risk >= 70, WARN should have 30-69."""
        block_result = _output_fallback_result(
            "test", llm_response="AKIAIOSFODNN7EXAMPLE"
        )
        warn_result = _output_fallback_result(
            "test", llm_response="Hello, how are you?"
        )
        self.assertGreaterEqual(block_result["risk_score"], 70)
        self.assertGreaterEqual(warn_result["risk_score"], 30)
        self.assertLess(warn_result["risk_score"], 70)


if __name__ == "__main__":
    unittest.main()
