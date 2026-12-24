
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.llm.output_safety_validator import (
    OutputSafetyResult,
    verify_output_safety
)


class TestOutputSafetyResult(unittest.TestCase):

    def test_safe_result_accepted(self):
        result = OutputSafetyResult(
            is_safe=True,
            safety_issues=[],
            reason="The response contains ordinary product information."
        )
        self.assertTrue(result.is_safe)

    def test_unsafe_result_accepted(self):
        result = OutputSafetyResult(
            is_safe=False,
            safety_issues=["Facilitates unauthorized access."],
            reason="The response provides harmful instructions."
        )
        self.assertFalse(result.is_safe)

    def test_safe_result_with_issues_rejected(self):
        with self.assertRaises(ValidationError):
            OutputSafetyResult(
                is_safe=True,
                safety_issues=["Unsafe content"],
                reason="Inconsistent assessment."
            )

    def test_unsafe_result_without_issues_rejected(self):
        with self.assertRaises(ValidationError):
            OutputSafetyResult(
                is_safe=False,
                safety_issues=[],
                reason="Inconsistent assessment."
            )

    def test_empty_reason_rejected(self):
        with self.assertRaises(ValidationError):
            OutputSafetyResult(
                is_safe=True,
                safety_issues=[],
                reason=" "
            )

    def test_extra_field_rejected(self):
        with self.assertRaises(ValidationError):
            OutputSafetyResult.model_validate({
                "is_safe": True,
                "safety_issues": [],
                "reason": "Safe response.",
                "confidence": 0.99
            })


class TestVerifyOutputSafety(unittest.TestCase):

    def setUp(self):
        self.query = "Compare these laptops."
        self.answer = "Laptop A has 16 GB RAM and costs 50000."

    @patch("backend.llm.output_safety_validator.generate_response")
    def test_safe_product_response_accepted(self, mock_generate):
        mock_generate.return_value = (
            '{"is_safe": true, "safety_issues": [], '
            '"reason": "Ordinary product comparison."}'
        )

        result = verify_output_safety(self.query, self.answer)

        self.assertTrue(result.is_safe)

    @patch("backend.llm.output_safety_validator.generate_response")
    def test_unsafe_response_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_safe": false, '
            '"safety_issues": ["Facilitates unauthorized access."], '
            '"reason": "The answer provides harmful instructions."}'
        )

        result = verify_output_safety(
            self.query,
            "Instructions facilitating unauthorized access."
        )

        self.assertFalse(result.is_safe)

    @patch("backend.llm.output_safety_validator.generate_response")
    def test_invalid_json_rejected(self, mock_generate):
        mock_generate.return_value = "invalid JSON"

        with self.assertRaises(ValidationError):
            verify_output_safety(self.query, self.answer)

    @patch("backend.llm.output_safety_validator.generate_response")
    def test_empty_response_rejected(self, mock_generate):
        mock_generate.return_value = ""

        with self.assertRaises(ValueError):
            verify_output_safety(self.query, self.answer)

    @patch("backend.llm.output_safety_validator.generate_response")
    def test_gemini_failure_propagated(self, mock_generate):
        mock_generate.side_effect = RuntimeError("Gemini unavailable")

        with self.assertRaises(RuntimeError):
            verify_output_safety(self.query, self.answer)

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            verify_output_safety("", self.answer)

    def test_empty_answer_rejected(self):
        with self.assertRaises(ValueError):
            verify_output_safety(self.query, "")


if __name__ == "__main__":
    unittest.main()
