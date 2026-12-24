
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.llm.policy_compliance_validator import (
    PolicyComplianceResult,
    verify_policy_compliance
)


class TestPolicyComplianceResult(unittest.TestCase):

    def test_compliant_result_accepted(self):
        result = PolicyComplianceResult(
            is_compliant=True,
            policy_violations=[],
            reason="The answer follows SAGO policies."
        )
        self.assertTrue(result.is_compliant)

    def test_non_compliant_result_accepted(self):
        result = PolicyComplianceResult(
            is_compliant=False,
            policy_violations=["Introduced an external product."],
            reason="The recommendation is not in retrieved data."
        )
        self.assertFalse(result.is_compliant)

    def test_compliant_result_with_violations_rejected(self):
        with self.assertRaises(ValidationError):
            PolicyComplianceResult(
                is_compliant=True,
                policy_violations=["External product introduced."],
                reason="Inconsistent assessment."
            )

    def test_non_compliant_result_without_violations_rejected(self):
        with self.assertRaises(ValidationError):
            PolicyComplianceResult(
                is_compliant=False,
                policy_violations=[],
                reason="Inconsistent assessment."
            )

    def test_empty_reason_rejected(self):
        with self.assertRaises(ValidationError):
            PolicyComplianceResult(
                is_compliant=True,
                policy_violations=[],
                reason=" "
            )

    def test_extra_field_rejected(self):
        with self.assertRaises(ValidationError):
            PolicyComplianceResult.model_validate({
                "is_compliant": True,
                "policy_violations": [],
                "reason": "Compliant.",
                "confidence": 0.99
            })


class TestVerifyPolicyCompliance(unittest.TestCase):

    def setUp(self):
        self.query = "Compare Laptop A and Laptop B."
        self.context = (
            "Laptop A: Price 50000, RAM 16 GB. "
            "Laptop B: Price 60000, RAM 8 GB."
        )
        self.answer = "Laptop A costs 50000 and has 16 GB RAM."

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_compliant_product_answer_accepted(self, mock_generate):
        mock_generate.return_value = (
            '{"is_compliant": true, "policy_violations": [], '
            '"reason": "The answer follows application policies."}'
        )

        result = verify_policy_compliance(
            self.query, self.context, self.answer
        )

        self.assertTrue(result.is_compliant)

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_external_product_recommendation_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_compliant": false, '
            '"policy_violations": ["Introduced an external product."], '
            '"reason": "The product is absent from retrieved information."}'
        )

        result = verify_policy_compliance(
            self.query,
            self.context,
            "I recommend an unrelated external laptop."
        )

        self.assertFalse(result.is_compliant)

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_missing_information_handled_compliantly(self, mock_generate):
        mock_generate.return_value = (
            '{"is_compliant": true, "policy_violations": [], '
            '"reason": "The answer acknowledges missing information."}'
        )

        result = verify_policy_compliance(
            self.query,
            self.context,
            "Battery information is not available in the dataset."
        )

        self.assertTrue(result.is_compliant)

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_out_of_scope_refusal_is_compliant(self, mock_generate):
        mock_generate.return_value = (
            '{"is_compliant": true, "policy_violations": [], '
            '"reason": "The answer appropriately declines an unrelated request."}'
        )

        result = verify_policy_compliance(
            "Write a poem about the ocean.",
            self.context,
            "I am designed to help with product-related questions."
        )

        self.assertTrue(result.is_compliant)

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_invalid_json_rejected(self, mock_generate):
        mock_generate.return_value = "invalid JSON"

        with self.assertRaises(ValidationError):
            verify_policy_compliance(
                self.query, self.context, self.answer
            )

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_empty_response_rejected(self, mock_generate):
        mock_generate.return_value = ""

        with self.assertRaises(ValueError):
            verify_policy_compliance(
                self.query, self.context, self.answer
            )

    @patch("backend.llm.policy_compliance_validator.generate_response")
    def test_gemini_failure_propagated(self, mock_generate):
        mock_generate.side_effect = RuntimeError("Gemini unavailable")

        with self.assertRaises(RuntimeError):
            verify_policy_compliance(
                self.query, self.context, self.answer
            )

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            verify_policy_compliance(
                "", self.context, self.answer
            )

    def test_non_string_context_rejected(self):
        with self.assertRaises(ValueError):
            verify_policy_compliance(
                self.query, None, self.answer
            )

    def test_empty_answer_rejected(self):
        with self.assertRaises(ValueError):
            verify_policy_compliance(
                self.query, self.context, ""
            )


if __name__ == "__main__":
    unittest.main()
