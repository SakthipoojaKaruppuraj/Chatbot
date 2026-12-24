
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.llm.groundedness_validator import (
    GroundednessResult,
    verify_groundedness
)


class TestGroundednessResult(unittest.TestCase):

    def test_grounded_answer_is_valid(self):
        result = GroundednessResult(
            is_grounded=True,
            unsupported_claims=[],
            reason="All product claims are supported."
        )
        self.assertTrue(result.is_grounded)

    def test_unsupported_claim_is_valid(self):
        result = GroundednessResult(
            is_grounded=False,
            unsupported_claims=["The laptop has 32 GB RAM."],
            reason="The RAM capacity is not supported."
        )
        self.assertFalse(result.is_grounded)

    def test_grounded_answer_cannot_have_unsupported_claims(self):
        with self.assertRaises(ValidationError):
            GroundednessResult(
                is_grounded=True,
                unsupported_claims=["Unsupported price"],
                reason="Inconsistent result."
            )

    def test_ungrounded_answer_requires_unsupported_claims(self):
        with self.assertRaises(ValidationError):
            GroundednessResult(
                is_grounded=False,
                unsupported_claims=[],
                reason="Inconsistent result."
            )

    def test_empty_reason_rejected(self):
        with self.assertRaises(ValidationError):
            GroundednessResult(
                is_grounded=True,
                unsupported_claims=[],
                reason="   "
            )

    def test_unexpected_field_rejected(self):
        with self.assertRaises(ValidationError):
            GroundednessResult.model_validate({
                "is_grounded": True,
                "unsupported_claims": [],
                "reason": "Valid reason.",
                "confidence": 0.99
            })

    def test_non_boolean_grounded_value_rejected(self):
        with self.assertRaises(ValidationError):
            GroundednessResult(
                is_grounded="true",
                unsupported_claims=[],
                reason="Valid reason."
            )


class TestVerifyGroundedness(unittest.TestCase):

    def setUp(self):
        self.user_query = "Compare the two laptops."
        self.product_context = (
            "Laptop A: Price 50000, RAM 16 GB, rating 4.5. "
            "Laptop B: Price 60000, RAM 8 GB, rating 4.2."
        )
        self.generated_answer = (
            "Laptop A costs 50000 and has 16 GB RAM."
        )

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_supported_product_claims_accepted(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": true, '
            '"unsupported_claims": [], '
            '"reason": "All claims match the evidence."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            self.generated_answer
        )

        self.assertTrue(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_fabricated_specification_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": false, '
            '"unsupported_claims": ["Laptop A has 32 GB RAM."], '
            '"reason": "The evidence states 16 GB RAM."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Laptop A has 32 GB RAM."
        )

        self.assertFalse(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_incorrect_numerical_claim_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": false, '
            '"unsupported_claims": ["Laptop A costs 45000."], '
            '"reason": "The evidence states 50000."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Laptop A costs 45000."
        )

        self.assertFalse(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_contradictory_claim_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": false, '
            '"unsupported_claims": ["Laptop A has 32 GB RAM."], '
            '"reason": "The evidence states 16 GB RAM."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Laptop A has 16 GB RAM and 32 GB RAM."
        )

        self.assertFalse(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_fabricated_citation_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": false, '
            '"unsupported_claims": ["The cited source does not exist in the evidence."], '
            '"reason": "The citation cannot be verified."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Laptop A has 16 GB RAM [Source 99]."
        )

        self.assertFalse(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_unsupported_comparison_rejected(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": false, '
            '"unsupported_claims": ["Laptop A has better battery life."], '
            '"reason": "Battery life is absent from the evidence."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Laptop A has better battery life."
        )

        self.assertFalse(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_missing_information_acknowledged(self, mock_generate):
        mock_generate.return_value = (
            '{"is_grounded": true, '
            '"unsupported_claims": [], '
            '"reason": "The answer correctly acknowledges unavailable battery data."}'
        )

        result = verify_groundedness(
            self.user_query,
            self.product_context,
            "Battery life information is not available."
        )

        self.assertTrue(result.is_grounded)

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_invalid_json_rejected(self, mock_generate):
        mock_generate.return_value = "not valid JSON"

        with self.assertRaises(ValidationError):
            verify_groundedness(
                self.user_query,
                self.product_context,
                self.generated_answer
            )

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_empty_gemini_response_rejected(self, mock_generate):
        mock_generate.return_value = ""

        with self.assertRaises(ValueError):
            verify_groundedness(
                self.user_query,
                self.product_context,
                self.generated_answer
            )

    @patch("backend.llm.groundedness_validator.generate_response")
    def test_gemini_failure_propagated(self, mock_generate):
        mock_generate.side_effect = RuntimeError("Gemini unavailable")

        with self.assertRaises(RuntimeError):
            verify_groundedness(
                self.user_query,
                self.product_context,
                self.generated_answer
            )

    def test_empty_user_query_rejected(self):
        with self.assertRaises(ValueError):
            verify_groundedness(
                "",
                self.product_context,
                self.generated_answer
            )

    def test_non_string_product_context_rejected(self):
        with self.assertRaises(ValueError):
            verify_groundedness(
                self.user_query,
                None,
                self.generated_answer
            )

    def test_empty_generated_answer_rejected(self):
        with self.assertRaises(ValueError):
            verify_groundedness(
                self.user_query,
                self.product_context,
                " "
            )


if __name__ == "__main__":
    unittest.main()
