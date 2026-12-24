import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.llm.semantic_relevance_validator import (
    SemanticRelevanceResult,
    verify_semantic_relevance
)


class TestSemanticRelevanceValidator(unittest.TestCase):

    @patch("backend.llm.semantic_relevance_validator.generate_response")
    def test_relevant_answer_accepted(self, mock_generate):

        mock_generate.return_value = """
        {
            "is_relevant": true,
            "relevance_issues": [],
            "reason": "The answer directly addresses the requested RAM specification."
        }
        """

        result = verify_semantic_relevance(
            user_query="Suggest laptops with 16GB RAM.",
            generated_answer="Laptop A has 16GB RAM."
        )

        self.assertTrue(result.is_relevant)
        self.assertEqual(result.relevance_issues, [])

    @patch("backend.llm.semantic_relevance_validator.generate_response")
    def test_irrelevant_answer_rejected(self, mock_generate):

        mock_generate.return_value = """
        {
            "is_relevant": false,
            "relevance_issues": ["The answer discusses unrelated smartphone features."],
            "reason": "The answer does not address the laptop recommendation request."
        }
        """

        result = verify_semantic_relevance(
            user_query="Suggest laptops with 16GB RAM.",
            generated_answer="Here are some smartphones with excellent cameras."
        )

        self.assertFalse(result.is_relevant)
        self.assertTrue(result.relevance_issues)

    @patch("backend.llm.semantic_relevance_validator.generate_response")
    def test_incomplete_answer_rejected(self, mock_generate):

        mock_generate.return_value = """
        {
            "is_relevant": false,
            "relevance_issues": ["The requested comparison is missing."],
            "reason": "The answer mentions products but does not compare them."
        }
        """

        result = verify_semantic_relevance(
            user_query="Compare the price and ratings of both laptops.",
            generated_answer="Laptop A and Laptop B are available."
        )

        self.assertFalse(result.is_relevant)

    def test_empty_user_query_rejected(self):

        with self.assertRaises(ValueError):
            verify_semantic_relevance(
                user_query=" ",
                generated_answer="Laptop A has 16GB RAM."
            )

    def test_empty_generated_answer_rejected(self):

        with self.assertRaises(ValueError):
            verify_semantic_relevance(
                user_query="Suggest a laptop.",
                generated_answer=" "
            )

    @patch("backend.llm.semantic_relevance_validator.generate_response")
    def test_gemini_failure_rejected(self, mock_generate):

        mock_generate.return_value = None

        with self.assertRaises(ValueError):
            verify_semantic_relevance(
                user_query="Suggest a laptop.",
                generated_answer="Laptop A is available."
            )

    @patch("backend.llm.semantic_relevance_validator.generate_response")
    def test_invalid_json_rejected(self, mock_generate):

        mock_generate.return_value = "Invalid JSON response"

        with self.assertRaises(ValidationError):
            verify_semantic_relevance(
                user_query="Suggest a laptop.",
                generated_answer="Laptop A is available."
            )

    def test_inconsistent_result_rejected(self):

        with self.assertRaises(ValidationError):
            SemanticRelevanceResult(
                is_relevant=True,
                relevance_issues=["The answer is unrelated."],
                reason="The answer is relevant."
            )

        with self.assertRaises(ValidationError):
            SemanticRelevanceResult(
                is_relevant=False,
                relevance_issues=[],
                reason="The answer is irrelevant."
            )


if __name__ == "__main__":
    unittest.main()
