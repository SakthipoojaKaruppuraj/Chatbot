import unittest
from unittest.mock import patch

from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator
)


class TestQueryRelevance(unittest.TestCase):

    def setUp(self):
        self.validator = AnswerabilityValidator()

        self.products = [
            {
                "title": "Dell Inspiron Laptop",
                "main_category": "Computers",
                "categories": ["Laptops", "Traditional Laptops"]
            },
            {
                "title": "Laptop Cooling Pad",
                "main_category": "Electronics",
                "categories": ["Laptop Accessories"]
            },
            {
                "title": "HP Pavilion Laptop",
                "main_category": "Computers",
                "categories": ["Laptops"]
            }
        ]

    @patch(
        "backend.retrieval_systems.answerability_validator.generate_response"
    )
    def test_relevant_products_retained(self, mock_gemini):

        mock_gemini.return_value = """
        {
            "relevant_product_indices": [0, 1, 2],
            "excluded_products": []
        }
        """

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            self.products
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["relevant_product_indices"], [0, 1, 2])

    @patch(
        "backend.retrieval_systems.answerability_validator.generate_response"
    )
    def test_irrelevant_product_excluded(self, mock_gemini):

        mock_gemini.return_value = """
        {
            "relevant_product_indices": [0, 2],
            "excluded_products": [
                {
                    "index": 1,
                    "reason": "Laptop accessory."
                }
            ]
        }
        """

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            self.products
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["relevant_product_indices"], [0, 2])
        self.assertEqual(len(result["excluded_products"]), 1)

    @patch(
        "backend.retrieval_systems.answerability_validator.generate_response"
    )
    def test_duplicate_indices_rejected(self, mock_gemini):

        mock_gemini.return_value = """
        {
            "relevant_product_indices": [0, 0, 2],
            "excluded_products": [
                {"index": 1, "reason": "Accessory"}
            ]
        }
        """

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            self.products
        )

        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["relevant_product_indices"], [])

    @patch(
        "backend.retrieval_systems.answerability_validator.generate_response"
    )
    def test_missing_indices_rejected(self, mock_gemini):

        mock_gemini.return_value = """
        {
            "relevant_product_indices": [0],
            "excluded_products": []
        }
        """

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            self.products
        )

        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["relevant_product_indices"], [])

    @patch(
        "backend.retrieval_systems.answerability_validator.generate_response"
    )
    def test_gemini_exception_fails_closed(self, mock_gemini):

        mock_gemini.side_effect = Exception("Simulated API failure")

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            self.products
        )

        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["relevant_product_indices"], [])

    def test_empty_products(self):

        result = self.validator.validate_product_relevance(
            "Suggest laptops",
            []
        )

        self.assertEqual(result["status"], "NO_PRODUCTS")
        self.assertEqual(result["relevant_product_indices"], [])


if __name__ == "__main__":
    unittest.main()