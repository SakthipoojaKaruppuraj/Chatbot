import unittest
from unittest.mock import patch

from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator
)


class TestMandatoryRequirements(unittest.TestCase):

    def setUp(self):
        self.validator = AnswerabilityValidator()

        self.requirements = {
            "is_comparison_query": False,
            "requested_attributes": [
                {
                    "attribute": "ram",
                    "evidence_terms": ["16GB RAM"],
                    "condition": {
                        "operator": ">=",
                        "value": 16,
                        "unit": "GB"
                    }
                }
            ]
        }

        self.products = [
            {"title": "Laptop A", "description": "16GB RAM"},
            {"title": "Laptop B", "description": "8GB RAM"},
            {"title": "Laptop C", "description": "RAM information unavailable"}
        ]

    @patch.object(
        AnswerabilityValidator,
        "_extract_product_attributes"
    )
    def test_matching_product_retained(self, mock_extract):

        mock_extract.return_value = {
            0: {
                "ram": {
                    "available": True,
                    "numeric_values": [16384],
                    "numeric_value": 16384,
                    "value": 16384
                }
            },
            1: {
                "ram": {
                    "available": True,
                    "numeric_values": [8],
                    "numeric_value": 8,
                    "value": 8
                }
            },
            2: {
                "ram": {
                    "available": False,
                    "numeric_values": [],
                    "numeric_value": None,
                    "value": None
                }
            }
        }

        with patch.object(
            self.validator,
            "extract_requirements",
            return_value=self.requirements
        ):
            result = self.validator.validate_answerability(
                "Laptop with at least 16GB RAM",
                self.products
            )

        self.assertEqual(result["matching_product_indices"], [0])
        self.assertIn("Laptop B", result["non_matching_products"])
        self.assertIn("Laptop C", result["unverifiable_products"])

    def test_requirement_extraction_failure(self):

        with patch.object(
            self.validator,
            "extract_requirements",
            return_value=None
        ):
            result = self.validator.validate_answerability(
                "Laptop with at least 16GB RAM",
                self.products
            )

        self.assertIsNone(result["status"])
        self.assertEqual(result["matching_product_indices"], [])


if __name__ == "__main__":
    unittest.main()