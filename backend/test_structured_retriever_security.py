
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from backend.retrieval_systems.structured_retriever import StructuredRetriever


class TestStructuredRetrieverSecurity(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name) / "products.csv"

        self.df = pd.DataFrame([
            {
                "parent_asin": "PRODUCT_1",
                "title": "Product one",
                "main_category": "Electronics",
                "average_rating": 4.5,
                "rating_number": 100,
                "price": 100.0,
                "store": "Store A",
                "categories": "Electronics",
                "total_interactions": 10,
                "unique_users": 5,
                "average_rating_given": 4.2,
                "rating_variability": 0.5,
                "active_years": 2,
                "first_interaction": "2023",
                "latest_interaction": "2025"
            },
            {
                "parent_asin": "PRODUCT_2",
                "title": "Product two",
                "main_category": "Electronics",
                "average_rating": 3.5,
                "rating_number": 50,
                "price": 200.0,
                "store": "Store B",
                "categories": "Electronics",
                "total_interactions": 5,
                "unique_users": 3,
                "average_rating_given": 3.8,
                "rating_variability": 0.8,
                "active_years": 1,
                "first_interaction": "2024",
                "latest_interaction": "2025"
            }
        ])

        self.df.to_csv(self.dataset_path, index=False)

        self.retriever = StructuredRetriever(self.dataset_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_product_filtering(self):
        result = self.retriever.filter_products(
            min_rating=4.0,
            product_ids=["PRODUCT_1"]
        )

        self.assertEqual(result["total_matches"], 1)
        self.assertEqual(
            result["products"][0]["parent_asin"],
            "PRODUCT_1"
        )

    def test_invalid_limit_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.filter_products(limit=-1)

    def test_non_integer_limit_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.filter_products(limit=2.5)

    def test_boolean_limit_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.filter_products(limit=True)

    def test_nan_rating_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.filter_products(min_rating=float("nan"))

    def test_infinite_price_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.filter_products(max_price=float("inf"))

    def test_invalid_product_ids_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.filter_products(product_ids="PRODUCT_1")

    def test_invalid_category_paths_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.filter_products(category_paths="Electronics")

    def test_invalid_inclusive_flag_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.filter_products(
                min_rating_inclusive="true"
            )

    def test_invalid_category_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.get_products_by_category(123)

    def test_missing_dataset_rejected(self):
        with self.assertRaises(FileNotFoundError):
            StructuredRetriever(
                self.dataset_path.parent / "missing.csv"
            )

    def test_missing_required_columns_rejected(self):
        incomplete_path = self.dataset_path.parent / "incomplete.csv"

        pd.DataFrame({
            "parent_asin": ["PRODUCT_1"],
            "title": ["Product one"]
        }).to_csv(incomplete_path, index=False)

        with self.assertRaises(ValueError):
            StructuredRetriever(incomplete_path)


if __name__ == "__main__":
    unittest.main()
