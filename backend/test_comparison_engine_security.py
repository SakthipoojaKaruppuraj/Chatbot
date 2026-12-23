import unittest

from backend.llm.comparison_engine import ProductComparisonEngine


class TestComparisonEngineSecurity(unittest.TestCase):

    def setUp(self):
        self.engine = ProductComparisonEngine()

    def test_non_finite_numbers_are_rejected(self):
        products = [
            {"title": "Laptop A", "price": "NaN"},
            {"title": "Laptop B", "price": "inf"},
            {"title": "Laptop C", "price": "-inf"},
        ]

        result = self.engine.compare_products(products)

        self.assertIsNone(result["products"][0]["price"])
        self.assertIsNone(result["products"][1]["price"])
        self.assertIsNone(result["products"][2]["price"])
        self.assertIsNone(result["lowest_price"])

    def test_boolean_values_are_rejected(self):
        products = [
            {
                "title": "Laptop A",
                "price": True,
                "average_rating": False,
                "rating_number": True,
            }
        ]

        result = self.engine.compare_products(products)
        product = result["products"][0]

        self.assertIsNone(product["price"])
        self.assertIsNone(product["average_rating"])
        self.assertIsNone(product["rating_number"])

    def test_invalid_numeric_strings_are_rejected(self):
        products = [
            {
                "title": "Laptop A",
                "price": "unknown",
                "average_rating": "invalid",
                "rating_number": "many",
            }
        ]

        result = self.engine.compare_products(products)
        product = result["products"][0]

        self.assertIsNone(product["price"])
        self.assertIsNone(product["average_rating"])
        self.assertIsNone(product["rating_number"])

    def test_valid_numeric_comparisons_are_preserved(self):
        products = [
            {
                "title": "Laptop A",
                "price": "50000",
                "average_rating": "4.5",
                "rating_number": "100",
            },
            {
                "title": "Laptop B",
                "price": "40000",
                "average_rating": "4.2",
                "rating_number": "200",
            },
        ]

        result = self.engine.compare_products(products)

        self.assertEqual(result["lowest_price"][0]["title"], "Laptop B")
        self.assertEqual(result["highest_rated"][0]["title"], "Laptop A")
        self.assertEqual(result["most_rated"][0]["title"], "Laptop B")


if __name__ == "__main__":
    unittest.main()
