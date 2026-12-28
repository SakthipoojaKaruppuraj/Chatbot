import math

from backend.numeric_utils import parse_price_value


class ProductComparisonEngine:
    """
    Calculates objective product comparison metrics
    using retrieved product metadata.
    """

    def compare_products(self, products):

        if not products:
            return {
                "total_products": 0,
                "message": "No products available for comparison."
            }

        normalized_products = []

        for product in products:

            metadata = product.get("metadata") or {}
            data = {**metadata, **product}

            def to_number(value):
                if isinstance(value, bool) or value is None:
                    return None

                if isinstance(value, str) and not value.strip():
                    return None

                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    return None

                if not math.isfinite(number):
                    return None

                return number

            normalized_products.append({
                "title": data.get("title", "Unknown"),
                "parent_asin": data.get("parent_asin", "Unknown"),
                "price": parse_price_value(data.get("price")),
                "average_rating": to_number(
                    data.get("average_rating")
                ),
                "rating_number": to_number(
                    data.get("rating_number")
                ),
                "store": data.get("store", "Unknown"),
                "main_category": data.get(
                    "main_category", "Unknown"
                )
            })

        valid_ratings = [
            p for p in normalized_products
            if p["average_rating"] is not None
        ]

        valid_prices = [
            p for p in normalized_products
            if p["price"] is not None
        ]

        valid_rating_counts = [
            p for p in normalized_products
            if p["rating_number"] is not None
        ]

        highest_rated = None
        lowest_price = None
        most_rated = None

        if valid_ratings:
            highest_value = max(
                p["average_rating"] for p in valid_ratings
            )

            highest_rated = [
                p for p in valid_ratings
                if p["average_rating"] == highest_value
            ]

        if valid_prices:
            lowest_value = min(
                p["price"] for p in valid_prices
            )

            lowest_price = [
                p for p in valid_prices
                if p["price"] == lowest_value
            ]

        if valid_rating_counts:
            highest_count = max(
                p["rating_number"]
                for p in valid_rating_counts
            )

            most_rated = [
                p for p in valid_rating_counts
                if p["rating_number"] == highest_count
            ]

        return {
            "total_products": len(normalized_products),
            "products": normalized_products,
            "highest_rated": highest_rated,
            "lowest_price": lowest_price,
            "most_rated": most_rated,
            "price_range": {
                "minimum": min(
                    (p["price"] for p in valid_prices),
                    default=None
                ),
                "maximum": max(
                    (p["price"] for p in valid_prices),
                    default=None
                )
            }
        }
