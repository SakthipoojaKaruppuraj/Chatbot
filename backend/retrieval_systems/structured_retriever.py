
from pathlib import Path

import pandas as pd


class StructuredRetriever:

    def __init__(self, dataset_path=None):

        if dataset_path is None:
            project_root = Path(__file__).resolve().parents[2]
            dataset_path = project_root / "data" / "processed_products.csv"

        self.dataset_path = Path(dataset_path)

        print("\nLoading structured product dataset...")

        self.df = pd.read_csv(self.dataset_path)

        print(f"Structured dataset loaded: {len(self.df)} products")

    # --------------------------------------------------
    # CATEGORY AND CATALOG OPERATIONS
    # --------------------------------------------------

    def get_categories(self):

        category_counts = (
            self.df["main_category"]
            .dropna()
            .value_counts()
        )

        categories = []

        for category, count in category_counts.items():

            if str(category).strip().lower() == "unknown":
                continue

            categories.append({
                "category": category,
                "product_count": int(count)
            })

        return categories

    def get_category_summary(self):

        categories = self.get_categories()

        return {
            "total_categories": len(categories),
            "categories": categories
        }

    def get_products_by_category(self, category, limit=20):

        matching_products = self.df[
            self.df["main_category"]
            .fillna("")
            .astype(str)
            .str.lower()
            == category.strip().lower()
        ]

        products = matching_products[
            [
                "title",
                "main_category",
                "average_rating",
                "price",
                "store"
            ]
        ].head(limit)

        return products.fillna("").to_dict(orient="records")


    # --------------------------------------------------
    # STRUCTURED NUMERICAL FILTERING
    # --------------------------------------------------

    def filter_products(
        self,
        min_rating=None,
        max_rating=None,
        min_rating_inclusive=True,
        max_rating_inclusive=True,
        min_price=None,
        max_price=None,
        min_price_inclusive=True,
        max_price_inclusive=True,
        product_ids=None,
        category_paths=None,
        limit=20
    ):

        filtered_df = self.df.copy()

        # Restrict results to Gemini-selected exact category paths.
        if category_paths is not None:

            filtered_df = filtered_df[
                filtered_df["categories"].fillna("").astype(str).isin(
                    category_paths
                )
            ]

        # Restrict results to FAISS-retrieved or previous products.
        if product_ids is not None:

            product_ids = [
                str(product_id)
                for product_id in product_ids
            ]

            filtered_df = filtered_df[
                filtered_df["parent_asin"].astype(str).isin(
                    product_ids
                )
            ]

        # Rating filtering.
        if min_rating is not None or max_rating is not None:

            ratings = pd.to_numeric(
                filtered_df["average_rating"],
                errors="coerce"
            )

            rating_mask = pd.Series(
                True,
                index=filtered_df.index
            )

            if min_rating is not None:

                if min_rating_inclusive:
                    rating_mask &= ratings >= min_rating
                else:
                    rating_mask &= ratings > min_rating

            if max_rating is not None:

                if max_rating_inclusive:
                    rating_mask &= ratings <= max_rating
                else:
                    rating_mask &= ratings < max_rating

            filtered_df = filtered_df[rating_mask]

        # Price filtering.
        if min_price is not None or max_price is not None:

            numeric_prices = pd.to_numeric(
                filtered_df["price"],
                errors="coerce"
            )

            price_mask = pd.Series(
                True,
                index=filtered_df.index
            )

            if min_price is not None:

                if min_price_inclusive:
                    price_mask &= numeric_prices >= min_price
                else:
                    price_mask &= numeric_prices > min_price

            if max_price is not None:

                if max_price_inclusive:
                    price_mask &= numeric_prices <= max_price
                else:
                    price_mask &= numeric_prices < max_price

            filtered_df = filtered_df[price_mask]

        # Select product details.
        result_columns = [
            "parent_asin",
            "title",
            "main_category",
            "average_rating",
            "rating_number",
            "price",
            "store",
            "categories",
            "total_interactions",
            "unique_users",
            "average_rating_given",
            "rating_variability",
            "active_years",
            "first_interaction",
            "latest_interaction"
        ]

        selected_products = filtered_df[
            result_columns
        ].head(limit)

        return {
            "total_matches": len(filtered_df),
            "returned_count": len(selected_products),
            "products": selected_products.fillna("").to_dict(
                orient="records"
            )
        }
