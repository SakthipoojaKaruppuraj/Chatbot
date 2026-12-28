
from pathlib import Path
import math

import numpy as np
import pandas as pd

from backend.numeric_utils import parse_price_value


class StructuredRetriever:

    REQUIRED_COLUMNS = {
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
    }

    def __init__(self, dataset_path=None):

        if dataset_path is None:
            project_root = Path(__file__).resolve().parents[2]
            dataset_path = project_root / "data" / "processed_products.csv"

        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.is_file():
            raise FileNotFoundError(
                f"Structured dataset not found: {self.dataset_path}"
            )

        print("\nLoading structured product dataset...")

        self.df = pd.read_csv(self.dataset_path)

        missing_columns = self.REQUIRED_COLUMNS - set(self.df.columns)

        if missing_columns:
            raise ValueError(
                "Structured dataset is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        self._asin_index = None
        self._indexed_df_id = None
        self._indexed_df_len = None
        self._build_asin_index()

        print(f"Structured dataset loaded: {len(self.df)} products")

    def _build_asin_index(self):
        asin_map = {}
        for pos, asin in enumerate(self.df["parent_asin"].astype(str)):
            asin_map.setdefault(asin, []).append(pos)
        self._asin_index = asin_map
        self._indexed_df_id = id(self.df)
        self._indexed_df_len = len(self.df)

    def _lookup_product_rows(self, product_ids):
        if (
            self._asin_index is None
            or self._indexed_df_id != id(self.df)
            or self._indexed_df_len != len(self.df)
        ):
            self._build_asin_index()

        positions = []
        seen_positions = set()
        for pid in product_ids:
            for pos in self._asin_index.get(str(pid), ()):
                if pos not in seen_positions:
                    seen_positions.add(pos)
                    positions.append(pos)

        positions.sort()
        return self.df.iloc[positions]

    @staticmethod
    def _validate_limit(limit):

        if isinstance(limit, (bool, np.bool_)) or not isinstance(
            limit, (int, np.integer)
        ):
            raise TypeError("Limit must be an integer.")

        if limit < 0:
            raise ValueError("Limit cannot be negative.")

    @staticmethod
    def _validate_numeric_filter(name, value, minimum=None, maximum=None):

        if value is None:
            return

        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a numeric value.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

        if minimum is not None and value < minimum:
            raise ValueError(f"{name} cannot be below {minimum}.")

        if maximum is not None and value > maximum:
            raise ValueError(f"{name} cannot exceed {maximum}.")

    @staticmethod
    def _validate_inclusive_flag(name, value):

        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean.")

    @staticmethod
    def _validate_string_collection(name, values):

        if values is None:
            return

        if not isinstance(values, (list, tuple, set)):
            raise TypeError(f"{name} must be a collection of strings.")

        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Every value in {name} must be a non-empty string."
                )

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

        if not isinstance(category, str):
            raise TypeError("Category must be a string.")

        if not category.strip():
            raise ValueError("Category cannot be empty.")

        self._validate_limit(limit)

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

        self._validate_limit(limit)

        self._validate_numeric_filter(
            "min_rating", min_rating, minimum=0, maximum=5
        )
        self._validate_numeric_filter(
            "max_rating", max_rating, minimum=0, maximum=5
        )
        self._validate_numeric_filter(
            "min_price", min_price, minimum=0
        )
        self._validate_numeric_filter(
            "max_price", max_price, minimum=0
        )

        self._validate_inclusive_flag(
            "min_rating_inclusive", min_rating_inclusive
        )
        self._validate_inclusive_flag(
            "max_rating_inclusive", max_rating_inclusive
        )
        self._validate_inclusive_flag(
            "min_price_inclusive", min_price_inclusive
        )
        self._validate_inclusive_flag(
            "max_price_inclusive", max_price_inclusive
        )

        self._validate_string_collection("product_ids", product_ids)
        self._validate_string_collection("category_paths", category_paths)

        if (
            min_rating is not None
            and max_rating is not None
            and min_rating > max_rating
        ):
            raise ValueError("Minimum rating cannot exceed maximum rating.")

        if (
            min_price is not None
            and max_price is not None
            and min_price > max_price
        ):
            raise ValueError("Minimum price cannot exceed maximum price.")

        filtered_df = self.df

        # Restrict results to FAISS-retrieved or previous products via O(k) index lookup.
        if product_ids is not None:

            filtered_df = self._lookup_product_rows(product_ids)

        # Restrict results to Gemini-selected exact category paths.
        if category_paths is not None:

            filtered_df = filtered_df[
                filtered_df["categories"].fillna("").astype(str).isin(
                    category_paths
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
                filtered_df["price"].map(parse_price_value),
                errors="coerce",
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
