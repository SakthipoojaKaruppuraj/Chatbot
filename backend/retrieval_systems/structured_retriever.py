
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

        print(
            f"Structured dataset loaded: {len(self.df)} products"
        )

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

        total_categories = len(categories)

        result = {
            "total_categories": total_categories,
            "categories": categories
        }

        return result

    
    def get_products_by_category(self, category, limit=20):

        matching_products = self.df[
            self.df["main_category"].str.lower()
            == category.strip().lower()
        ]

        products = matching_products[
            ["title", "main_category", "average_rating", "price", "store"]
        ].head(limit)

        return products.fillna("").to_dict(orient="records")

    def get_product_catalog(self, limit=20, offset=0):

        products = self.df[
            ["title", "main_category"]
        ].drop_duplicates(subset=["title"])

        total_products = len(products)

        selected_products = products.iloc[
            offset:offset + limit
        ]

        return {
            "total_products": total_products,
            "limit": limit,
            "offset": offset,
            "products": selected_products.fillna("").to_dict(
                orient="records"
            )
        }
    

    def filter_products(
        self,
        category=None,
        keyword = None,
        brand=None,
        min_rating=None,
        max_rating=None,
        min_price=None,
        max_price=None,
        limit=20
    ):

        filtered_df = self.df.copy()

        if keyword:
            filtered_df = filtered_df[
                filtered_df["title"].str.contains(
                    keyword, case=False, na=False, regex=False
                )
            ]

            # Remove irrelevant accessories for speaker searches
        if "speaker" in keyword.lower():

            excluded_terms = [
                "mount",
                "holder",
                "strap",
                "accessory",
                "flash drive",
                "otg disk",
                "usb drive",
                "usb disk",
                "adapter",
                "bracket"
            ]

            for term in excluded_terms:
                filtered_df = filtered_df[
                    ~filtered_df["title"].str.contains(
                        term, case=False, na=False, regex=False
                    )
                ]

        # Category filter
        if category:
            filtered_df = filtered_df[
                filtered_df["main_category"]
                .str.contains(category, case=False, na=False)
            ]

        # Brand filter
        if brand:
            filtered_df = filtered_df[
                filtered_df["store"]
                .str.contains(brand, case=False, na=False)
            ]

        # Rating filters
        if min_rating is not None:
            filtered_df = filtered_df[
                pd.to_numeric(
                    filtered_df["average_rating"],
                    errors="coerce"
                ) >= min_rating
            ]

        if max_rating is not None:
            filtered_df = filtered_df[
                pd.to_numeric(
                    filtered_df["average_rating"],
                    errors="coerce"
                ) <= max_rating
            ]

        # Price filters
        numeric_prices = pd.to_numeric(
            filtered_df["price"],
            errors="coerce"
        )

        if min_price is not None:
            filtered_df = filtered_df[
                numeric_prices >= min_price
            ]

        if max_price is not None:
            filtered_df = filtered_df[
                numeric_prices <= max_price
            ]

        selected_products = filtered_df[
            [
                "title",
                "main_category",
                "average_rating",
                "price",
                "store"
            ]
        ].head(limit)

        return {
            "total_matches": len(filtered_df),
            "returned_count": len(selected_products),
            "products": selected_products.fillna("").to_dict(
                orient="records"
            )
        }


