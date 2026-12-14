
from pathlib import Path

import pandas as pd
import re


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
        keyword=None,
        brand=None,
        min_rating=None,
        max_rating=None,
        min_rating_inclusive=True,
        max_rating_inclusive=True,
        min_price=None,
        max_price=None,
        product_ids=None,
        limit=20
    ):

        filtered_df = self.df.copy()

        # Restrict filtering to previously retrieved products when provided
        if product_ids is not None:
            filtered_df = filtered_df[
                filtered_df["parent_asin"].isin(product_ids)
            ]

        # Keyword filter
        if keyword:
            keyword_lower = keyword.lower().strip()

            # Normalize common plural product keywords
            if keyword_lower.endswith("ies"):
                keyword_lower = keyword_lower[:-3] + "y"
            elif keyword_lower.endswith("s") and not keyword_lower.endswith("ss"):
                keyword_lower = keyword_lower[:-1]

            filtered_df = filtered_df[
                filtered_df["title"].str.contains(
                    keyword_lower,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

            # Improve laptop search relevance
            if "laptop" in keyword_lower:

                titles = filtered_df["title"].fillna("")

                laptop_pattern = (
                    r"\b(?:laptop|notebook|chromebook|macbook|"
                    r"thinkpad|ideapad|vivobook|pavilion|inspiron)\b"
                )

                hardware_pattern = (
                    r"\b(?:i[3579]|ryzen|gb ram|gb ddr|ssd|"
                    r"windows 10|windows 11|chrome os)\b"
                )

                excluded_pattern = (
                    r"\b(?:adapter|backpack|bag|sleeve|case|cover|"
                    r"charger|cooling pad|stand|dock|hub|cable|"
                    r"keyboard|mouse|headphones|speaker|battery|"
                    r"screen protector|screen filter|webcam|sticker|"
                    r"cleaner|flash drive|dvd drive|screwdriver|"
                    r"surge protector|power strip|wifi|wireless adapter|"
                    r"hard drive|privacy filter|replacement screen|"
                    r"anti dust plug|stylus|monitor|desktop|tower)\b"
                )

                actual_laptop = titles.str.contains(
                    laptop_pattern,
                    case=False,
                    regex=True,
                    na=False
                )

                has_hardware = titles.str.contains(
                    hardware_pattern,
                    case=False,
                    regex=True,
                    na=False
                )

                is_accessory = titles.str.contains(
                    excluded_pattern,
                    case=False,
                    regex=True,
                    na=False
                )

                filtered_df = filtered_df[
                    actual_laptop & has_hardware & ~is_accessory
                ]

            # Exclude irrelevant speaker accessories
            if "speaker" in keyword_lower:

                excluded_terms = [
                    "mount", "holder", "strap", "accessory",
                    "flash drive", "otg disk", "usb drive",
                    "usb disk", "adapter", "bracket"
                ]

                for term in excluded_terms:
                    filtered_df = filtered_df[
                        ~filtered_df["title"].str.contains(
                            term,
                            case=False,
                            na=False,
                            regex=False
                        )
                    ]

        # Category filter
        if category:
            filtered_df = filtered_df[
                filtered_df["main_category"].str.contains(
                    category,
                    case=False,
                    na=False
                )
            ]

        # Brand filter: check both product title and store
        if brand:
            brand_pattern = re.escape(brand)

            brand_in_title = filtered_df["title"].str.contains(
                brand_pattern,
                case=False,
                na=False,
                regex=True
            )

            brand_in_store = filtered_df["store"].str.contains(
                brand_pattern,
                case=False,
                na=False,
                regex=True
            )

            filtered_df = filtered_df[
                brand_in_title | brand_in_store
            ]

        # Rating filters
        ratings = pd.to_numeric(
            filtered_df["average_rating"],
            errors="coerce"
        )

        if min_rating is not None:
            if min_rating_inclusive:
                filtered_df = filtered_df[ratings >= min_rating]
            else:
                filtered_df = filtered_df[ratings > min_rating]

        if max_rating is not None:
            if max_rating_inclusive:
                filtered_df = filtered_df[ratings <= max_rating]
            else:
                filtered_df = filtered_df[ratings < max_rating]

        # Price filters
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
                price_mask &= numeric_prices >= min_price

            if max_price is not None:
                price_mask &= numeric_prices <= max_price

            filtered_df = filtered_df[price_mask]

        # Prepare results
        selected_products = filtered_df[
            [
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
        ].head(limit)

        return {
            "total_matches": len(filtered_df),
            "returned_count": len(selected_products),
            "products": selected_products.fillna("").to_dict(
                orient="records"
            )
        }


