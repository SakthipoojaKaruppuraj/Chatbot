
from pathlib import Path
import re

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

    @staticmethod
    def _keyword_variants(word):

        word = word.lower().strip()
        variants = {word}

        if len(word) > 3 and word.endswith("ies"):
            variants.add(word[:-3] + "y")

        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            variants.add(word[:-1])

        else:
            variants.add(word + "s")

        return variants

    @staticmethod
    def _is_compatibility_mention(title, match_start):

        preceding_text = title[:match_start].lower()

        compatibility_patterns = [
            r"\bfor\s+(?:the\s+)?$",
            r"\bcompatible\s+with\s+(?:the\s+)?$",
            r"\bworks?\s+with\s+(?:the\s+)?$",
            r"\bdesigned\s+for\s+(?:the\s+)?$",
            r"\bmade\s+for\s+(?:the\s+)?$",
            r"\bfits?\s+(?:the\s+)?$",
            r"\bfit\s+for\s+(?:the\s+)?$",
            r"\bsupports?\s+(?:the\s+)?$",
            r"\busable\s+with\s+(?:the\s+)?$"
        ]

        return any(
            re.search(pattern, preceding_text)
            for pattern in compatibility_patterns
        )

    def _keyword_filter(self, dataframe, keyword):

        if not keyword:
            return dataframe

        words = re.findall(r"\b\w+\b", keyword.lower())

        if not words:
            return dataframe

        titles = dataframe["title"].fillna("").str.lower()

        matching_mask = pd.Series(True, index=dataframe.index)

        for word in words:

            variants = self._keyword_variants(word)

            pattern = (
                r"\b(?:"
                + "|".join(re.escape(v) for v in variants)
                + r")\b"
            )

            matching_mask &= titles.str.contains(
                pattern,
                regex=True,
                na=False
            )

        matched_df = dataframe[matching_mask].copy()

        if matched_df.empty:
            return matched_df

        phrase_parts = []

        for word in words:

            variants = self._keyword_variants(word)

            phrase_parts.append(
                r"(?:"
                + "|".join(re.escape(v) for v in variants)
                + r")"
            )

        phrase_pattern = r"\b" + r"\s+".join(phrase_parts) + r"\b"

        direct_matches = []
        relevance_scores = []

        for title in matched_df["title"].fillna("").str.lower():

            occurrences = list(re.finditer(phrase_pattern, title))

            if not occurrences:
                direct_matches.append(False)
                relevance_scores.append(0)
                continue

            direct_occurrences = [
                match for match in occurrences
                if not self._is_compatibility_mention(
                    title,
                    match.start()
                )
            ]

            if direct_occurrences:

                direct_matches.append(True)

                earliest_position = min(
                    match.start() for match in direct_occurrences
                )

                relevance_scores.append(1 / (1 + earliest_position))

            else:
                direct_matches.append(False)
                relevance_scores.append(0)

        matched_df["_direct_match"] = direct_matches
        matched_df["_relevance_score"] = relevance_scores

        matched_df = matched_df[matched_df["_direct_match"]]

        matched_df = matched_df.sort_values(
            by="_relevance_score",
            ascending=False
        )

        return matched_df.drop(
            columns=["_direct_match", "_relevance_score"]
        )

    @staticmethod
    def _extract_capacity(title, attribute):

        text = str(title).lower()

        if attribute == "ram":

            patterns = [
                r"(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:of\s*)?(?:ddr\d*\s*)?(?:ram|memory)\b",
                r"\b(?:ram|memory)\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*(gb|tb)\b"
            ]

        else:

            patterns = [
                r"(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:of\s*)?(?:internal\s*)?(?:storage|ssd|hdd)\b",
                r"\b(?:storage|ssd|hdd)\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*(gb|tb)\b"
            ]

        values = []

        for pattern in patterns:

            matches = re.findall(pattern, text)

            for number, unit in matches:

                value = float(number)

                if unit.lower() == "tb":
                    value *= 1024

                values.append(value)

        return list(set(values))

    def _product_type_filter(self, dataframe, product_type):

        if not product_type:
            return dataframe

        product_type = product_type.lower().strip()

        titles = dataframe["title"].fillna("").str.lower()

        if product_type in {"laptop", "notebook"}:

            actual_product_mask = titles.str.contains(
                r"\b(?:laptops?|notebooks?)\b",
                regex=True,
                na=False
            )

            
            accessory_patterns = [
                # Bags and protection
                r"\blaptop\s+bags?\b",
                r"\blaptop\s+backpacks?\b",
                r"\blaptop\s+sleeves?\b",
                r"\blaptop\s+cases?\b",
                r"\bcomputer\s+bags?\b",
                r"\bcarrying\s+cases?\b",
                r"\bprotective\s+cases?\b",
                r"\bbriefcases?\b",

                # Stands and desk accessories
                r"\blaptop\s+stands?\b",
                r"\blaptop\s+holders?\b",
                r"\blaptop\s+tables?\b",
                r"\blaptop\s+desk\b",
                r"\blaptop\s+risers?\b",
                r"\blaptop\s+cooling\s+pads?\b",
                r"\bcooling\s+stands?\b",

                # Power accessories
                r"\bchargers?\b",
                r"\bac\s+adapters?\b",
                r"\bpower\s+adapters?\b",
                r"\bpower\s+suppl(?:y|ies)\b",
                r"\blaptop\s+batter(?:y|ies)\b",

                # Connectivity
                r"\bcables?\b",
                r"\bconverters?\b",
                r"\bdocking\s+stations?\b",
                r"\busb\s+ hubs?\b",
                r"\badapters?\b",

                # Repair and maintenance
                r"\bscrew(?:driver)?s?\b",
                r"\brepair\s+kits?\b",
                r"\blaptop\s+skins?\b",
                r"\bkeyboard\s+covers?\b",
                r"\blaptop\s+cleaners?\b",

                # External devices and accessories
                r"\bwebcams?\b",
                r"\bheadphones?\b",
                r"\bearphones?\b",
                r"\bmicrophones?\b",
                r"\bprojectors?\b",
                r"\bstickers?\b",
                r"\bring\s+lights?\b",
                
                # Standalone storage devices
                r"\bexternal\s+(?:solid\s+state\s+)?drives?\b",
                r"\binternal\s+solid\s+state\s+drives?\b",
                r"\bsolid\s+state\s+drives?\b"
            ]


            accessory_mask = pd.Series(
                False,
                index=dataframe.index
            )

            for pattern in accessory_patterns:

                accessory_mask |= titles.str.contains(
                    pattern,
                    regex=True,
                    na=False
                )

            return dataframe[
                actual_product_mask & ~accessory_mask
            ]

        if product_type in {"smartphone", "phone"}:

            return dataframe[
                titles.str.contains(
                    r"\b(?:smartphones?|mobile phones?)\b",
                    regex=True,
                    na=False
                )
            ]

        if product_type == "tablet":

            return dataframe[
                titles.str.contains(
                    r"\btablets?\b",
                    regex=True,
                    na=False
                )
            ]

        if product_type == "speaker":

            return dataframe[
                titles.str.contains(
                    r"\bspeakers?\b",
                    regex=True,
                    na=False
                )
            ]

        return dataframe

    
    @staticmethod
    def _apply_capacity_filter(
        dataframe,
        attribute,
        minimum=None,
        maximum=None,
        min_inclusive=True,
        max_inclusive=True
    ):

        if minimum is None and maximum is None:
            return dataframe

        def matches(title):

            values = StructuredRetriever._extract_capacity(
                title,
                attribute
            )

            if not values:
                return False

            return any(
                (
                    minimum is None
                    or (
                        value >= minimum
                        if min_inclusive
                        else value > minimum
                    )
                )
                and (
                    maximum is None
                    or (
                        value <= maximum
                        if max_inclusive
                        else value < maximum
                )
            )
            for value in values
        )

        mask = dataframe["title"].apply(matches)

        return dataframe[mask]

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
            self.df["main_category"].str.lower()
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

    def get_product_catalog(self, limit=20, offset=0):

        products = self.df[
            ["title", "main_category"]
        ].drop_duplicates(subset=["title"])

        total_products = len(products)

        selected_products = products.iloc[offset:offset + limit]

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
        product_type=None,
        min_ram_gb=None,
        max_ram_gb=None,
        min_storage_gb=None,
        max_storage_gb=None,
        min_ram_inclusive=True,
        max_ram_inclusive=True,
        min_storage_inclusive=True,
        max_storage_inclusive=True,
        product_ids=None,
        limit=20
    ):

        filtered_df = self.df.copy()

        # Restrict to previously retrieved products.
        if product_ids is not None:

            filtered_df = filtered_df[
                filtered_df["parent_asin"].astype(str).isin(
                    [str(product_id) for product_id in product_ids]
                )
            ]

        # Keyword filtering.
        if keyword:

            filtered_df = self._keyword_filter(
                filtered_df,
                keyword
            )

        # Actual product type filtering.
        if product_type:

            filtered_df = self._product_type_filter(
                filtered_df,
                product_type
            )

        # RAM filtering.
        filtered_df = self._apply_capacity_filter(
            filtered_df,
            attribute="ram",
            minimum=min_ram_gb,
            maximum=max_ram_gb,
            min_inclusive=min_ram_inclusive,
            max_inclusive=max_ram_inclusive
        )

        # Storage filtering.
        filtered_df = self._apply_capacity_filter(
            filtered_df,
            attribute="storage",
            minimum=min_storage_gb,
            maximum=max_storage_gb,
            min_inclusive=min_storage_inclusive,
            max_inclusive=max_storage_inclusive
        )

        # Category filtering.
        if category:

            filtered_df = filtered_df[
                filtered_df["main_category"].str.contains(
                    re.escape(category),
                    case=False,
                    na=False,
                    regex=True
                )
            ]

        # Brand/store filtering.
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

        # Rating filtering.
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
                price_mask &= numeric_prices >= min_price

            if max_price is not None:
                price_mask &= numeric_prices <= max_price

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
