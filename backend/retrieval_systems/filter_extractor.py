
import re


class FilterExtractor:

    def extract_filters(self, query):

        query = query.lower().strip()

        filters = {
            "keyword": None,
            "category": None,
            "brand": None,
            "min_rating": None,
            "max_rating": None,
            "min_rating_inclusive": True,
            "max_rating_inclusive": True,
            "min_price": None,
            "max_price": None
        }

        # Extract category
        categories = [
            "all electronics",
            "computers",
            "camera & photo",
            "cell phones & accessories",
            "home audio & theater",
            "industrial & scientific",
            "car electronics",
            "tools & home improvement",
            "office products",
            "amazon devices",
            "amazon home",
            "amazon fashion",
            "sports & outdoors",
            "automotive"
        ]

        for category in categories:
            if category in query:
                filters["category"] = category
                break

        # Extract brand
        brands = [
            "apple", "samsung", "sony", "asus", "acer",
            "dell", "hp", "lenovo", "logitech", "bose",
            "jbl", "canon", "nikon", "lg", "microsoft",
            "google", "netgear", "corsair", "razer",
            "anker", "xiaomi", "motorola", "oneplus",
            "realme", "oppo", "vivo", "philips",
            "panasonic", "toshiba", "kingston", "sandisk"
        ]

        for brand in brands:
            if re.search(r"\b" + re.escape(brand) + r"\b", query):
                filters["brand"] = brand
                break

        # Extract price range
        price_range = re.search(
            r"\bbetween\s+\$?(\d+(?:\.\d+)?)\s+and\s+\$?(\d+(?:\.\d+)?)",
            query
        )

        if price_range:
            filters["min_price"] = float(price_range.group(1))
            filters["max_price"] = float(price_range.group(2))

        else:
            max_price = re.search(
                r"(?<!rated )(?<!rating )\b(?:under|below|less than|up to|within)\s+\$?(\d+(?:\.\d+)?)",
                query
            )

            if max_price:
                filters["max_price"] = float(max_price.group(1))

            min_price = re.search(
                r"(?<!rated )(?<!rating )\b(?:price\s+)?(?:above|over|more than|greater than)\s+\$?(\d+(?:\.\d+)?)",
                query
            )

            if min_price:
                prefix = query[:min_price.start()]

                if not re.search(r"\b(?:rated|rating)\s*$", prefix):
                    filters["min_price"] = float(min_price.group(1))

        # Extract minimum rating
        min_rating = re.search(
            r"\b(?:rated|rating)\s+(above|over|at least|minimum of)\s+(\d+(?:\.\d+)?)",
            query
        )

        if min_rating:
            filters["min_rating"] = float(min_rating.group(2))
            filters["min_rating_inclusive"] = (
                min_rating.group(1) in ["at least", "minimum of"]
            )

        # Extract maximum rating
        max_rating = re.search(
            r"\b(?:rated|rating)\s+(below|under|at most|maximum of)\s+(\d+(?:\.\d+)?)",
            query
        )

        if max_rating:
            filters["max_rating"] = float(max_rating.group(2))
            filters["max_rating_inclusive"] = (
                max_rating.group(1) in ["at most", "maximum of"]
            )

        # Extract product keyword
        keyword_query = query

        # Remove command words
        keyword_query = re.sub(
            r"\b(show|find|search|suggest|recommend|give me|list)\b",
            "",
            keyword_query
        )

        # Remove rating conditions
        keyword_query = re.sub(
            r"\b(?:rated|rating)\s+"
            r"(?:above|over|below|under|at least|at most|"
            r"minimum of|maximum of)\s+\d+(?:\.\d+)?",
            "",
            keyword_query
        )

        # Remove price conditions
        keyword_query = re.sub(
            r"\bbetween\s+\$?\d+(?:\.\d+)?\s+and\s+\$?\d+(?:\.\d+)?",
            "",
            keyword_query
        )

        keyword_query = re.sub(
            r"\b(?:under|below|less than|up to|within|"
            r"above|over|more than|greater than)\s+\$?\d+(?:\.\d+)?",
            "",
            keyword_query
        )

        # Remove generic and conversational words
        keyword_query = re.sub(
            r"\b(products?|in|from|category|of|the|only|and|"
            r"those|these|them|ones|same|rated|rating)\b",
            "",
            keyword_query
        )

        # Remove detected category
        if filters["category"]:
            keyword_query = re.sub(
                re.escape(filters["category"]),
                "",
                keyword_query
            )

        # Remove detected brand
        if filters["brand"]:
            keyword_query = re.sub(
                r"\b" + re.escape(filters["brand"]) + r"\b",
                "",
                keyword_query
            )

        keyword_query = re.sub(r"\s+", " ", keyword_query).strip()

        if keyword_query:
            filters["keyword"] = keyword_query

        return filters
