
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
            "min_price": None,
            "max_price": None
        }

        # Extract product keyword
        keyword_query = re.sub(
            r"\b(show|find|search|suggest|recommend|give me|list)\b",
            "",
            query
        )

        keyword_query = re.sub(
            r"\b(under|below|less than|up to|within|above|over|more than|greater than|between|rated|rating|at least|at most|minimum|maximum)\b.*",
            "",
            keyword_query
        )

        keyword_query = keyword_query.strip()

        if keyword_query and keyword_query != "products":
            filters["keyword"] = keyword_query

        # Extract price range
        price_range = re.search(
            r"\bbetween\s+\$?(\d+(?:\.\d+)?)\s+and\s+\$?(\d+(?:\.\d+)?)",
            query
        )

        if price_range:
            filters["min_price"] = float(price_range.group(1))
            filters["max_price"] = float(price_range.group(2))

        else:
            # Extract maximum price
            max_price = re.search(
                r"(?<!rated )(?<!rating )\b(?:under|below|less than|up to|within)\s+\$?(\d+(?:\.\d+)?)",
                query
            )

            if max_price:
                filters["max_price"] = float(max_price.group(1))

            # Extract minimum price
            min_price = re.search(
                r"(?<!rated )(?<!rating )\b(?:price\s+)?(?:above|over|more than|greater than)\s+\$?(\d+(?:\.\d+)?)",
                query
            )

            if min_price:
                # Avoid interpreting rating constraints as price.
                prefix = query[:min_price.start()]

                if not re.search(r"\b(?:rated|rating)\s*$", prefix):
                    filters["min_price"] = float(min_price.group(1))

        # Extract minimum rating
        min_rating = re.search(
            r"\b(?:rated|rating)\s+(?:above|over|at least|minimum of)\s+(\d+(?:\.\d+)?)",
            query
        )

        if min_rating:
            filters["min_rating"] = float(min_rating.group(1))

        # Extract maximum rating
        max_rating = re.search(
            r"\b(?:rated|rating)\s+(?:below|under|at most|maximum of)\s+(\d+(?:\.\d+)?)",
            query
        )

        if max_rating:
            filters["max_rating"] = float(max_rating.group(1))

        return filters
