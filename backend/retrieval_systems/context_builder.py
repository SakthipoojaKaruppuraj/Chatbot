import math


class ContextBuilder:

    IMPORTANT_FIELDS = [
        "title",
        "parent_asin",
        "main_category",
        "categories",
        "store",
        "brand",
        "average_rating",
        "rating_number",
        "price",
        "total_interactions",
        "unique_users",
        "average_rating_given",
        "rating_variability",
        "active_years",
        "first_interaction",
        "latest_interaction",
    ]

    SPEC_KEYWORDS = [
        "storage", "capacity", "memory", "ram", "rom",
        "battery", "playtime", "weight", "dimension",
        "screen", "display", "resolution", "connectivity",
        "bluetooth", "power", "watt", "voltage",
        "processor", "cpu", "gpu", "size", "material",
        "color", "compatibility",
    ]

    def _get_product_data(self, product):
        if not isinstance(product, dict):
            raise TypeError("Each product must be a dictionary.")

        metadata = product.get("metadata")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Product metadata must be a dictionary.")

        return {**(metadata or {}), **product}

    def _format_value(self, value):
        if value is None or value == "":
            return "Not available"

        if isinstance(value, (dict, list)):
            return str(value)

        return str(value)

    def _get_similarity_scores(self, search_results):
        scores = {}

        if search_results is None:
            return scores

        if not isinstance(search_results, (list, tuple)):
            raise TypeError("Search results must be a list or tuple.")

        for result in search_results:
            if not isinstance(result, dict):
                raise TypeError("Each search result must be a dictionary.")

            metadata = result.get("metadata")

            if metadata is not None and not isinstance(metadata, dict):
                raise TypeError(
                    "Search result metadata must be a dictionary."
                )

            product_id = (
                result.get("parent_asin")
                or result.get("product_id")
                or (metadata or {}).get("parent_asin")
            )

            score = result.get("similarity_score")

            if score is not None:
                if isinstance(score, bool) or not isinstance(
                    score, (int, float)
                ):
                    raise TypeError(
                        "Similarity score must be numeric."
                    )

                if not math.isfinite(score):
                    raise ValueError(
                        "Similarity score must be finite."
                    )

            if product_id is not None and score is not None:
                scores[str(product_id)] = score

        return scores

    def _get_specifications(self, data):
        specifications = {}

        for key, value in data.items():
            if not isinstance(key, str):
                continue

            if value is None or value == "":
                continue

            normalized_key = key.lower().replace("_", " ")

            if any(
                keyword in normalized_key
                for keyword in self.SPEC_KEYWORDS
            ):
                specifications[key] = value

        return specifications

    def build_context(self, products, search_results=None):

        if not isinstance(products, (list, tuple)):
            raise TypeError("Products must be a list or tuple.")

        if not products:
            return "No relevant products were found."

        similarity_scores = self._get_similarity_scores(
            search_results
        )

        context = []

        for rank, product in enumerate(products, start=1):

            data = self._get_product_data(product)

            product_id = data.get("parent_asin")

            similarity_score = similarity_scores.get(
                str(product_id),
                "Not available"
            )

            if similarity_score == "Not available":
                results = search_results or []

                if rank <= len(results):
                    similarity_score = results[rank - 1].get(
                        "similarity_score",
                        "Not available"
                    )

            product_context = [
                f"Product {rank}",
                f"Product Name: {self._format_value(data.get('title'))}",
                f"Product ID: {self._format_value(product_id)}",
                f"Similarity Score: {self._format_value(similarity_score)}",
            ]

            for field in self.IMPORTANT_FIELDS:
                if field in {"title", "parent_asin"}:
                    continue

                product_context.append(
                    f"{field.replace('_', ' ').title()}: "
                    f"{self._format_value(data.get(field))}"
                )

            specifications = self._get_specifications(data)

            if specifications:
                product_context.append("Product Specifications:")

                for key, value in specifications.items():
                    product_context.append(
                        f"- {key.replace('_', ' ').title()}: "
                        f"{self._format_value(value)}"
                    )

            context.append("\n".join(product_context))

        return "\n\n".join(context)
