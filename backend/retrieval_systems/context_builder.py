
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
        metadata = product.get("metadata") or {}
        return {**metadata, **product}

    def _format_value(self, value):
        if value is None or value == "":
            return "Not available"

        if isinstance(value, (dict, list)):
            return str(value)

        return str(value)

    def _get_similarity_scores(self, search_results):
        scores = {}

        for result in search_results or []:
            metadata = result.get("metadata") or {}
            product_id = (
                result.get("parent_asin")
                or result.get("product_id")
                or metadata.get("parent_asin")
            )

            score = result.get("similarity_score")

            if product_id is not None and score is not None:
                scores[str(product_id)] = score

        return scores

    def _get_specifications(self, data):
        specifications = {}

        for key, value in data.items():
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

        if not products:
            return "No relevant products were found."

        context = []

        similarity_scores = self._get_similarity_scores(
            search_results
        )

        for rank, product in enumerate(products, start=1):

            data = self._get_product_data(product)

            product_id = data.get("parent_asin")

            # Prefer matching by product ID.
            # Fall back to retrieval order when no ID match exists.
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
