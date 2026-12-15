
import json
import re

from backend.llm.llm_client import generate_response


class ConversationalQueryRewriter:

    INTENT_TYPES = {
        "PRODUCT_SEARCH",
        "CATEGORY_LIST",
        "CATALOG_REQUEST",
        "PRODUCT_DETAILS",
        "PRODUCT_COMPARISON",
        "FILTER_SEARCH",
        "FOLLOW_UP",
        "CONFIRMATION"
    }

    SCOPE_TYPES = {
        "IN_SCOPE",
        "OUT_OF_SCOPE",
        "AMBIGUOUS"
    }

    FOLLOW_UP_TYPES = {
        "PRODUCT_DETAILS",
        "PRODUCT_COMPARISON",
        "FOLLOW_UP",
        "CONFIRMATION"
    }

    FILTER_FIELDS = {
        "category",
        "keyword",
        "brand",
        "min_rating",
        "max_rating",
        "min_rating_inclusive",
        "max_rating_inclusive",
        "min_price",
        "max_price"
    }

    def analyze_query(self, user_query, conversation_history):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        query = user_query.strip()

        prompt = f"""
You are the intent understanding engine for SAGO,
an AI-powered product intelligence chatbot.

Understand the user's latest message using the conversation history.

First, classify the query scope.

IN_SCOPE:
The query relates to product discovery, product search,
product details, product comparisons, product filtering,
product categories, product recommendations, or the available
product dataset.

OUT_OF_SCOPE:
The query is unrelated to product intelligence.
Examples: general knowledge, coding questions, weather,
politics, entertainment, mathematics, etc.

AMBIGUOUS:
The query is unclear, lacks sufficient context, or cannot
be confidently identified as product-related.

Important:
- A product-related question that cannot be answered using
  available dataset information is still IN_SCOPE.
- Use conversation history to understand follow-up queries.
- Do not classify a product-related query as OUT_OF_SCOPE
  merely because the requested information may be unavailable.

Classify the message into exactly ONE intent:

PRODUCT_SEARCH:
The user wants product recommendations or a general product search.

CATEGORY_LIST:
The user wants to know which product categories are available.

CATALOG_REQUEST:
The user wants to see the available products or product catalogue.

PRODUCT_DETAILS:
The user wants details or specifications about a particular product.

PRODUCT_COMPARISON:
The user wants to compare two or more products.

FILTER_SEARCH:
The user wants products selected using product attributes or constraints,
such as product type, category, brand, price or rating.

FOLLOW_UP:
The user continues a previous product discussion without starting
a new independent search.

CONFIRMATION:
The user confirms or rejects an offer or question from the assistant.

Extract the search filters from the user's meaning.

FILTER EXTRACTION RULES:

1. category: Product category, if explicitly identifiable.
2. keyword: Product type or search term, such as laptop or speaker.
3. brand: Brand name, if identifiable.
4. min_rating: Lower rating boundary, if requested.
5. max_rating: Upper rating boundary, if requested.
6. min_rating_inclusive: true if the lower rating boundary includes
   the specified value; false if it must be strictly greater.
7. max_rating_inclusive: true if the upper rating boundary includes
   the specified value; false if it must be strictly lower.
8. min_price: Minimum price, if requested.
9. max_price: Maximum price, if requested.
10. Use null for filters that are not specified.
11. Use numeric values for ratings and prices, without currency symbols.
12. Do not invent filters or product attributes.
13. Set uses_previous_products to true when the latest message
    refers to products already returned in the conversation.

14. The following expressions indicate previous-product references
    when previous products exist:
    - those
    - these
    - those products
    - these products
    - only those
    - among them
    - from these
    - from those
    - the first one
    - the second one
    - the cheaper one
    - the highest-rated one

15. When the user says "only those", "filter those",
    "compare those", or similar expressions, set
    uses_previous_products to true.

16. Set uses_previous_products to false when the user explicitly
    requests all products, more products from the dataset,
    or a new independent search.

17. When the user adds a filter without referring to previous
    products, retain relevant filters from the conversation
    but search the full dataset.

18. If the user specifies a category, brand, product type, price,
    rating, or another product constraint, classify the request
    as FILTER_SEARCH, even if they use words such as "show",
    "list", "display", or "find".

19. A request to list or display products from a specific category
    is FILTER_SEARCH, not CATALOG_REQUEST.

20. A request to list categories is CATEGORY_LIST.

21. A request for recommendations without explicit constraints
    is PRODUCT_SEARCH.

22. For FILTER_SEARCH, extract all explicitly requested filters.
    Do not leave a specified category, brand, rating, or price empty.

23. Preserve the user's actual meaning in search_query.

Return ONLY valid JSON in this exact structure:

{{
    "scope_status": "IN_SCOPE | OUT_OF_SCOPE | AMBIGUOUS",
    "intent_type": "ONE_ALLOWED_INTENT",
    "search_query": "Standalone rewritten query",
    "uses_previous_products": false,
    "filters": {{
        "category": null,
        "keyword": null,
        "brand": null,
        "min_rating": null,
        "max_rating": null,
        "min_rating_inclusive": true,
        "max_rating_inclusive": true,
        "min_price": null,
        "max_price": null
    }}
}}

CONVERSATION HISTORY:
{conversation_history}

LATEST USER MESSAGE:
{query}
"""

        response = generate_response(prompt)

        if not response:
            print("Gemini unavailable. Using local fallback classification.")

            return self._fallback_result(
                query=query,
                conversation_history=conversation_history
            )

        try:
            response_text = response.strip()

            response_text = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                response_text,
                flags=re.IGNORECASE
            ).strip()

            result = json.loads(response_text)

            scope_status = str(
                result.get("scope_status", "")
            ).strip().upper()

            if scope_status not in self.SCOPE_TYPES:
                raise ValueError("Invalid scope status returned by Gemini.")

            intent_type = str(
                result.get("intent_type", "")
            ).strip().upper()

            if intent_type not in self.INTENT_TYPES:
                raise ValueError("Invalid intent returned by Gemini.")

            search_query = result.get("search_query")

            if not isinstance(search_query, str) or not search_query.strip():
                search_query = query

            filters = self._validate_filters(
                result.get("filters", {})
            )

            uses_previous_products = (
                 result.get("uses_previous_products") is True
            )

            # Deterministic detection of previous-product references
            follow_up_patterns = [
                r"\bwhich one\b",
                r"\bwhich is the cheapest\b",
                r"\bwhich is cheapest\b",
                r"\bwhich is the most expensive\b",
                r"\bwhich is most expensive\b",
                r"\bwhich has the highest rating\b",
                r"\bwhich is highest rated\b",
                r"\bwhich has the most ratings\b",
                r"\bamong them\b",
                r"\bfrom those\b",
                r"\bfrom these\b",
                r"\bthose products\b",
                r"\bthese products\b",
                r"\bthe first one\b",
                r"\bthe second one\b",
                r"\bthe cheaper one\b",
                r"\bthe highest-rated one\b"
            ]

            if any(
                re.search(pattern, query.lower())
                for pattern in follow_up_patterns
            ):
                uses_previous_products = True

            return self._build_result(
                intent_type=intent_type,
                search_query=search_query.strip(),
                filters=filters,
                uses_previous_products=uses_previous_products,
                scope_status=scope_status
            )

        except (ValueError, TypeError, json.JSONDecodeError) as error:

            print(f"Query analysis validation failed: {error}")

            return self._fallback_result(
                query=query,
                conversation_history=conversation_history
            )

    def _validate_filters(self, filters):

        if not isinstance(filters, dict):
            filters = {}

        validated = {
            "category": None,
            "keyword": None,
            "brand": None,
            "min_rating": None,
            "max_rating": None,
            "min_rating_inclusive": True,
            "max_rating_inclusive": True,
            "min_price": None,
            "max_price": None
        }

        for field in ("category", "keyword", "brand"):

            value = filters.get(field)

            if isinstance(value, str) and value.strip():
                validated[field] = value.strip()

        for field in ("min_rating", "max_rating", "min_price", "max_price"):

            value = filters.get(field)

            if value is not None and not isinstance(value, bool):

                try:
                    number = float(value)

                    if number >= 0:
                        validated[field] = number

                except (ValueError, TypeError):
                    pass

        for field in ("min_rating_inclusive", "max_rating_inclusive"):

            value = filters.get(field)

            if isinstance(value, bool):
                validated[field] = value

        # Ratings must be within the valid 0–5 range.
        for field in ("min_rating", "max_rating"):

            value = validated[field]

            if value is not None and value > 5:
                validated[field] = None

        return validated

    
    def _fallback_result(self, query, conversation_history):

        query_lower = query.lower().strip()

        has_history = (
            conversation_history
            and conversation_history.strip() != "No previous conversation."
        )

        follow_up_patterns = [
            r"\bwhich one\b",
            r"\bwhich is\b",
            r"\bcheapest\b",
            r"\bmost expensive\b",
            r"\bhighest rated\b",
            r"\bmost rated\b",
            r"\bmost ratings\b",
            r"\bcompare these\b",
            r"\bcompare those\b",
            r"\bcompare them\b",
            r"\bthese products\b",
            r"\bthose products\b",
            r"\bthese headphones\b",
            r"\bthose headphones\b",
            r"\bamong them\b",
            r"\bfrom these\b",
            r"\bfrom those\b",
            r"\bthe first one\b",
            r"\bthe second one\b",
            r"\bthe cheaper one\b"
        ]

        is_follow_up = (
            has_history
            and any(
                re.search(pattern, query_lower)
                for pattern in follow_up_patterns
            )
        )

        if is_follow_up:

            if "compare" in query_lower:
                intent_type = "PRODUCT_COMPARISON"
            else:
                intent_type = "FOLLOW_UP"

            print("Fallback: Reusing previous conversation products.")

            return self._build_result(
                intent_type=intent_type,
                search_query=query,
                uses_previous_products=True,
                scope_status="IN_SCOPE"

            )

        print("Fallback: Unable to confidently classify query.")

        return self._build_result(
            intent_type="PRODUCT_SEARCH",
            search_query=query,
            scope_status="AMBIGUOUS"
        )

    def _build_result(
        self,
        intent_type,
        search_query,
        filters=None,
        uses_previous_products=False,
        scope_status="IN_SCOPE"
    ):

        if intent_type in self.FOLLOW_UP_TYPES:
            legacy_intent = "FOLLOW_UP"
        else:
            legacy_intent = "NEW_SEARCH"

        return {
            "intent": legacy_intent,
            "intent_type": intent_type,
            "scope_status": scope_status,
            "search_query": search_query,
            "filters": filters or self._validate_filters({}),
            "uses_previous_products": uses_previous_products
        }


if __name__ == "__main__":

    rewriter = ConversationalQueryRewriter()

    history = """
User: Suggest some good Bluetooth speakers.
Assistant: Here are some Bluetooth speaker recommendations.
"""

    test_queries = [
        "Suggest Bluetooth speakers",
        "What categories do you have?",
        "List down the products you have",
        "Show laptops rated above 4",
        "Find ASUS laptops below $1000",
        "Show me those rated at least 4.5",
        "Compare these products",
        "Which one has the highest rating?"
    ]

    for query in test_queries:

        result = rewriter.analyze_query(
            user_query=query,
            conversation_history=history
        )

        print("\nOriginal Query:", query)
        print("Intent:", result["intent_type"])
        print("Search Query:", result["search_query"])
        print("Filters:", result["filters"])
        print(
            "Previous Products:",
            result["uses_previous_products"]
        )
        print("-" * 60)
