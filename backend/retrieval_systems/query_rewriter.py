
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

    FOLLOW_UP_TYPES = {
        "PRODUCT_DETAILS",
        "PRODUCT_COMPARISON",
        "FOLLOW_UP",
        "CONFIRMATION"
    }

    def analyze_query(self, user_query, conversation_history):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        query = user_query.strip()
        normalized_query = query.lower()

        has_history = (
            bool(conversation_history)
            and conversation_history != "No previous conversation."
        )

        # Step 1: Detect explicit corrections and new searches.
        correction_patterns = [
            r"\bno,?\s+i meant\b",
            r"\bi meant\b",
            r"\binstead\b",
            r"\bdifferent category\b",
            r"\banother category\b",
            r"\bswitch to\b",
            r"\bshow me something else\b",
            r"\bnew search\b"
        ]

        for pattern in correction_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="PRODUCT_SEARCH",
                    search_query=query
                )

        # Step 2: Detect category discovery requests.
        category_patterns = [
            r"\bwhat categories\b",
            r"\bwhich categories\b",
            r"\bproduct categories\b",
            r"\bwhat types of products\b",
            r"\bwhat kinds of products\b",
            r"\bproduct types\b",
            r"\bwhat do you sell\b",
            r"\bwhat type of products\b"
        ]

        for pattern in category_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="CATEGORY_LIST",
                    search_query=query
                )

        # Step 3: Detect complete catalogue requests.
        catalog_patterns = [
            r"\ball products\b",
            r"\bevery product\b",
            r"\bentire product list\b",
            r"\bcomplete product list\b",
            r"\blist of products\b",
            r"\blist all products\b",
            r"\bproduct names\b",
            r"\bproducts in your store\b",
            r"\bproducts do you have\b",
            r"\bshow me all products\b"
        ]

        for pattern in catalog_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="CATALOG_REQUEST",
                    search_query=query
                )

        # Step 4: Detect product comparisons.
        comparison_patterns = [
            r"\bcompare\b",
            r"\bcomparison\b",
            r"\bdifference between\b",
            r"\bwhich is better\b",
            r"\bwhich one is better\b"
        ]

        for pattern in comparison_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="PRODUCT_COMPARISON",
                    search_query=query
                )

        # Step 5: Detect filtering and constraints.
        category_filter_patterns = [
            r"\bproducts?\s+in\s+[\w&\s]+",
            r"\bproducts?\s+from\s+[\w&\s]+",
            r"\b(?:show|find|search|list|suggest|recommend)\s+[\w&\s]+\s+products?\b",
            r"\bin\s+(?:all electronics|computers|camera\s*&\s*photo|cell phones\s*&\s*accessories|home audio\s*&\s*theater|industrial\s*&\s*scientific|car electronics|tools\s*&\s*home improvement|office products|amazon devices|amazon home|amazon fashion|sports\s*&\s*outdoors|automotive)\b",
        ]

        for pattern in category_filter_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="FILTER_SEARCH",
                    search_query=query
                )

        filter_patterns = [
            r"\bunder\s+\$?\d+",
            r"\bbelow\s+\$?\d+",
            r"\bless than\s+\$?\d+",
            r"\bmore than\s+\$?\d+",
            r"\babove\s+\$?\d+",
            r"\bover\s+\$?\d+",
            r"\bbetween\s+\$?\d+",
            r"\bwithin my budget\b",
            r"\bwith rating\b",
            r"\brated above\b",
            r"\bminimum rating\b",
            r"\bmaximum price\b"
        ]

        for pattern in filter_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="FILTER_SEARCH",
                    search_query=query
                )

        # Step 6: Detect explicit product detail requests.
        details_patterns = [
            r"\btell me more\b",
            r"\bmore details\b",
            r"\bproduct details\b",
            r"\bspecifications\b",
            r"\bspecs\b",
            r"\bfeatures\b",
            r"\bbattery life\b",
            r"\bpros and cons\b"
        ]

        for pattern in details_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="PRODUCT_DETAILS",
                    search_query=query
                )

        # Step 7: Detect clear conversational follow-ups.
        follow_up_patterns = [
            r"\bwhich one\b",
            r"\bwhich of these\b",
            r"\bwhich of them\b",
            r"\bamong these\b",
            r"\bwhat is its\b",
            r"\bwhat's its\b",
            r"\bwhat about\b",
            r"\bdoes it\b",
            r"\bdo they\b",
            r"\bis it\b",
            r"\bare they\b",
            r"\bcan it\b",
            r"\bhow much\b",
            r"\bits price\b",
            r"\btheir price\b",
            r"\bthat one\b",
            r"\bthis one\b",
            r"\bthe highest\b",
            r"\bthe lowest\b",
            r"\bthe cheapest\b",
            r"\bthe most expensive\b",
            r"\bshow me more\b"
        ]

        for pattern in follow_up_patterns:
            if re.search(pattern, normalized_query):
                return self._build_result(
                    intent_type="FOLLOW_UP",
                    search_query=query
                )

        # Step 8: Handle short confirmations using conversation context.
        confirmation_patterns = [
            r"^(yes|yeah|yep|sure|okay|ok|please do|go ahead)$",
            r"^(no|nope|not really)$"
        ]

        if has_history:
            for pattern in confirmation_patterns:
                if re.fullmatch(pattern, normalized_query):

                    return self._analyze_with_gemini(
                        query,
                        conversation_history,
                        fallback_type="CONFIRMATION"
                    )

        # Step 9: Use Gemini for ambiguous queries.
        return self._analyze_with_gemini(
            query,
            conversation_history,
            fallback_type="PRODUCT_SEARCH"
        )

    def _build_result(self, intent_type, search_query):

        # Preserve compatibility with the existing backend.
        if intent_type in self.FOLLOW_UP_TYPES:
            legacy_intent = "FOLLOW_UP"
        else:
            legacy_intent = "NEW_SEARCH"

        return {
            "intent": legacy_intent,
            "intent_type": intent_type,
            "search_query": search_query
        }

    def _analyze_with_gemini(
        self,
        query,
        conversation_history,
        fallback_type
    ):

        prompt = f"""
You are the intent classification and conversational query
rewriting engine for SAGO, a product intelligence chatbot.

Analyze the latest user message using the complete conversation
history.

Choose exactly ONE intent from the following:

PRODUCT_SEARCH:
The user wants recommendations or a search for products.

CATEGORY_LIST:
The user wants to know the categories or types of products available.

CATALOG_REQUEST:
The user wants a list of products or product names in the store.

PRODUCT_DETAILS:
The user wants details, features, specifications or information
about a particular product.

PRODUCT_COMPARISON:
The user wants to compare two or more products.

FILTER_SEARCH:
The user wants products matching constraints such as price,
rating, brand or other attributes.

FOLLOW_UP:
The user continues an earlier discussion about products.

CONFIRMATION:
The user is confirming, rejecting or responding to an offer
or question from the previous assistant message.

RULES:

1. Always consider the latest user message together with
   conversation history.

2. Resolve references such as "it", "that one", "those",
   "the first one" and "the cheaper one" using conversation history.

3. Do not classify every message as a follow-up merely because
   previous conversation exists.

4. A request for all store categories is CATEGORY_LIST.

5. A request for the complete product catalogue is CATALOG_REQUEST.

6. A request for products satisfying price or rating conditions
   is FILTER_SEARCH.

7. A request to compare existing products is PRODUCT_COMPARISON.

8. If the user explicitly changes the product category,
   classify it as PRODUCT_SEARCH.

9. For confirmations, understand what the user is confirming
   or rejecting from the previous assistant response.

10. Produce a standalone rewritten query that preserves
    the user's actual meaning.

11. Never invent product names, specifications, prices or ratings.

Return ONLY valid JSON in this exact structure:

{{
    "intent_type": "ONE_ALLOWED_INTENT",
    "search_query": "Standalone rewritten query"
}}

CONVERSATION HISTORY:
{conversation_history}

LATEST USER MESSAGE:
{query}
"""

        response = generate_response(prompt)

        if not response:
            return self._build_result(
                intent_type=fallback_type,
                search_query=query
            )

        try:
            response_text = response.strip()

            # Handle JSON wrapped in Markdown code fences.
            response_text = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                response_text,
                flags=re.IGNORECASE
            ).strip()

            result = json.loads(response_text)

            intent_type = str(
                result.get("intent_type", "")
            ).strip().upper()

            search_query = str(
                result.get("search_query", "")
            ).strip()

            if intent_type not in self.INTENT_TYPES:
                raise ValueError("Invalid intent returned by Gemini.")

            if not search_query:
                search_query = query

            return self._build_result(
                intent_type=intent_type,
                search_query=search_query
            )

        except (ValueError, TypeError, json.JSONDecodeError) as error:

            print(
                f"Query analysis response validation failed: {error}"
            )

            return self._build_result(
                intent_type=fallback_type,
                search_query=query
            )


if __name__ == "__main__":

    rewriter = ConversationalQueryRewriter()

    history = """
User: Suggest some good Bluetooth speakers.
Assistant: Here are some Bluetooth speaker recommendations.
Would you like me to compare these products?

User: Which one has the highest rating?
Assistant: Product A has the highest rating.
"""

    test_queries = [
        "Suggest Bluetooth speakers",
        "What categories do you have?",
        "List all products in your store",
        "Compare these products",
        "Show speakers under $30",
        "Tell me more about this speaker",
        "Which one has the highest rating?",
        "Yes"
    ]

    for query in test_queries:

        result = rewriter.analyze_query(
            user_query=query,
            conversation_history=history
        )

        print("\nOriginal Query:", query)
        print("Legacy Intent:", result["intent"])
        print("Detailed Intent:", result["intent_type"])
        print("Search Query:", result["search_query"])
        print("-" * 60)
