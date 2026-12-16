
import json
import re
from pathlib import Path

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

    RANKING_PREFERENCES = {
        "RECOMMENDED",
        "HIGHEST_RATED",
        "MOST_POPULAR",
        "LOWEST_PRICE"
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
        "max_price",
        "product_type",
        "min_ram_gb",
        "max_ram_gb",
        "min_storage_gb",
        "max_storage_gb"
    }

    def __init__(self):

        self.prompt_path = (
            Path(__file__).resolve().parents[1]
            / "prompts"
            / "query_understanding.md"
        )

        if not self.prompt_path.exists():
            raise FileNotFoundError(
                f"Query understanding instructions not found: "
                f"{self.prompt_path}"
            )

        self.instructions = self.prompt_path.read_text(
            encoding="utf-8"
        )

    def analyze_query(self, user_query, conversation_history):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        query = user_query.strip()

        prompt = f"""
{self.instructions}

ADDITIONAL EXECUTION REQUIREMENTS:

- Follow the instructions above.
- Return every required JSON field.
- Do not add fields outside the specified structure.
- Keep semantic_description as a natural-language description
  suitable for semantic embedding.
- Keep preferences separate from mandatory filters.
- Keep ranking_preference separate from mandatory filters.
- Use the conversation history when interpreting follow-ups.

CONVERSATION HISTORY:
{conversation_history}

LATEST USER MESSAGE:
{query}
"""

        response = generate_response(prompt)

        if not response:

            print(
                "Gemini unavailable. Using local fallback classification."
            )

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

            try:
                result = json.loads(response_text)

            except json.JSONDecodeError as error:
                print("\nRAW GEMINI RESPONSE:")
                print(response_text)

                print("\nJSON PARSING ERROR:")
                print(error)

                raise

            scope_status = str(
                result.get("scope_status", "")
            ).strip().upper()

            if scope_status not in self.SCOPE_TYPES:
                raise ValueError(
                    "Invalid scope status returned by Gemini."
                )

            intent_type = str(
                result.get("intent_type", "")
            ).strip().upper()

            if intent_type not in self.INTENT_TYPES:
                raise ValueError(
                    "Invalid intent returned by Gemini."
                )

            search_query = result.get("search_query")

            if (
                not isinstance(search_query, str)
                or not search_query.strip()
            ):
                search_query = query

            semantic_description = result.get(
                "semantic_description"
            )

            if (
                not isinstance(semantic_description, str)
                or not semantic_description.strip()
            ):
                semantic_description = search_query

            preferences = self._validate_preferences(
                result.get("preferences", [])
            )

            clarification_needed = (
                result.get("clarification_needed") is True
            )

            clarification_message = result.get(
                "clarification_message"
            )

            if not isinstance(clarification_message, str):
                clarification_message = None

            filters = self._validate_filters(
                result.get("filters", {})
            )

            # Detect ranking preference deterministically from the user's query.
            ranking_preference = self._detect_ranking_preference(query)

            # Preserve deterministic specification extraction
            # as a safety check for explicit numeric requirements.
            filters = self._extract_specification_filters(
                query,
                filters
            )

            # Only reuse previous products when the query explicitly
            # refers to products from the conversation history.

            has_history = (
                bool(conversation_history)
                and conversation_history.strip()
                != "No previous conversation."
            )

            follow_up_patterns = [
                r"\bwhich one\b",
                r"\bwhich of these\b",
                r"\bwhich of those\b",
                r"\bwhich is the cheapest\b",
                r"\bwhich is cheapest\b",
                r"\bwhich has the highest rating\b",
                r"\bwhich has the most ratings\b",
                r"\bamong them\b",
                r"\bfrom those\b",
                r"\bfrom these\b",
                r"\bthose products\b",
                r"\bthese products\b",
                r"\bthe first one\b",
                r"\bthe second one\b",
                r"\bthe cheaper one\b",
                r"\bthe highest-rated one\b",
                r"\bonly those\b",
                r"\bfilter those\b",
                r"\bcompare those\b",
                r"\bcompare them\b",
                r"\bcompare these\b",
                r"\b(?:show|find|get|suggest|recommend)\s+(?:me\s+)?(?:only\s+)?(?:the\s+)?[\w-]+\s+ones?\b",
                r"\bonly\s+[\w-]+\s+ones?\b",
                r"\b(?:show|find|get)\s+(?:me\s+)?only\s+[\w-]+\b"
            ]
            
            print("\nDEBUG - PRIMARY ANALYSIS")
            print("Intent:", intent_type)
            print("History exists:", has_history)
            print("History preview:", repr(conversation_history[:300]))

            uses_previous_products = (
                has_history
                and (
                    intent_type == "FOLLOW_UP"
                    or any(
                        re.search(pattern, query.lower())
                        for pattern in follow_up_patterns
                    )
                )
            )
            
            if uses_previous_products:
                if self._has_explicit_filters(filters):
                    intent_type = "FILTER_SEARCH"
                else:
                    intent_type = "FOLLOW_UP"
                
            # Explicit constraints should use the filter-search path.
            # Only actual constraints should trigger FILTER_SEARCH.
            if self._has_explicit_filters(filters):

                if intent_type in {
                    "PRODUCT_SEARCH",
                    "CATALOG_REQUEST"
                }:
                    intent_type = "FILTER_SEARCH"

            elif intent_type == "FILTER_SEARCH":

                catalog_patterns = [
                    r"\blist (?:down )?(?:all )?(?:the )?products\b",
                    r"\bshow (?:me )?(?:all )?(?:the )?products\b",
                    r"\ball available products\b",
                    r"\bproducts (?:you have|available)\b"
                ]

                if any(
                    re.search(pattern, query.lower())
                    for pattern in catalog_patterns
                ):
                    intent_type = "CATALOG_REQUEST"

                else:
                    intent_type = "PRODUCT_SEARCH"

            return self._build_result(
                intent_type=intent_type,
                search_query=search_query.strip(),
                semantic_description=semantic_description.strip(),
                filters=filters,
                preferences=preferences,
                uses_previous_products=uses_previous_products,
                scope_status=scope_status,
                clarification_needed=clarification_needed,
                clarification_message=clarification_message,
                ranking_preference=ranking_preference
            )

        except (ValueError, TypeError, json.JSONDecodeError) as error:

            print(f"Query analysis validation failed: {error}")

            return self._fallback_result(
                query=query,
                conversation_history=conversation_history
            )

    @staticmethod
    def _validate_preferences(preferences):

        if not isinstance(preferences, list):
            return []

        return [
            item.strip()
            for item in preferences
            if isinstance(item, str) and item.strip()
        ]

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
            "max_price": None,
            "product_type": None,
            "min_ram_gb": None,
            "max_ram_gb": None,
            "min_storage_gb": None,
            "max_storage_gb": None,
            "min_ram_inclusive": True,
            "max_ram_inclusive": True,
            "min_storage_inclusive": True,
            "max_storage_inclusive": True
        }

        for field in (
            "category",
            "keyword",
            "brand",
            "product_type"
        ):

            value = filters.get(field)

            if isinstance(value, str) and value.strip():
                validated[field] = value.strip()

        numeric_fields = [
            "min_rating",
            "max_rating",
            "min_price",
            "max_price",
            "min_ram_gb",
            "max_ram_gb",
            "min_storage_gb",
            "max_storage_gb"
        ]

        for field in numeric_fields:

            value = filters.get(field)

            if value is not None and not isinstance(value, bool):

                try:

                    number = float(value)

                    if number >= 0:
                        validated[field] = number

                except (ValueError, TypeError):
                    pass

        for field in (
            "min_rating_inclusive",
            "max_rating_inclusive",
            "min_ram_inclusive",
            "max_ram_inclusive",
            "min_storage_inclusive",
            "max_storage_inclusive"
        ):

            value = filters.get(field)

            if isinstance(value, bool):
                validated[field] = value

        # Ratings must be within the valid 0–5 range.
        for field in ("min_rating", "max_rating"):

            value = validated[field]

            if value is not None and value > 5:
                validated[field] = None

        return validated

    def _extract_specification_filters(self, query, filters):

        text = query.lower()

        # Identify explicitly mentioned product types.
        product_types = {
            "laptop": r"\blaptops?\b",
            "smartphone": r"\bsmartphones?\b",
            "phone": r"\bmobile phones?\b",
            "tablet": r"\btablets?\b",
            "speaker": r"\bspeakers?\b",
            "headphone": r"\bheadphones?\b",
            "earbuds": r"\bearbuds?\b",
            "monitor": r"\bmonitors?\b",
            "camera": r"\bcameras?\b"
        }

        for product_type, pattern in product_types.items():

            if re.search(pattern, text):

                filters["product_type"] = (
                    filters.get("product_type") or product_type
                )

                filters["keyword"] = (
                    filters.get("keyword") or product_type
                )

                break

        # Extract RAM capacity.
        ram_pattern = (
            r"(?P<qualifier>at\s+least|at\s+most|"
            r"no\s+less\s+than|no\s+more\s+than|"
            r"minimum(?:\s+of)?|maximum(?:\s+of)?|"
            r"more\s+than|less\s+than|above|below|over|under)?"
            r"\s*(?P<value>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>gb|tb)\s*(?:of\s*)?"
            r"(?P<attribute>ram|memory)\b"
        )

        ram_match = re.search(ram_pattern, text)

        if ram_match:

            value = float(ram_match.group("value"))

            if ram_match.group("unit") == "tb":
                value *= 1024

            qualifier = (
                ram_match.group("qualifier") or ""
            ).strip()

            if qualifier in {
                "at most",
                "no more than",
                "maximum",
                "maximum of",
                "less than",
                "below",
                "under"
            }:
                filters["max_ram_gb"] = value
                filters["max_ram_inclusive"] = qualifier not in {
                    "less than", "below", "under"
                }

            else:
                filters["min_ram_gb"] = value
                filters["min_ram_inclusive"] = qualifier not in {
                    "more than", "above", "over"
                }

        # Extract storage capacity.
        storage_pattern = (
            r"(?P<qualifier>at\s+least|at\s+most|"
            r"no\s+less\s+than|no\s+more\s+than|"
            r"minimum(?:\s+of)?|maximum(?:\s+of)?|"
            r"more\s+than|less\s+than|above|below|over|under)?"
            r"\s*(?P<value>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>gb|tb)\s*(?:of\s*)?"
            r"(?P<attribute>internal\s+storage|storage|ssd|hdd)\b"
        )

        storage_match = re.search(storage_pattern, text)

        if storage_match:

            value = float(storage_match.group("value"))

            if storage_match.group("unit") == "tb":
                value *= 1024

            qualifier = (
                storage_match.group("qualifier") or ""
            ).strip()

            if qualifier in {
                "at most",
                "no more than",
                "maximum",
                "maximum of",
                "less than",
                "below",
                "under"
            }:
                filters["max_storage_gb"] = value
                filters["max_storage_inclusive"] = qualifier not in {
                    "less than", "below", "under"
                }

            else:
                filters["min_storage_gb"] = value
                filters["min_storage_inclusive"] = qualifier not in {
                    "more than", "above", "over"
                }

        return filters

    @staticmethod
    def _has_explicit_filters(filters):

        filter_fields = [
            "brand",
            "min_rating",
            "max_rating",
            "min_price",
            "max_price",
            "min_ram_gb",
            "max_ram_gb",
            "min_storage_gb",
            "max_storage_gb"
        ]

        return any(
            filters.get(field) is not None
            for field in filter_fields
        )
        
    
    @staticmethod
    def _detect_ranking_preference(query):

        text = query.lower()

        if re.search(
            r"\b(highest[- ]rated|best[- ]rated|"
            r"top[- ]rated|highest rating|"
            r"best rating|highest customer ratings)\b",
            text
        ):
            return "HIGHEST_RATED"

        if re.search(
            r"\b(most popular|most reviews|most ratings|"
            r"highest number of reviews|"
            r"most reviewed|most bought|best selling|"
            r"bestselling)\b",
            text
        ):
            return "MOST_POPULAR"

        if re.search(
            r"\b(cheapest|lowest[- ]priced|lowest price|"
            r"least expensive|most affordable)\b",
            text
        ):
            return "LOWEST_PRICE"

        return "RECOMMENDED"


    def _fallback_result(self, query, conversation_history):

        query_lower = query.lower().strip()

        # Detect ranking preference when Gemini is unavailable.
        ranking_preference = "RECOMMENDED"

        if re.search(
            r"\b(highest[- ]rated|best[- ]rated|top[- ]rated)\b",
            query_lower
        ):
            ranking_preference = "HIGHEST_RATED"

        elif re.search(
            r"\b(most popular|most reviews|most ratings|"
            r"highest number of reviews)\b",
            query_lower
        ):
            ranking_preference = "MOST_POPULAR"

        elif re.search(
            r"\b(cheapest|lowest[- ]priced|lowest price|"
            r"least expensive)\b",
            query_lower
        ):
            ranking_preference = "LOWEST_PRICE"
            
        print("\nDEBUG - Conversation History:")
        print(repr(conversation_history))

        print("\nDEBUG - Intent Before Reuse Check:")
        print(intent_type)

        has_history = (
            conversation_history
            and conversation_history.strip()
            != "No previous conversation."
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
            r"\bthe cheaper one\b",
            r"\bonly those\b",
            r"\bfilter those\b"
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

            print(
                "Fallback: Reusing previous conversation products."
            )

            return self._build_result(
                intent_type=intent_type,
                search_query=query,
                semantic_description=query,
                uses_previous_products=True,
                scope_status="IN_SCOPE",
                ranking_preference=ranking_preference
            )

        # Deterministic filter extraction when Gemini is unavailable.
        filters = self._validate_filters({})

        filters = self._extract_specification_filters(
            query,
            filters
        )

        if self._has_explicit_filters(filters):

            print("Fallback: Detected product filters locally.")

            return self._build_result(
                intent_type="FILTER_SEARCH",
                search_query=query,
                semantic_description=query,
                filters=filters,
                uses_previous_products=False,
                scope_status="IN_SCOPE",
                ranking_preference=ranking_preference
            )

        print(
            "Fallback: Unable to confidently classify query."
        )

        return self._build_result(
            intent_type="PRODUCT_SEARCH",
            search_query=query,
            semantic_description=query,
            scope_status="AMBIGUOUS",
            ranking_preference=ranking_preference
        )

    def _build_result(
        self,
        intent_type,
        search_query,
        filters=None,
        uses_previous_products=False,
        scope_status="IN_SCOPE",
        semantic_description=None,
        preferences=None,
        clarification_needed=False,
        clarification_message=None,
        ranking_preference="RECOMMENDED"
    ):

        if intent_type in self.FOLLOW_UP_TYPES:
            legacy_intent = "FOLLOW_UP"
        else:
            legacy_intent = "NEW_SEARCH"

        # Validate ranking preference before returning the result.
        if not isinstance(ranking_preference, str):
            ranking_preference = "RECOMMENDED"

        ranking_preference = ranking_preference.strip().upper()

        if ranking_preference not in self.RANKING_PREFERENCES:
            ranking_preference = "RECOMMENDED"

        return {
            "intent": legacy_intent,
            "intent_type": intent_type,
            "scope_status": scope_status,
            "search_query": search_query,
            "semantic_description": (
                semantic_description or search_query
            ),
            "filters": filters or self._validate_filters({}),
            "preferences": preferences or [],
            "ranking_preference": ranking_preference,
            "uses_previous_products": uses_previous_products,
            "clarification_needed": clarification_needed,
            "clarification_message": clarification_message
        }


if __name__ == "__main__":

    rewriter = ConversationalQueryRewriter()

    history = """
User: Suggest some good Bluetooth speakers.
Assistant: Here are some Bluetooth speaker recommendations.
"""

    test_queries = [
        "Suggest Bluetooth speakers",
        "Show the highest-rated Bluetooth speakers",
        "Show the most popular Bluetooth speakers",
        "Find the cheapest Bluetooth speakers",
        "Show only waterproof ones"
    ]

    for query in test_queries:

        result = rewriter.analyze_query(
            user_query=query,
            conversation_history=history
        )

        print("\nOriginal Query:", query)
        print("Intent:", result["intent_type"])
        print(
            "Ranking Preference:",
            result["ranking_preference"]
        )
        print("Search Query:", result["search_query"])
        print(
            "Semantic Description:",
            result["semantic_description"]
        )
        print("Filters:", result["filters"])
        print("Preferences:", result["preferences"])
        print(
            "Previous Products:",
            result["uses_previous_products"]
        )
        print("-" * 60)
