
import re

from backend.llm.llm_client import generate_response


class ConversationalQueryRewriter:

    def analyze_query(self, user_query, conversation_history):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        query = user_query.strip()
        normalized_query = query.lower()

        # No previous conversation means a new search.
        if (
            not conversation_history
            or conversation_history == "No previous conversation."
        ):
            return {
                "intent": "NEW_SEARCH",
                "search_query": query
            }

        # Explicit requests for different products or categories.
        new_search_patterns = [
            r"\binstead\b",
            r"\bdifferent category\b",
            r"\bnew search\b",
            r"\banother category\b",
            r"\bswitch to\b",
            r"\banother recommendation\b",
            r"\bshow me something else\b"
        ]

        for pattern in new_search_patterns:
            if re.search(pattern, normalized_query):
                return {
                    "intent": "NEW_SEARCH",
                    "search_query": query
                }

        # Clear references to products already discussed.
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
            r"\bcompare these\b",
            r"\bcompare them\b",
            r"\btell me more\b",
            r"\bmore details\b",
            r"\bthat one\b",
            r"\bthis one\b",
            r"\bthe highest\b",
            r"\bthe lowest\b",
            r"\bthe cheapest\b",
            r"\bthe most expensive\b"
        ]

        for pattern in follow_up_patterns:
            if re.search(pattern, normalized_query):
                return {
                    "intent": "FOLLOW_UP",
                    "search_query": query
                }

        # Use Gemini for ambiguous queries.
        prompt = f"""
You are a conversational query analyzer for a product chatbot.

Analyze the latest user question using the conversation history.

Determine whether the user wants to:

FOLLOW_UP:
Continue discussing, comparing, or asking details about
products already discussed.

NEW_SEARCH:
Find a different product, category, or set of recommendations.

RULES:

1. References to previously discussed products indicate FOLLOW_UP.
2. Asking for a different product category indicates NEW_SEARCH.
3. Explicitly requesting different products indicates NEW_SEARCH.
4. Questions about price, ratings, features, comparisons,
   and specifications of existing products indicate FOLLOW_UP.
5. Resolve product references using conversation history.
6. Do not invent product names or information.

Return exactly these two lines:

INTENT: FOLLOW_UP or NEW_SEARCH
QUERY: standalone search query

CONVERSATION HISTORY:
{conversation_history}

LATEST USER QUESTION:
{query}
"""

        response = generate_response(prompt)

        if not response:
            return {
                "intent": "FOLLOW_UP",
                "search_query": query
            }

        intent = None
        search_query = query

        for line in response.strip().splitlines():

            line = line.strip()

            if line.upper().startswith("INTENT:"):

                value = line.split(":", 1)[1].strip().upper()

                if value in ["FOLLOW_UP", "NEW_SEARCH"]:
                    intent = value

            elif line.upper().startswith("QUERY:"):

                value = line.split(":", 1)[1].strip()

                if value:
                    search_query = value

        if intent is None:
            intent = "FOLLOW_UP"

        return {
            "intent": intent,
            "search_query": search_query
        }


if __name__ == "__main__":

    rewriter = ConversationalQueryRewriter()

    history = """
User: Suggest some good Bluetooth speakers.
Assistant: BUGANI M118 has a rating of 4.6.
ALLWAY Mini Bluetooth Speakers has a rating of 4.4.
SUPNIU Bluetooth Speaker has a rating of 3.9.
"""

    test_queries = [
        "Which one has the highest rating?",
        "What is its price?",
        "Does it have good battery life?",
        "Compare these products.",
        "Suggest some headphones instead."
    ]

    for query in test_queries:

        result = rewriter.analyze_query(
            user_query=query,
            conversation_history=history
        )

        print("\nOriginal Query:", query)
        print("Intent:", result["intent"])
        print("Search Query:", result["search_query"])
