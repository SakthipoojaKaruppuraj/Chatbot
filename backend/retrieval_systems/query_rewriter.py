
from backend.llm.llm_client import generate_response


class ConversationalQueryRewriter:

    def analyze_query(self, user_query, conversation_history):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        if (
            not conversation_history
            or conversation_history == "No previous conversation."
        ):
            return {
                "intent": "NEW_SEARCH",
                "search_query": user_query.strip()
            }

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

1. "Which one", "what is its price", "does it have",
   and similar references usually indicate FOLLOW_UP.
2. Asking for a different product category indicates NEW_SEARCH.
3. Asking for another recommendation or explicitly requesting
   a different product indicates NEW_SEARCH.
4. Do not confuse a request for more details about an existing
   product with a new search.
5. Resolve product references using the conversation history.
6. Do not invent product names or information.

Return exactly these two lines:

INTENT: FOLLOW_UP or NEW_SEARCH
QUERY: standalone search query

CONVERSATION HISTORY:
{conversation_history}

LATEST USER QUESTION:
{user_query}
"""

        response = generate_response(prompt)

        if not response:
            return {
                "intent": "FOLLOW_UP",
                "search_query": user_query.strip()
            }

        intent = None
        search_query = user_query.strip()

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
User: Suggest highly rated Bluetooth speakers.
Assistant: Cambridge Soundworks OontZ Angle Solo has
a rating of 4.6. OontZ Angle 3 Plus has a rating of 4.5.
"""

    test_queries = [
        "Which one has the highest rating?",
        "What is its price?",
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
