import json
import unittest
from unittest.mock import MagicMock, patch

from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator,
)


def _product(
    asin,
    title,
    price="100.00",
    rating=4.5,
    rating_number=100,
    score=0.80,
    description="",
    features=None,
    details=None,
):
    return {
        "parent_asin": asin,
        "title": title,
        "main_category": "Electronics",
        "categories": ["Electronics", "Portable Audio", "Speakers"],
        "price": price,
        "average_rating": rating,
        "rating_number": rating_number,
        "store": "AudioBrand",
        "description": description,
        "features": features if features is not None else [],
        "details": details if details is not None else {},
        "semantic_score": score,
    }


def _mock_chatbot():
    chatbot = ProductChatbot.__new__(ProductChatbot)
    chatbot.memory = ConversationMemory(max_turns=5)
    chatbot.query_rewriter = MagicMock()
    chatbot.category_searcher = MagicMock()
    chatbot.category_selector = MagicMock()
    chatbot.metadata_retriever = MagicMock()
    chatbot.structured_retriever = MagicMock()
    chatbot.answerability_validator = AnswerabilityValidator()
    chatbot.semantic_searcher = MagicMock()
    chatbot.semantic_searcher.index = MagicMock()
    chatbot.semantic_searcher.index.ntotal = 1000
    chatbot.retrieve = MagicMock()
    return chatbot


class TestBatch3C6SemanticRecommendationRanking(unittest.TestCase):

    def test_c6_numeric_and_recommended_sorting_modes(self):
        chatbot = _mock_chatbot()
        candidates = [
            _product("A", "Mid Rated Expensive HighSem", price="$299.00", rating=2.5, rating_number=50, score=0.95),
            _product("B", "Top Rated Popular MidPrice", price="$149.00", rating=4.9, rating_number=5000, score=0.88),
            _product("C", "Cheapest Lower Rated", price="49.99", rating=3.8, rating_number=20, score=0.70),
            _product("D", "Missing Metrics Item", price=None, rating=None, rating_number=None, score=0.60),
        ]

        highest_rated = chatbot._rank_and_select_products(candidates, "HIGHEST_RATED", 4)
        self.assertEqual([p["parent_asin"] for p in highest_rated], ["B", "C", "A", "D"])

        most_popular = chatbot._rank_and_select_products(candidates, "MOST_POPULAR", 4)
        self.assertEqual([p["parent_asin"] for p in most_popular], ["B", "A", "C", "D"])

        lowest_price = chatbot._rank_and_select_products(candidates, "LOWEST_PRICE", 4)
        self.assertEqual([p["parent_asin"] for p in lowest_price], ["C", "B", "A", "D"])

        recommended = chatbot._rank_and_select_products(candidates, "RECOMMENDED", 4)
        # D lacks ratings and has lowest semantic score so it ranks last; B's rating/popularity + high semantic ranks #1
        self.assertEqual(recommended[-1]["parent_asin"], "D")
        self.assertEqual(recommended[0]["parent_asin"], "B")

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c6_extract_requirements_receives_ranking_preference_without_filtering(
        self, mock_llm
    ):
        validator = AnswerabilityValidator()
        mock_llm.return_value = json.dumps({
            "is_comparison_query": False,
            "requested_attributes": [],
        })

        result = validator.extract_requirements(
            "Find the highest rated laptop for travel",
            ranking_preference="HIGHEST_RATED",
        )

        self.assertEqual(result["requested_attributes"], [])
        prompt = mock_llm.call_args[0][0]
        self.assertIn("DETECTED RANKING MODE", prompt)
        self.assertIn("HIGHEST_RATED", prompt)

    @patch("backend.main.generate_chatbot_response", return_value="Recommended options.")
    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c6_product_evidence_and_preferences_reach_step8_for_fresh_and_followup(
        self, mock_validator_llm, mock_gen
    ):
        chatbot = _mock_chatbot()
        p1 = _product(
            "S1",
            "Anker Travel Speaker",
            price="79.99",
            rating=4.8,
            rating_number=1200,
            score=0.91,
            description="Compact design with 24-hour battery life for travel.",
            features=["IPX7 waterproof", "24-hour playtime"],
            details={"Weight": "0.8 lbs"},
        )
        p2 = _product(
            "S2",
            "Budget Desk Speaker",
            price="29.99",
            rating=4.3,
            rating_number=300,
            score=0.82,
            description="Basic wired desk speaker.",
            features=["USB powered"],
            details={"Weight": "1.5 lbs"},
        )

        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics > Audio > Portable Speakers", "product_count": 30}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics > Audio > Portable Speakers"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(25))
        chatbot.retrieve.return_value = {
            "search_results": [{"similarity_score": 0.91}, {"similarity_score": 0.82}],
            "products": [
                {"metadata": {"parent_asin": "S1"}},
                {"metadata": {"parent_asin": "S2"}},
            ],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [dict(p1), dict(p2)],
            "total_matches": 2,
        }

        # Turn 1: fresh search with soft preference & RECOMMENDED ranking
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "best portable speaker for travel",
            "semantic_description": "portable Bluetooth speaker suitable for travel",
            "filters": {},
            "preferences": ["suitable for travel", "long battery life"],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        mock_validator_llm.side_effect = [
            json.dumps({"relevant_product_indices": [0, 1], "excluded_products": []}),
            json.dumps({"is_comparison_query": False, "requested_attributes": []}),
        ]

        fresh_res = chatbot.chat("What is the best speaker for travel?", top_k=2)

        self.assertEqual([p["parent_asin"] for p in fresh_res["products"]], ["S1", "S2"])
        self.assertIn("24-hour battery life", fresh_res["context"])
        self.assertIn("IPX7 waterproof", fresh_res["context"])
        self.assertIn("0.8 lbs", fresh_res["context"])
        self.assertIn("USER PREFERENCES", fresh_res["context"])
        self.assertEqual(mock_gen.call_args.kwargs["products"][0]["parent_asin"], "S1")

        # Turn 2: follow-up LOWEST_PRICE ranking on previous products
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FOLLOW_UP",
            "scope_status": "IN_SCOPE",
            "search_query": "cheapest of those speakers",
            "semantic_description": "cheapest speaker among previous results",
            "filters": {},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        mock_validator_llm.side_effect = [
            json.dumps({"is_comparison_query": False, "requested_attributes": []}),
        ]

        followup_res = chatbot.chat("Show the cheapest of those", top_k=2)
        self.assertEqual([p["parent_asin"] for p in followup_res["products"]], ["S2", "S1"])
        self.assertIn("Basic wired desk speaker", followup_res["context"])


if __name__ == "__main__":
    unittest.main()
