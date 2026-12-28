import json
import unittest
from unittest.mock import MagicMock, patch

from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.retrieval_systems.category_selector import CategorySelector


def _sample_product(asin, title, score=0.9):
    return {
        "parent_asin": asin,
        "title": title,
        "main_category": "Electronics",
        "categories": ["Electronics", "Speakers"],
        "price": "59.99",
        "average_rating": 4.6,
        "rating_number": 250,
        "store": "SoundBrand",
        "semantic_score": score,
    }


def _make_chatbot():
    chatbot = ProductChatbot.__new__(ProductChatbot)
    chatbot.memory = ConversationMemory(max_turns=5)
    chatbot.query_rewriter = MagicMock()
    chatbot.category_searcher = MagicMock()
    chatbot.category_selector = MagicMock()
    chatbot.metadata_retriever = MagicMock()
    chatbot.structured_retriever = MagicMock()
    chatbot.answerability_validator = MagicMock()
    chatbot.semantic_searcher = MagicMock()
    chatbot.semantic_searcher.index = MagicMock()
    chatbot.semantic_searcher.index.ntotal = 1000
    chatbot.retrieve = MagicMock()
    return chatbot


class TestBatch3P2CategorySelectorHandling(unittest.TestCase):

    @patch("backend.main.generate_chatbot_response", return_value="Found speakers.")
    def test_p2_category_selector_receives_rewritten_query_and_searcher_gets_semantic_description(
        self, mock_gen
    ):
        chatbot = _make_chatbot()
        p1 = _sample_product("S1", "JBL Bluetooth Speaker")

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FOLLOW_UP",
            "scope_status": "IN_SCOPE",
            "search_query": "affordable Bluetooth speakers",
            "semantic_description": "portable affordable wireless Bluetooth speakers with long battery life",
            "filters": {},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Audio | Bluetooth Speakers", "product_count": 30}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Audio | Bluetooth Speakers"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(25))
        chatbot.retrieve.return_value = {
            "search_results": [{"similarity_score": 0.9}],
            "products": [{"metadata": {"parent_asin": "S1"}}],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [p1],
            "total_matches": 1,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [0],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "No extra specs.",
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0],
            "product_coverage": [],
        }

        res = chatbot.chat("Show cheaper ones instead")

        chatbot.category_searcher.search.assert_called_once_with(
            "portable affordable wireless Bluetooth speakers with long battery life",
            top_k=60,
        )
        self.assertEqual(
            chatbot.category_selector.select_categories.call_args[0][0],
            "affordable Bluetooth speakers",
        )
        self.assertEqual(res["execution_branch"], "CATEGORY_SCOPED_SEMANTIC_SEARCH")
        mock_gen.assert_called_once()

    @patch("backend.retrieval_systems.category_selector.generate_response")
    def test_p2_category_selector_distinguishes_outcomes_and_supplies_counts(
        self, mock_llm
    ):
        selector = CategorySelector()
        candidates = [
            {"category_path": "Electronics | Laptops", "product_count": 42},
            {"category_path": "Electronics | Laptop Sleeves", "product_count": 9},
        ]

        # 1. Valid selection + category_counts present in prompt
        mock_llm.return_value = json.dumps({
            "selected_categories": ["Electronics | Laptops"]
        })
        self.assertEqual(
            selector.select_categories("laptops", candidates),
            ["Electronics | Laptops"],
        )
        prompt = mock_llm.call_args[0][0]
        self.assertIn("<category_counts>", prompt)
        self.assertIn("42", prompt)

        # 2. Genuine no match returns empty list []
        mock_llm.return_value = json.dumps({"selected_categories": []})
        self.assertEqual(selector.select_categories("rockets", candidates), [])

        # 3. API failure returns None
        mock_llm.side_effect = RuntimeError("timeout")
        self.assertIsNone(selector.select_categories("laptops", candidates))
        mock_llm.side_effect = None

        # 4. Invalid/incomplete JSON returns None
        mock_llm.return_value = "{not valid json"
        self.assertIsNone(selector.select_categories("laptops", candidates))

        mock_llm.return_value = json.dumps({"selected_categories": ["Not In Candidates"]})
        self.assertIsNone(selector.select_categories("laptops", candidates))

    @patch("backend.main.generate_chatbot_response", return_value="Global search result.")
    def test_p2_intended_global_fallback_on_empty_none_or_small_pool(
        self, mock_gen
    ):
        for label, selected, scoped_ids in [
            ("api_none", None, []),
            ("no_match_empty", [], []),
            ("small_pool", ["Electronics | Niche"], [0, 1, 2]),
        ]:
            with self.subTest(case=label):
                chatbot = _make_chatbot()
                p1 = _sample_product("L1", "Laptop 1")
                chatbot.query_rewriter.analyze_query.return_value = {
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "laptop",
                    "semantic_description": "laptop",
                    "filters": {},
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                }
                chatbot.category_searcher.search.return_value = [
                    {"category_path": "Electronics | Niche", "product_count": 3}
                ]
                chatbot.category_selector.select_categories.return_value = selected
                chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = scoped_ids
                chatbot.retrieve.return_value = {
                    "search_results": [{"similarity_score": 0.9}],
                    "products": [{"metadata": {"parent_asin": "L1"}}],
                    "cache": {"status": "MISS"},
                }
                chatbot.structured_retriever.filter_products.return_value = {
                    "products": [p1],
                    "total_matches": 1,
                }
                chatbot.answerability_validator.validate_product_relevance.return_value = {
                    "status": "SUCCESS",
                    "relevant_product_indices": [0],
                    "excluded_products": [],
                    "failed_batches": 0,
                    "total_batches": 1,
                    "failed_indices": [],
                }
                chatbot.answerability_validator.validate_answerability.return_value = {
                    "status": "ANSWERABLE",
                    "reason": "Ok",
                    "requested_attributes": [],
                    "conditioned_attributes": [],
                    "matching_product_indices": [0],
                    "product_coverage": [],
                }

                res = chatbot.chat("Find laptop", top_k=5)
                self.assertEqual(res["execution_branch"], "GLOBAL_SEMANTIC_SEARCH")
                self.assertIsNone(chatbot.retrieve.call_args.kwargs["allowed_vector_ids"])
                self.assertEqual([p["parent_asin"] for p in res["products"]], ["L1"])

    def test_p2_catalog_request_does_not_fall_back_globally_when_vector_ids_empty(
        self,
    ):
        chatbot = _make_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "smartwatch catalog",
            "semantic_description": "smartwatch product catalog",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Wearables | Smartwatches", "product_count": 5}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Wearables | Smartwatches"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = []

        res = chatbot.chat("Show smartwatch catalog")

        chatbot.retrieve.assert_not_called()
        self.assertEqual(res["products"], [])
        self.assertIn("couldn't retrieve any products", res["answer"].lower())


if __name__ == "__main__":
    unittest.main()
