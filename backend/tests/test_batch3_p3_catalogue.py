import unittest
from unittest.mock import MagicMock, patch

from backend.main import ProductChatbot
from backend.memory import ConversationMemory


def _catalog_product(i, price="99.99", rating=4.5, score=0.80):
    return {
        "parent_asin": f"CAT{i:03d}",
        "title": f"Laptop Model {i}",
        "main_category": "Computers",
        "categories": ["Electronics", "Computers", "Laptops"],
        "price": price,
        "average_rating": rating,
        "rating_number": 100 + i,
        "store": "CatalogBrand",
        "description": f"Specification profile for Laptop Model {i}.",
        "features": [f"Feature {i}"],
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


class TestBatch3P3CatalogueAndCategoryList(unittest.TestCase):

    @patch("backend.main.generate_chatbot_response", return_value="Showing top 20 laptops.")
    def test_p3_catalog_request_caps_over_20_candidates_and_preserves_evidence(
        self, mock_gen
    ):
        chatbot = _make_chatbot()
        candidates = [
            _catalog_product(
                i,
                price=str(300 + i),
                rating=4.0 + ((i % 10) * 0.1),
                score=0.95 - (i * 0.01),
            )
            for i in range(1, 31)
        ]

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "laptop catalog",
            "semantic_description": "laptops available in catalog",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Computers | Laptops", "product_count": 30}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Computers | Laptops"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(30))
        chatbot.retrieve.return_value = {
            "search_results": [
                {"similarity_score": p["semantic_score"]} for p in candidates
            ],
            "products": [
                {"metadata": {"parent_asin": p["parent_asin"]}} for p in candidates
            ],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [dict(p) for p in candidates],
            "total_matches": len(candidates),
        }
        # Exclude 5 candidates, leaving 25 (> 20 display cap)
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": list(range(25)),
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }

        res = chatbot.chat("List laptops in your catalog", top_k=5)

        self.assertEqual(len(res["products"]), 20)
        self.assertEqual(len(chatbot.memory.get_candidate_products()), 20)
        self.assertEqual(len(mock_gen.call_args.kwargs["products"]), 20)
        self.assertEqual(res["memory_product_count"], 20)
        self.assertIn("Matching retrieved products: 25", res["context"])
        self.assertIn("Showing 20 products:", res["context"])
        self.assertIn("Specification profile for Laptop Model", res["context"])

    def test_p3_catalog_request_relevance_validation_error(self):
        chatbot = _make_chatbot()
        candidates = [_catalog_product(1)]

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "laptop catalog",
            "semantic_description": "laptop catalog",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Computers | Laptops", "product_count": 10}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Computers | Laptops"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(10))
        chatbot.retrieve.return_value = {
            "search_results": [{"similarity_score": 0.9}],
            "products": [{"metadata": {"parent_asin": "CAT001"}}],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": candidates,
            "total_matches": 1,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "ERROR",
            "relevant_product_indices": [],
            "excluded_products": [],
            "failed_batches": 1,
            "total_batches": 1,
            "failed_indices": [0],
        }

        res = chatbot.chat("Show laptop catalog")
        self.assertEqual(res["products"], [])
        self.assertIn("validate product relevance", res["answer"].lower())

    def test_p3_empty_catalogue_retrieval_returns_empty_retrieval_message(self):
        chatbot = _make_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "laptops under $50",
            "semantic_description": "laptops priced under $50",
            "filters": {"max_price": 50.0, "max_price_inclusive": False},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Computers | Laptops", "product_count": 20}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Computers | Laptops"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(20))
        chatbot.retrieve.return_value = {
            "search_results": [{"similarity_score": 0.85}],
            "products": [{"metadata": {"parent_asin": "CAT001"}}],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [],
            "total_matches": 0,
        }

        res = chatbot.chat("Show me laptops under $50 in the catalog")
        self.assertEqual(res["products"], [])
        self.assertIn("couldn't retrieve any products", res["answer"].lower())

    def test_p3_category_selection_api_failure_for_category_list_and_catalog_request(
        self,
    ):
        for intent_type in ("CATEGORY_LIST", "CATALOG_REQUEST"):
            with self.subTest(intent_type=intent_type):
                chatbot = _make_chatbot()
                chatbot.query_rewriter.analyze_query.return_value = {
                    "intent_type": intent_type,
                    "scope_status": "IN_SCOPE",
                    "search_query": "speaker categories",
                    "semantic_description": "speaker product categories",
                    "filters": {},
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                }
                chatbot.category_searcher.search.return_value = [
                    {"category_path": "Electronics | Audio | Speakers", "product_count": 15}
                ]
                chatbot.category_selector.select_categories.return_value = None

                res = chatbot.chat("Show speaker catalog")
                chatbot.retrieve.assert_not_called()
                self.assertIn("temporary category selection error", res["answer"].lower())

    def test_p3_no_matching_categories_for_category_list_and_catalog_request(
        self,
    ):
        for intent_type, expected_phrase in [
            ("CATEGORY_LIST", "couldn't find matching product categories"),
            ("CATALOG_REQUEST", "couldn't retrieve any products"),
        ]:
            with self.subTest(intent_type=intent_type):
                chatbot = _make_chatbot()
                chatbot.query_rewriter.analyze_query.return_value = {
                    "intent_type": intent_type,
                    "scope_status": "IN_SCOPE",
                    "search_query": "submarine catalog",
                    "semantic_description": "nuclear submarines",
                    "filters": {},
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                }
                chatbot.category_searcher.search.return_value = [
                    {"category_path": "Toys | Bath Boats", "product_count": 4}
                ]
                chatbot.category_selector.select_categories.return_value = []

                res = chatbot.chat("Show submarine catalog")
                chatbot.retrieve.assert_not_called()
                self.assertIn(expected_phrase, res["answer"].lower())
                self.assertNotIn("temporary category selection error", res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="Constrained catalog.")
    def test_p3_successful_catalog_retrieval_with_constraints_and_ranking(
        self, mock_gen
    ):
        chatbot = _make_chatbot()
        p_acc = _catalog_product(1, price="25.00", rating=4.9, score=0.95)
        p_mid = _catalog_product(2, price="120.00", rating=4.4, score=0.90)
        p_top = _catalog_product(3, price="140.00", rating=4.9, score=0.85)

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "highest rated laptops under $150 rated at least 4.2",
            "semantic_description": "laptops rated 4.2+ under $150",
            "filters": {
                "max_price": 150.0,
                "max_price_inclusive": False,
                "min_rating": 4.2,
                "min_rating_inclusive": True,
            },
            "preferences": ["reliable build"],
            "ranking_preference": "HIGHEST_RATED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics | Computers | Laptops", "product_count": 20}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics | Computers | Laptops"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(25))
        chatbot.retrieve.return_value = {
            "search_results": [
                {"similarity_score": 0.95},
                {"similarity_score": 0.90},
                {"similarity_score": 0.85},
            ],
            "products": [
                {"metadata": {"parent_asin": "CAT001"}},
                {"metadata": {"parent_asin": "CAT002"}},
                {"metadata": {"parent_asin": "CAT003"}},
            ],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [dict(p_acc), dict(p_mid), dict(p_top)],
            "total_matches": 3,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [1, 2],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }

        res = chatbot.chat("Show highest rated laptops under $150 rated at least 4.2")

        filter_kwargs = chatbot.structured_retriever.filter_products.call_args.kwargs
        self.assertEqual(filter_kwargs["max_price"], 150.0)
        self.assertFalse(filter_kwargs["max_price_inclusive"])
        self.assertEqual(filter_kwargs["min_rating"], 4.2)
        self.assertTrue(filter_kwargs["min_rating_inclusive"])
        self.assertEqual(
            filter_kwargs["category_paths"],
            ["Electronics | Computers | Laptops"],
        )
        self.assertEqual(
            chatbot.answerability_validator.validate_product_relevance.call_args.kwargs["preferences"],
            ["reliable build"],
        )
        # HIGHEST_RATED puts CAT003 (4.9) before CAT002 (4.4)
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["CAT003", "CAT002"])
        self.assertEqual(
            res["selected_categories"],
            ["Electronics | Computers | Laptops"],
        )
        mock_gen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
