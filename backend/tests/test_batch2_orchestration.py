import json
import unittest
from unittest.mock import MagicMock, patch

from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator,
)
from backend.retrieval_systems.query_rewriter import (
    ConversationalQueryRewriter,
)


def _sample_product(
    asin,
    title,
    price="199.99",
    rating=4.5,
    rating_number=100,
    score=0.85,
    description="Reliable device",
    features=None,
    details=None,
):
    return {
        "parent_asin": asin,
        "title": title,
        "main_category": "Computers",
        "categories": ["Electronics", "Computers & Accessories", "Laptops"],
        "price": price,
        "average_rating": rating,
        "rating_number": rating_number,
        "store": "TestBrand",
        "description": description,
        "features": features if features is not None else [],
        "details": details if details is not None else {},
        "semantic_score": score,
    }


def _make_mock_chatbot():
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


class TestBatch2OrchestrationC4C5C8(unittest.TestCase):

    def _setup_scoped_products(self, chatbot, products):
        chatbot.category_searcher.search.return_value = [
            {
                "category_path": "Electronics > Computers > Laptops",
                "product_count": 50,
            }
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics > Computers > Laptops"
        ]
        chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(
            range(30)
        )
        chatbot.retrieve.return_value = {
            "search_results": [
                {"similarity_score": p.get("semantic_score", 0.8)}
                for p in products
            ],
            "products": [
                {"metadata": {"parent_asin": p["parent_asin"]}}
                for p in products
            ],
            "cache": {"status": "MISS"},
        }
        chatbot.structured_retriever.filter_products.return_value = {
            "products": list(products),
            "total_matches": len(products),
        }

    # --------------------------------------------------
    # C4: PRODUCT_DETAILS
    # --------------------------------------------------

    @patch("backend.main.generate_chatbot_response", return_value="Battery info unavailable for Item A.")
    def test_c4_product_details_with_previous_products_reuses_without_retrieval(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        prev_a = _sample_product("A1", "Laptop A", score=0.91)
        prev_b = _sample_product("B2", "Laptop B", score=0.75)
        chatbot.memory.add_turn("Find laptops", "Here they are", [prev_a, prev_b])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_DETAILS",
            "scope_status": "IN_SCOPE",
            "search_query": "Laptop A battery life",
            "semantic_description": "Laptop A battery life specs",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "NOT_ANSWERABLE",
            "reason": "Battery life unavailable.",
            "requested_attributes": ["battery_life"],
            "conditioned_attributes": [],
            "available_attributes": [],
            "missing_attributes": ["battery_life"],
            "matching_products": [],
            "matching_product_indices": [],
            "product_coverage": [
                {
                    "product_index": 0,
                    "product": "Laptop A",
                    "available_attributes": [],
                    "missing_attributes": ["battery_life"],
                    "extraction_failed_attributes": [],
                    "condition_results": {"battery_life": "MISSING"},
                },
                {
                    "product_index": 1,
                    "product": "Laptop B",
                    "available_attributes": [],
                    "missing_attributes": ["battery_life"],
                    "extraction_failed_attributes": [],
                    "condition_results": {"battery_life": "MISSING"},
                },
            ],
        }

        res = chatbot.chat("What is the battery life of the first one?")

        chatbot.retrieve.assert_not_called()
        chatbot.answerability_validator.validate_product_relevance.assert_not_called()
        self.assertEqual(len(res["products"]), 2)
        self.assertEqual(res["products"][0]["semantic_score"], 0.91)
        self.assertIn("ANSWERABILITY VALIDATION RESULTS", res["context"])
        mock_gen.assert_called_once()

    def test_c4_product_details_missing_previous_context_does_not_retrieve(self):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_DETAILS",
            "scope_status": "IN_SCOPE",
            "search_query": "previous laptop specs",
            "semantic_description": "previous laptop specifications",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }

        res = chatbot.chat("Tell me more about it")

        chatbot.retrieve.assert_not_called()
        self.assertEqual(res["products"], [])
        self.assertIn("no previous products", res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="MacBook Air M2 details.")
    def test_c4_product_details_standalone_retrieves_validates_and_updates_memory(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        p1 = _sample_product("MBA1", "Apple MacBook Air M2 16GB", score=0.95)
        p2 = _sample_product("CASE1", "MacBook Sleeve Case", score=0.80)
        self._setup_scoped_products(chatbot, [p1, p2])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_DETAILS",
            "scope_status": "IN_SCOPE",
            "search_query": "Apple MacBook Air M2",
            "semantic_description": "Apple MacBook Air M2 laptop details",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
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
            "reason": "No explicit product specifications require validation.",
            "is_comparison_query": False,
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0],
            "product_coverage": [],
        }

        res = chatbot.chat("Tell me about Apple MacBook Air M2", top_k=1)

        chatbot.retrieve.assert_called_once()
        chatbot.category_selector.select_categories.assert_called_once()
        self.assertEqual(
            chatbot.category_selector.select_categories.call_args[0][0],
            "Apple MacBook Air M2",
        )
        chatbot.answerability_validator.validate_product_relevance.assert_called_once()
        chatbot.answerability_validator.validate_answerability.assert_called_once()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["MBA1"])
        self.assertEqual(
            [p["parent_asin"] for p in chatbot.memory.get_candidate_products()],
            ["MBA1"],
        )
        mock_gen.assert_called_once()

    # --------------------------------------------------
    # C4: CONFIRMATION
    # --------------------------------------------------

    @patch("backend.main.generate_chatbot_response", return_value="Glad I could help!")
    def test_c4_confirmation_does_not_trigger_retrieval_and_preserves_memory(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        prev = _sample_product("P1", "Sony WH-1000XM5", score=0.92)
        chatbot.memory.add_turn("Find Sony headphones", "Here is one.", [prev])
        chatbot.memory.set_candidate_products([prev])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CONFIRMATION",
            "scope_status": "IN_SCOPE",
            "search_query": "confirmation",
            "semantic_description": "user confirmation",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }

        res = chatbot.chat("Okay, sounds good!")

        chatbot.retrieve.assert_not_called()
        chatbot.answerability_validator.validate_product_relevance.assert_not_called()
        chatbot.answerability_validator.validate_answerability.assert_not_called()
        self.assertEqual(res["answer"], "Glad I could help!")
        self.assertEqual(
            [p["parent_asin"] for p in chatbot.memory.get_latest_products()],
            ["P1"],
        )
        self.assertEqual(
            [p["parent_asin"] for p in chatbot.memory.get_candidate_products()],
            ["P1"],
        )
        mock_gen.assert_called_once()

    # --------------------------------------------------
    # C4: FOLLOW_UP
    # --------------------------------------------------

    @patch("backend.main.generate_chatbot_response", return_value="Sorted follow-up options.")
    def test_c4_followup_fresh_applies_relevance_ranking_and_updates_candidates(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        p1 = _sample_product("L1", "Laptop Stand", price="29.99", score=0.95)
        p2 = _sample_product("L2", "Acer Gaming Laptop", price="999.00", score=0.90)
        p3 = _sample_product("L3", "MSI Gaming Laptop", price="799.00", score=0.85)
        self._setup_scoped_products(chatbot, [p1, p2, p3])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FOLLOW_UP",
            "scope_status": "IN_SCOPE",
            "search_query": "cheaper gaming laptops",
            "semantic_description": "affordable gaming laptops",
            "filters": {},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [1, 2],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "No explicit spec validation.",
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0, 1],
            "product_coverage": [],
        }

        res = chatbot.chat("Show cheaper gaming laptops instead", top_k=1)

        chatbot.answerability_validator.validate_product_relevance.assert_called_once()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["L3"])
        self.assertEqual(
            [p["parent_asin"] for p in chatbot.memory.get_candidate_products()],
            ["L3"],
        )
        mock_gen.assert_called_once()

    @patch("backend.main.generate_chatbot_response", return_value="Follow-up on previous products.")
    def test_c4_followup_with_previous_products_preserves_semantic_score(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        prev1 = _sample_product("P1", "Speaker A", price="80.00", score=0.93)
        prev2 = _sample_product("P2", "Speaker B", price="60.00", score=0.71)
        chatbot.memory.add_turn("Find speakers", "Two speakers", [prev1, prev2])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FOLLOW_UP",
            "scope_status": "IN_SCOPE",
            "search_query": "sort previous speakers by price",
            "semantic_description": "lowest priced speakers from previous results",
            "filters": {},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "No specs needed.",
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0, 1],
            "product_coverage": [],
        }

        res = chatbot.chat("Sort those by lowest price", top_k=2)

        chatbot.retrieve.assert_not_called()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["P2", "P1"])
        self.assertEqual(res["products"][0]["semantic_score"], 0.71)
        self.assertEqual(res["products"][1]["semantic_score"], 0.93)
        mock_gen.assert_called_once()

    # --------------------------------------------------
    # C4: PRODUCT_COMPARISON (standalone & missing/mandatory coverage)
    # --------------------------------------------------

    @patch("backend.main.generate_chatbot_response", return_value="Comparison ready.")
    def test_c4_standalone_comparison_retrieves_named_products(self, mock_gen):
        chatbot = _make_mock_chatbot()
        sony = _sample_product("S1", "Sony SRS-XB40 Bluetooth Speaker", score=0.92)
        jbl = _sample_product("J1", "JBL Flip 4 Bluetooth Speaker", score=0.90)
        self._setup_scoped_products(chatbot, [sony, jbl])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_COMPARISON",
            "scope_status": "IN_SCOPE",
            "search_query": "Sony SRS-XB40 JBL Flip 4 Bluetooth Speaker",
            "semantic_description": "Compare Sony SRS-XB40 and JBL Flip 4 Bluetooth speakers",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [0, 1],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "Comparison products retained.",
            "is_comparison_query": True,
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0, 1],
            "product_coverage": [],
        }

        res = chatbot.chat("Compare Sony XB40 and JBL Flip 4")

        chatbot.retrieve.assert_called_once()
        chatbot.answerability_validator.validate_product_relevance.assert_called_once()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["S1", "J1"])
        mock_gen.assert_called_once()

    @patch("backend.main.generate_chatbot_response", return_value="Comparison with missing unconditioned attribute.")
    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c4_c7_comparison_preserves_missing_unconditioned_excludes_failed_mandatory(
        self, mock_validator_llm, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        chatbot.answerability_validator = AnswerabilityValidator()

        p0 = _sample_product(
            "L1",
            "Dell XPS 15 16GB RAM",
            description="16GB RAM, battery life 10 hours",
            score=0.95,
        )
        p1 = _sample_product(
            "L2",
            "Lenovo ThinkPad 16GB RAM",
            description="16GB RAM lightweight laptop",
            score=0.90,
        )
        p2 = _sample_product(
            "L3",
            "Budget Chromebook 8GB RAM",
            description="8GB RAM, battery life 8 hours",
            score=0.85,
        )
        chatbot.memory.add_turn("laptops", "options", [p0, p1, p2])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_COMPARISON",
            "scope_status": "IN_SCOPE",
            "search_query": "compare laptops with 16GB RAM by battery life",
            "semantic_description": "compare laptops with 16GB RAM on battery life",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }

        req_payload = {
            "is_comparison_query": True,
            "requested_attributes": [
                {
                    "attribute": "ram_capacity_gb",
                    "evidence_terms": ["16GB RAM"],
                    "condition": {"operator": ">=", "value": 16, "unit": "GB"},
                },
                {
                    "attribute": "battery_life",
                    "evidence_terms": ["battery life", "hours"],
                    "condition": None,
                },
            ],
        }
        ext_payload = {
            "products": [
                {
                    "index": 0,
                    "attributes": {
                        "ram_capacity_gb": {
                            "available": True,
                            "values": [
                                {"value": 16, "unit": "GB", "evidence": "16GB RAM"}
                            ],
                        },
                        "battery_life": {
                            "available": True,
                            "values": [
                                {
                                    "claim_type": "EXACT",
                                    "value": 10,
                                    "unit": "hours",
                                    "evidence": "battery life 10 hours",
                                }
                            ],
                        },
                    },
                },
                {
                    "index": 1,
                    "attributes": {
                        "ram_capacity_gb": {
                            "available": True,
                            "values": [
                                {"value": 16, "unit": "GB", "evidence": "16GB RAM"}
                            ],
                        },
                        "battery_life": {
                            "available": False,
                        },
                    },
                },
                {
                    "index": 2,
                    "attributes": {
                        "ram_capacity_gb": {
                            "available": True,
                            "values": [
                                {"value": 8, "unit": "GB", "evidence": "8GB RAM"}
                            ],
                        },
                        "battery_life": {
                            "available": True,
                            "values": [
                                {
                                    "claim_type": "EXACT",
                                    "value": 8,
                                    "unit": "hours",
                                    "evidence": "battery life 8 hours",
                                }
                            ],
                        },
                    },
                },
            ]
        }
        mock_validator_llm.side_effect = [
            json.dumps(req_payload),
            json.dumps(ext_payload),
        ]

        res = chatbot.chat("Compare these 16GB RAM laptops by battery life")

        self.assertEqual([p["parent_asin"] for p in res["products"]], ["L1", "L2"])
        self.assertTrue(res["answerability"]["is_comparison_query"])
        self.assertIn("battery_life", res["answerability"]["available_attributes"])
        self.assertEqual(
            res["answerability"]["product_coverage"][1]["condition_results"]["battery_life"],
            "MISSING",
        )
        mock_gen.assert_called_once()

    # --------------------------------------------------
    # C4: CATEGORY_LIST & CATALOG_REQUEST
    # --------------------------------------------------

    @patch("backend.main.generate_chatbot_response", return_value="Here are the categories.")
    def test_c4_category_list_avoids_retrieval_and_uses_rewritten_query(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATEGORY_LIST",
            "scope_status": "IN_SCOPE",
            "search_query": "audio and speaker categories",
            "semantic_description": "audio speakers headphones categories",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics > Audio > Bluetooth Speakers", "product_count": 42}
        ]
        chatbot.category_selector.select_categories.return_value = [
            "Electronics > Audio > Bluetooth Speakers"
        ]

        res = chatbot.chat("Show me what speaker categories you have")

        chatbot.retrieve.assert_not_called()
        chatbot.structured_retriever.filter_products.assert_not_called()
        self.assertEqual(
            chatbot.category_selector.select_categories.call_args[0][0],
            "audio and speaker categories",
        )
        self.assertEqual(res["products"], [])
        self.assertEqual(
            res["selected_categories"],
            ["Electronics > Audio > Bluetooth Speakers"],
        )
        self.assertEqual(mock_gen.call_args.kwargs["products"], [])

    def test_c4_category_list_empty_match_is_distinct_from_api_failure(self):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATEGORY_LIST",
            "scope_status": "IN_SCOPE",
            "search_query": "spaceship categories",
            "semantic_description": "spaceship categories",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = []
        chatbot.category_selector.select_categories.return_value = []

        res = chatbot.chat("List spaceship categories")

        self.assertIn("couldn't find matching product categories", res["answer"].lower())
        self.assertNotIn("temporary category selection error", res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="Filtered catalog.")
    def test_c4_catalog_request_applies_relevance_filters_ranking_and_caps_subset(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        p_irrel = _sample_product("I1", "Speaker Cable", price="15.00", score=0.95)
        p_high = _sample_product("S1", "JBL Clip", price="79.00", score=0.90)
        p_low = _sample_product("S2", "Anker Soundcore", price="39.00", score=0.85)
        self._setup_scoped_products(chatbot, [p_irrel, p_high, p_low])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATALOG_REQUEST",
            "scope_status": "IN_SCOPE",
            "search_query": "Bluetooth speakers under $100",
            "semantic_description": "portable Bluetooth speakers under $100",
            "filters": {"max_price": 100.0},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [1, 2],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }

        res = chatbot.chat("Show me Bluetooth speakers under $100", top_k=1)

        self.assertEqual(
            chatbot.structured_retriever.filter_products.call_args.kwargs["max_price"],
            100.0,
        )
        chatbot.answerability_validator.validate_product_relevance.assert_called_once()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["S2", "S1"])
        mock_gen.assert_called_once()

    # --------------------------------------------------
    # C5: Clarification, Preferences & Error States
    # --------------------------------------------------

    def test_c5_in_scope_clarification_needed_returns_gemini_message_without_retrieval(
        self
    ):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "laptop",
            "semantic_description": "laptop",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": True,
            "clarification_message": "What budget or primary use do you have in mind for the laptop?",
        }

        res = chatbot.chat("I need a laptop")

        chatbot.retrieve.assert_not_called()
        self.assertTrue(res["clarification_needed"])
        self.assertEqual(
            res["answer"],
            "What budget or primary use do you have in mind for the laptop?",
        )

    def test_c5_ambiguous_returns_gemini_clarification_message(self):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "AMBIGUOUS",
            "search_query": "apple",
            "semantic_description": "apple",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": True,
            "clarification_message": "Are you looking for MacBook laptops, iPads, or Apple accessories?",
        }

        res = chatbot.chat("Show me Apple")

        chatbot.retrieve.assert_not_called()
        self.assertEqual(
            res["answer"],
            "Are you looking for MacBook laptops, iPads, or Apple accessories?",
        )

    @patch("backend.retrieval_systems.query_rewriter.generate_response")
    def test_c5_api_failure_returns_error_not_ambiguous_and_blocks_retrieval(
        self, mock_rewriter_llm
    ):
        mock_rewriter_llm.side_effect = RuntimeError("Gemini outage")
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter = ConversationalQueryRewriter()

        res = chatbot.chat("Find gaming laptops")

        chatbot.retrieve.assert_not_called()
        self.assertEqual(res["scope_status"], "ERROR")
        self.assertFalse(res["clarification_needed"])
        self.assertIn("temporary query analysis error", res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="Travel-friendly options.")
    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c5_preferences_propagate_without_becoming_mandatory_filters(
        self, mock_validator_llm, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        chatbot.answerability_validator = AnswerabilityValidator()

        p1 = _sample_product("L1", "ASUS Zenbook 14", score=0.90)
        self._setup_scoped_products(chatbot, [p1])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "travel laptop",
            "semantic_description": "portable travel laptop",
            "filters": {},
            "preferences": ["good for travel", "quiet fan"],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }

        mock_validator_llm.side_effect = [
            json.dumps({"relevant_product_indices": [0], "excluded_products": []}),
            json.dumps({"is_comparison_query": False, "requested_attributes": []}),
        ]

        res = chatbot.chat("Recommend a laptop good for travel with a quiet fan")

        filter_kwargs = chatbot.structured_retriever.filter_products.call_args.kwargs
        self.assertEqual(set(filter_kwargs.keys()), {"product_ids", "limit"})

        relevance_prompt = mock_validator_llm.call_args_list[0][0][0]
        self.assertIn("<user_preferences>", relevance_prompt)
        self.assertIn("good for travel", relevance_prompt)
        self.assertEqual(res["preferences"], ["good for travel", "quiet fan"])
        self.assertIn("USER PREFERENCES", res["context"])
        mock_gen.assert_called_once()

    @patch("backend.retrieval_systems.query_rewriter.generate_response")
    def test_c5_raw_ampersand_preserved_in_cache_and_fallback_escaped_in_prompt(
        self, mock_rewriter_llm
    ):
        rewriter = ConversationalQueryRewriter()
        mock_rewriter_llm.return_value = json.dumps({
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "Barnes & Noble tablet",
            "semantic_description": "Barnes & Noble e-reader tablet",
            "filters": {
                "min_price": None,
                "max_price": None,
                "min_price_inclusive": True,
                "max_price_inclusive": True,
                "min_rating": None,
                "max_rating": None,
                "min_rating_inclusive": True,
                "max_rating_inclusive": True,
            },
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        })

        res1 = rewriter.analyze_query("Barnes & Noble tablet", "User: A & B")
        res2 = rewriter.analyze_query("Barnes & Noble tablet", "User: A & B")

        self.assertEqual(mock_rewriter_llm.call_count, 1)
        prompt = mock_rewriter_llm.call_args[0][0]
        self.assertIn("Barnes &amp; Noble tablet", prompt)
        self.assertIn("User: A &amp; B", prompt)
        self.assertEqual(res1, res2)

        mock_rewriter_llm.return_value = None
        fallback_res = rewriter.analyze_query("A & B speakers", "")
        self.assertEqual(fallback_res["scope_status"], "ERROR")
        self.assertEqual(fallback_res["search_query"], "A & B speakers")
        self.assertEqual(fallback_res["semantic_description"], "A & B speakers")

    # --------------------------------------------------
    # C8: Step 8 Failure Ordering & Reachability
    # --------------------------------------------------

    def test_c8_category_selection_api_failure_returns_category_error(self):
        chatbot = _make_mock_chatbot()
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "CATEGORY_LIST",
            "scope_status": "IN_SCOPE",
            "search_query": "laptop categories",
            "semantic_description": "laptop categories",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.category_searcher.search.return_value = [
            {"category_path": "Electronics > Laptops", "product_count": 10}
        ]
        chatbot.category_selector.select_categories.return_value = None

        res = chatbot.chat("List laptop categories")
        self.assertIn("temporary category selection error", res["answer"].lower())

    def test_c8_catalog_request_category_selection_api_failure_returns_category_error(
        self,
    ):
        chatbot = _make_mock_chatbot()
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
            {"category_path": "Electronics > Laptops", "product_count": 10}
        ]
        chatbot.category_selector.select_categories.return_value = None

        res = chatbot.chat("Show me the laptop catalog")
        chatbot.retrieve.assert_not_called()
        self.assertIn("temporary category selection error", res["answer"].lower())

    def test_c8_global_fallback_does_not_mask_downstream_failures_after_category_error(
        self,
    ):
        def _setup_global_fallback(products):
            chatbot = _make_mock_chatbot()
            chatbot.query_rewriter.analyze_query.return_value = {
                "intent_type": "PRODUCT_SEARCH",
                "scope_status": "IN_SCOPE",
                "search_query": "gaming laptop 32GB RAM",
                "semantic_description": "gaming laptop 32GB RAM",
                "filters": {},
                "preferences": [],
                "ranking_preference": "RECOMMENDED",
                "uses_previous_products": False,
                "clarification_needed": False,
                "clarification_message": None,
            }
            chatbot.category_searcher.search.return_value = []
            chatbot.category_selector.select_categories.return_value = None
            chatbot.retrieve.return_value = {
                "search_results": [
                    {"similarity_score": 0.9} for _ in products
                ],
                "products": [
                    {"metadata": {"parent_asin": p["parent_asin"]}}
                    for p in products
                ],
                "cache": {"status": "MISS"},
            }
            chatbot.structured_retriever.filter_products.return_value = {
                "products": list(products),
                "total_matches": len(products),
            }
            return chatbot

        # 1. Global fallback retrieves candidates, then relevance validation fails.
        chatbot = _setup_global_fallback([_sample_product("L1", "Laptop 1")])
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "ERROR",
            "relevant_product_indices": [],
            "excluded_products": [],
            "failed_batches": 1,
            "total_batches": 1,
            "failed_indices": [0],
        }
        res_rel = chatbot.chat("Find gaming laptops")
        self.assertEqual(res_rel["execution_branch"], "GLOBAL_SEMANTIC_SEARCH")
        self.assertIn("validate product relevance", res_rel["answer"].lower())

        # 2. Global fallback retrieves candidates, then answerability extraction fails.
        chatbot = _setup_global_fallback([_sample_product("L1", "Laptop 1")])
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [0],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": None,
            "reason": "Extraction failed.",
            "requested_attributes": ["ram_capacity_gb"],
            "conditioned_attributes": ["ram_capacity_gb"],
            "matching_product_indices": [],
            "product_coverage": [],
        }
        res_ext = chatbot.chat("Find laptops with 32GB RAM")
        self.assertIn("verify the requested product specifications", res_ext["answer"].lower())

        # 3. Global fallback retrieves candidates, then mandatory conditions reject all.
        chatbot = _setup_global_fallback([_sample_product("L1", "Laptop 8GB")])
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "SUCCESS",
            "relevant_product_indices": [0],
            "excluded_products": [],
            "failed_batches": 0,
            "total_batches": 1,
            "failed_indices": [],
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "NOT_ANSWERABLE",
            "reason": "Mandatory condition failed.",
            "requested_attributes": ["ram_capacity_gb"],
            "conditioned_attributes": ["ram_capacity_gb"],
            "matching_product_indices": [],
            "product_coverage": [],
        }
        res_mand = chatbot.chat("Find laptops with 32GB RAM")
        self.assertIn("mandatory conditions", res_mand["answer"].lower())

        # 4. Global fallback runs and dataset genuinely returns no candidates.
        chatbot = _setup_global_fallback([])
        res_empty = chatbot.chat("Find nonexistent quantum toaster")
        self.assertIn("couldn't retrieve any products", res_empty["answer"].lower())

    def test_c8_relevance_error_returns_temporary_validation_error(self):
        chatbot = _make_mock_chatbot()
        p1 = _sample_product("L1", "Laptop 1")
        self._setup_scoped_products(chatbot, [p1])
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
        chatbot.answerability_validator.validate_product_relevance.return_value = {
            "status": "ERROR",
            "relevant_product_indices": [],
            "excluded_products": [],
            "failed_batches": 1,
            "total_batches": 1,
            "failed_indices": [0],
        }

        res = chatbot.chat("Find laptops")
        self.assertIn("validate product relevance", res["answer"].lower())

    def test_c8_comparison_extraction_error_returns_validation_error(self):
        chatbot = _make_mock_chatbot()
        p1 = _sample_product("L1", "Laptop 1")
        chatbot.memory.add_turn("laptop", "ok", [p1])
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_COMPARISON",
            "scope_status": "IN_SCOPE",
            "search_query": "compare laptop 16GB RAM",
            "semantic_description": "compare laptop 16GB RAM",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": None,
            "reason": "Extraction failed.",
            "requested_attributes": ["ram_capacity_gb"],
            "conditioned_attributes": ["ram_capacity_gb"],
            "matching_product_indices": [],
            "product_coverage": [],
        }

        res = chatbot.chat("Compare them on 16GB RAM")
        self.assertIn("temporary validation error", res["answer"].lower())
        self.assertNotIn("no products available to compare", res["answer"].lower())

    def test_c8_mandatory_failure_vs_genuine_empty_retrieval(self):
        chatbot = _make_mock_chatbot()
        p1 = _sample_product("L1", "Laptop 8GB")
        self._setup_scoped_products(chatbot, [p1])
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "laptop 32GB RAM",
            "semantic_description": "laptop with 32GB RAM",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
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
            "status": "NOT_ANSWERABLE",
            "reason": "Mandatory condition failed.",
            "requested_attributes": ["ram_capacity_gb"],
            "conditioned_attributes": ["ram_capacity_gb"],
            "matching_product_indices": [],
            "product_coverage": [],
        }

        mandatory_res = chatbot.chat("Find laptops with 32GB RAM")
        self.assertIn("mandatory conditions", mandatory_res["answer"].lower())

        chatbot.retrieve.return_value = {
            "search_results": [],
            "products": [],
            "cache": {"status": "MISS"},
        }
        empty_res = chatbot.chat("Find nonexistent quantum toaster")
        self.assertIn("couldn't retrieve any products", empty_res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="Filtered previous options.")
    def test_c4_filtered_previous_product_reuse_preserves_semantic_score(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        prev1 = _sample_product("P1", "Speaker Pro", price="250.00", score=0.94)
        prev2 = _sample_product("P2", "Speaker Lite", price="120.00", score=0.81)
        prev3 = _sample_product("P3", "Speaker Mini", price="80.00", score=0.67)

        filtered_row_p2 = dict(prev2)
        filtered_row_p2.pop("semantic_score", None)
        filtered_row_p3 = dict(prev3)
        filtered_row_p3.pop("semantic_score", None)

        chatbot.structured_retriever.filter_products.return_value = {
            "products": [dict(filtered_row_p3), dict(filtered_row_p2)],
            "total_matches": 2,
        }

        reused, structured = chatbot._reuse_previous_products(
            previous_products=[prev1, prev2, prev3],
            filters={"max_price": 150.0, "max_price_inclusive": True},
            candidate_limit=100,
        )

        filter_kwargs = chatbot.structured_retriever.filter_products.call_args.kwargs
        self.assertEqual(filter_kwargs["max_price"], 150.0)
        self.assertTrue(filter_kwargs["max_price_inclusive"])
        self.assertEqual(filter_kwargs["product_ids"], ["P1", "P2", "P3"])
        self.assertEqual(structured["total_matches"], 2)
        self.assertEqual([p["parent_asin"] for p in reused], ["P2", "P3"])
        self.assertEqual([p["semantic_score"] for p in reused], [0.81, 0.67])

        chatbot.memory.add_turn("Find speakers", "Options", [prev1, prev2, prev3])
        chatbot.structured_retriever.filter_products.return_value = {
            "products": [dict(filtered_row_p3), dict(filtered_row_p2)],
            "total_matches": 2,
        }
        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FILTER_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "previous speakers under $150",
            "semantic_description": "previous speakers under $150",
            "filters": {"max_price": 150.0, "max_price_inclusive": True},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "No extra spec filters.",
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0, 1],
            "product_coverage": [],
        }

        res = chatbot.chat("Filter those under $150")
        chatbot.retrieve.assert_not_called()
        self.assertEqual(
            sorted((p["parent_asin"], p["semantic_score"]) for p in res["products"]),
            [("P2", 0.81), ("P3", 0.67)],
        )
        mock_gen.assert_called_once()

    @patch("backend.main.generate_chatbot_response", return_value="Candidate fallback products.")
    def test_c4_candidate_product_fallback_reuses_without_retrieval(
        self, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        cand_a = _sample_product("C1", "Candidate Laptop A", price="700.00", score=0.89)
        cand_b = _sample_product("C2", "Candidate Laptop B", price="900.00", score=0.77)

        chatbot.memory.add_turn("List categories", "Categories shown", products=[])
        chatbot.memory.set_candidate_products([cand_a, cand_b])
        self.assertEqual(chatbot.memory.get_latest_products(), [])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "FOLLOW_UP",
            "scope_status": "IN_SCOPE",
            "search_query": "sort candidate laptops by lowest price",
            "semantic_description": "sort candidate laptops by price",
            "filters": {},
            "preferences": [],
            "ranking_preference": "LOWEST_PRICE",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }
        chatbot.answerability_validator.validate_answerability.return_value = {
            "status": "ANSWERABLE",
            "reason": "No spec conditions.",
            "requested_attributes": [],
            "conditioned_attributes": [],
            "matching_product_indices": [0, 1],
            "product_coverage": [],
        }

        res = chatbot.chat("Show the cheaper one from those candidates")

        chatbot.retrieve.assert_not_called()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["C1", "C2"])
        self.assertEqual([p["semantic_score"] for p in res["products"]], [0.89, 0.77])
        mock_gen.assert_called_once()

    def test_c4_missing_previous_context_across_intents_does_not_retrieve(self):
        expected_phrases = {
            "PRODUCT_SEARCH": "no previous products",
            "FILTER_SEARCH": "no previous products",
            "FOLLOW_UP": "no previous products",
            "PRODUCT_COMPARISON": "no products available to compare",
        }
        for intent_type, expected_phrase in expected_phrases.items():
            with self.subTest(intent_type=intent_type):
                chatbot = _make_mock_chatbot()
                chatbot.query_rewriter.analyze_query.return_value = {
                    "intent_type": intent_type,
                    "scope_status": "IN_SCOPE",
                    "search_query": "follow up on previous products",
                    "semantic_description": "follow up on previous products",
                    "filters": {},
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": True,
                    "clarification_needed": False,
                    "clarification_message": None,
                }

                res = chatbot.chat("Check the previous ones")

                chatbot.retrieve.assert_not_called()
                self.assertEqual(res["products"], [])
                self.assertIn(expected_phrase, res["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="16GB RAM laptop details.")
    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c4_product_details_standalone_enforces_mandatory_conditions(
        self, mock_validator_llm, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        chatbot.answerability_validator = AnswerabilityValidator()

        p_sat = _sample_product(
            "L1", "Dell XPS 15 16GB RAM", description="16GB RAM laptop", score=0.95
        )
        p_fail = _sample_product(
            "L2", "Acer Aspire 8GB RAM", description="8GB RAM laptop", score=0.90
        )
        p_ext_fail = _sample_product(
            "L3", "Lenovo IdeaPad Pro", description="AMD Ryzen laptop", score=0.85
        )
        self._setup_scoped_products(chatbot, [p_sat, p_fail, p_ext_fail])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_DETAILS",
            "scope_status": "IN_SCOPE",
            "search_query": "Dell laptop 16GB RAM",
            "semantic_description": "Dell laptop with 16GB RAM details",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        }

        req_payload = {
            "is_comparison_query": False,
            "requested_attributes": [
                {
                    "attribute": "ram_capacity_gb",
                    "evidence_terms": ["16GB RAM"],
                    "condition": {"operator": ">=", "value": 16, "unit": "GB"},
                }
            ],
        }
        mock_validator_llm.side_effect = [
            json.dumps({"relevant_product_indices": [0, 1, 2], "excluded_products": []}),
            json.dumps(req_payload),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 16, "unit": "GB", "evidence": "16GB RAM"}
                                ],
                            }
                        },
                    },
                    {
                        "index": 1,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 8, "unit": "GB", "evidence": "8GB RAM"}
                                ],
                            }
                        },
                    },
                    {
                        "index": 2,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": "invalid", "unit": "GB", "evidence": "AMD Ryzen"}
                                ],
                            }
                        },
                    },
                ]
            }),
        ]

        res = chatbot.chat("Tell me about laptops with at least 16GB RAM")

        chatbot.retrieve.assert_called_once()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["L1"])
        mock_gen.assert_called_once()

        # Total extraction failure on PRODUCT_DETAILS fails closed (not treated as match)
        self._setup_scoped_products(chatbot, [p_ext_fail])
        mock_validator_llm.side_effect = [
            json.dumps({"relevant_product_indices": [0], "excluded_products": []}),
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "processor",
                        "evidence_terms": ["AMD"],
                        "condition": {"operator": "==", "value": "AMD"},
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "processor": {"available": True, "value": 123}
                        },
                    }
                ]
            }),
        ]
        res_ext = chatbot.chat("Tell me about the AMD laptop")
        self.assertEqual(res_ext["products"], [])
        self.assertIsNone(res_ext["answerability"]["status"])
        self.assertIn("verify the requested product specifications", res_ext["answer"].lower())

    @patch("backend.main.generate_chatbot_response", return_value="Filtered previous 16GB RAM laptop.")
    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c4_product_details_previous_products_enforces_mandatory_conditions(
        self, mock_validator_llm, mock_gen
    ):
        chatbot = _make_mock_chatbot()
        chatbot.answerability_validator = AnswerabilityValidator()

        p_sat = _sample_product(
            "L1", "MacBook Pro 16GB RAM", description="16GB RAM, SSD", score=0.95
        )
        p_fail = _sample_product(
            "L2", "MacBook Air 8GB RAM", description="8GB RAM, SSD", score=0.88
        )
        p_ext_fail = _sample_product(
            "L3", "Surface Laptop", description="16GB RAM, SSD", score=0.79
        )
        chatbot.memory.add_turn("laptops", "options", [p_sat, p_fail, p_ext_fail])

        chatbot.query_rewriter.analyze_query.return_value = {
            "intent_type": "PRODUCT_DETAILS",
            "scope_status": "IN_SCOPE",
            "search_query": "previous laptop with 16GB RAM",
            "semantic_description": "previous laptop with 16GB RAM details",
            "filters": {},
            "preferences": [],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": True,
            "clarification_needed": False,
            "clarification_message": None,
        }

        mock_validator_llm.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "ram_capacity_gb",
                        "evidence_terms": ["16GB RAM"],
                        "condition": {"operator": ">=", "value": 16, "unit": "GB"},
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 16, "unit": "GB", "evidence": "16GB RAM"}
                                ],
                            }
                        },
                    },
                    {
                        "index": 1,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 8, "unit": "GB", "evidence": "8GB RAM"}
                                ],
                            }
                        },
                    },
                    {
                        "index": 2,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": "malformed",
                            }
                        },
                    },
                ]
            }),
        ]

        res = chatbot.chat("Tell me details of the one with at least 16GB RAM")

        chatbot.retrieve.assert_not_called()
        self.assertEqual([p["parent_asin"] for p in res["products"]], ["L1"])
        self.assertEqual(res["products"][0]["semantic_score"], 0.95)
        mock_gen.assert_called_once()


class TestBatch2ComparisonValidatorC7(unittest.TestCase):

    def setUp(self):
        self.validator = AnswerabilityValidator()

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c7_comparison_with_mandatory_conditions_validates(self, mock_llm):
        products = [
            _sample_product("L1", "Laptop 16GB", description="16GB RAM"),
            _sample_product("L2", "Laptop 8GB", description="8GB RAM"),
        ]
        mock_llm.side_effect = [
            json.dumps({
                "is_comparison_query": True,
                "requested_attributes": [
                    {
                        "attribute": "ram_capacity_gb",
                        "evidence_terms": ["16GB RAM"],
                        "condition": {"operator": ">=", "value": 16, "unit": "GB"},
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 16, "unit": "GB", "evidence": "16GB RAM"}
                                ],
                            }
                        },
                    },
                    {
                        "index": 1,
                        "attributes": {
                            "ram_capacity_gb": {
                                "available": True,
                                "values": [
                                    {"value": 8, "unit": "GB", "evidence": "8GB RAM"}
                                ],
                            }
                        },
                    },
                ]
            }),
        ]

        res = self.validator.validate_answerability(
            "Compare laptops with at least 16GB RAM",
            products,
        )

        self.assertTrue(res["is_comparison_query"])
        self.assertEqual(res["matching_product_indices"], [0])
        self.assertEqual(res["non_matching_products"], ["Laptop 8GB"])
        self.assertEqual(res["conditioned_attributes"], ["ram_capacity_gb"])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c7_comparison_without_requirements_uses_shortcut(self, mock_llm):
        products = [
            _sample_product("L1", "Laptop A"),
            _sample_product("L2", "Laptop B"),
        ]
        mock_llm.return_value = json.dumps({
            "is_comparison_query": True,
            "requested_attributes": [],
        })

        res = self.validator.validate_answerability("Compare these two laptops", products)

        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(res["status"], "ANSWERABLE")
        self.assertTrue(res["is_comparison_query"])
        self.assertEqual(res["matching_product_indices"], [0, 1])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c7_comparison_partial_extraction_failure_preserves_flag(self, mock_llm):
        products = [
            _sample_product("L1", "Laptop A", description="SSD storage"),
            _sample_product("L2", "Laptop B", description="SSD storage"),
        ]
        mock_llm.side_effect = [
            json.dumps({
                "is_comparison_query": True,
                "requested_attributes": [
                    {
                        "attribute": "storage_type",
                        "evidence_terms": ["SSD"],
                        "condition": {"operator": "==", "value": "SSD"},
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "storage_type": {
                                "available": True,
                                "value": "SSD",
                                "satisfies_condition": True,
                                "evidence": "SSD storage",
                            }
                        },
                    },
                    {
                        "index": 1,
                        "attributes": {
                            "storage_type": {
                                "available": True,
                                "value": 123,
                                "evidence": "SSD storage",
                            }
                        },
                    },
                ]
            }),
        ]

        res = self.validator.validate_answerability("Compare SSD laptops", products)

        self.assertTrue(res["is_comparison_query"])
        self.assertEqual(res["status"], "PARTIALLY_ANSWERABLE")
        self.assertEqual(res["matching_product_indices"], [0])
        self.assertEqual(res["extraction_failed_products"], ["Laptop B"])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_c7_boolean_condition_not_counted_as_numerical(self, mock_llm):
        products = [
            _sample_product("L1", "Touchscreen Laptop", description="Touchscreen display"),
        ]
        mock_llm.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "touchscreen",
                        "evidence_terms": ["Touchscreen"],
                        "condition": {"operator": "==", "value": True},
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "touchscreen": {
                                "available": True,
                                "value": True,
                                "satisfies_condition": True,
                                "evidence": "Touchscreen display",
                            }
                        },
                    }
                ]
            }),
        ]

        res = self.validator.validate_answerability("Find touchscreen laptops", products)

        self.assertFalse(res["has_numerical_conditions"])
        self.assertEqual(res["matching_product_indices"], [0])


if __name__ == "__main__":
    unittest.main()
