import json
import unittest
from unittest.mock import patch

from backend.llm.prompt_template import build_prompt
from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator,
)
from backend.retrieval_systems.category_selector import CategorySelector
from backend.retrieval_systems.query_rewriter import (
    ConversationalQueryRewriter,
)


class TestBatch3P1PromptGeneralization(unittest.TestCase):

    @patch("backend.retrieval_systems.query_rewriter.generate_response")
    def test_p1_query_understanding_general_across_non_laptop_domains(
        self, mock_gen
    ):
        rewriter = ConversationalQueryRewriter()
        mock_gen.return_value = json.dumps({
            "intent_type": "PRODUCT_SEARCH",
            "scope_status": "IN_SCOPE",
            "search_query": "espresso machine with stainless steel boiler",
            "semantic_description": "Home espresso machine with stainless steel boiler",
            "filters": {
                "min_price": None,
                "max_price": 600.0,
                "min_price_inclusive": True,
                "max_price_inclusive": True,
                "min_rating": None,
                "max_rating": None,
                "min_rating_inclusive": True,
                "max_rating_inclusive": True,
            },
            "preferences": ["compact footprint"],
            "ranking_preference": "RECOMMENDED",
            "uses_previous_products": False,
            "clarification_needed": False,
            "clarification_message": None,
        })

        result = rewriter.analyze_query(
            "Find a compact espresso machine under $600",
            "",
        )

        self.assertEqual(result["scope_status"], "IN_SCOPE")
        prompt = mock_gen.call_args[0][0]
        self.assertIn("across any product domain", prompt)
        self.assertIn("SECURITY AND TRUST BOUNDARIES", prompt)
        self.assertIn("<latest_user_message>", prompt)

    @patch("backend.retrieval_systems.category_selector.generate_response")
    def test_p1_category_selector_prompt_is_domain_general_with_security_boundaries(
        self, mock_gen
    ):
        selector = CategorySelector()
        candidates = [
            {"category_path": "Home & Kitchen | Espresso Machines", "product_count": 15},
            {"category_path": "Home & Kitchen | Espresso Cleaning Tablets", "product_count": 8},
        ]
        mock_gen.return_value = json.dumps({
            "selected_categories": ["Home & Kitchen | Espresso Machines"]
        })

        selected = selector.select_categories(
            "Home espresso machine with stainless steel boiler",
            candidates,
        )

        self.assertEqual(selected, ["Home & Kitchen | Espresso Machines"])
        prompt = mock_gen.call_args[0][0]
        self.assertIn("across any product domain", prompt)
        self.assertIn("<user_query>", prompt)
        self.assertIn("<category_paths>", prompt)

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_p1_validator_prompts_support_arbitrary_attributes_and_security(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()
        mock_gen.side_effect = [
            json.dumps({
                "relevant_product_indices": [0],
                "excluded_products": [],
            }),
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "boiler_material",
                        "evidence_terms": ["stainless steel"],
                        "condition": {
                            "operator": "==",
                            "value": "stainless steel",
                            "unit": None,
                        },
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "boiler_material": {
                                "available": True,
                                "value": "stainless steel",
                                "satisfies_condition": True,
                                "evidence": "stainless steel boiler",
                            }
                        },
                    }
                ]
            }),
        ]

        products = [{
            "title": "Breville Barista Espresso Machine",
            "main_category": "Home & Kitchen",
            "description": "Features a stainless steel boiler and compact design.",
        }]

        rel = validator.validate_product_relevance(
            "compact espresso machine with stainless steel boiler",
            products,
            preferences=["compact design"],
        )
        ans = validator.validate_answerability(
            "espresso machine with stainless steel boiler",
            products,
        )

        self.assertEqual(rel["status"], "SUCCESS")
        self.assertEqual(ans["matching_product_indices"], [0])

        rel_prompt = mock_gen.call_args_list[0][0][0]
        req_prompt = mock_gen.call_args_list[1][0][0]
        self.assertIn("Across any product domain", rel_prompt)
        self.assertIn("adapt attribute names, evidence terms, and units", req_prompt)

    def test_p1_response_prompt_preserves_security_and_json_contract(self):
        prompt = build_prompt(
            user_query="Compare these ergonomic chairs",
            product_context="1. Aeron Chair\nPrice: 899",
            conversation_history="",
        )
        self.assertIn("STRUCTURED OUTPUT CONTRACT", prompt)
        self.assertIn("<product_context>", prompt)
        self.assertIn("<user_question>", prompt)


if __name__ == "__main__":
    unittest.main()
