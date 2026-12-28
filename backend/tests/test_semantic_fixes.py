import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator,
)
from backend.retrieval_systems.category_searcher import CategorySearcher
from backend.retrieval_systems.category_selector import CategorySelector
from backend.retrieval_systems.context_builder import ContextBuilder
from backend.retrieval_systems.metadata_retriever import MetadataRetriever
from backend.retrieval_systems.query_rewriter import (
    ConversationalQueryRewriter,
)
from backend.retrieval_systems.semantic_search import SemanticSearcher


class TestSemanticPipelineFixes(unittest.TestCase):

    def test_semantic_search_respects_allowed_vector_ids(self):
        index = faiss.IndexFlatIP(3)
        index.add(np.asarray([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32))

        with patch(
            "backend.retrieval_systems.semantic_search.faiss.read_index",
            return_value=index,
        ):
            searcher = SemanticSearcher()

        results = searcher.search(
            [1.0, 0.0, 0.0],
            top_k=5,
            allowed_vector_ids=[1, 2],
        )

        self.assertEqual([r["vector_id"] for r in results], [1, 2])

    def test_metadata_retriever_maps_categories_to_vector_ids(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            directory = Path(tmp_dir)
            metadata_path = directory / "metadata.jsonl"
            offsets_path = directory / "offsets.npy"

            records = [
                {
                    "id": "P1_0",
                    "text": "Laptop 1",
                    "metadata": {
                        "parent_asin": "P1",
                        "categories": "Electronics | Laptops",
                    },
                },
                {
                    "id": "P2_0",
                    "text": "SSD 1",
                    "metadata": {
                        "parent_asin": "P2",
                        "categories": "Electronics | SSDs",
                    },
                },
                {
                    "id": "P3_0",
                    "text": "Laptop 2",
                    "metadata": {
                        "parent_asin": "P3",
                        "categories": "Electronics | Laptops",
                    },
                },
            ]

            offsets = []
            with open(metadata_path, "wb") as file:
                for record in records:
                    offsets.append(file.tell())
                    file.write((json.dumps(record) + "\n").encode("utf-8"))

            np.save(offsets_path, np.asarray(offsets, dtype=np.int64))

            with patch(
                "backend.retrieval_systems.metadata_retriever.METADATA_PATH",
                metadata_path,
            ), patch(
                "backend.retrieval_systems.metadata_retriever.OFFSETS_PATH",
                offsets_path,
            ):
                retriever = MetadataRetriever()
                vids = retriever.get_vector_ids_for_categories(
                    ["Electronics | Laptops"]
                )

            self.assertEqual(vids, [0, 2])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_mismatched_attribute_synonym_rejected_and_canonical_supported(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()

        # Mismatched unrequested synonym ("storage_capacity" vs "storage")
        # must NOT be silently alias-mapped and must be flagged as extraction failure.
        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "storage",
                        "evidence_terms": ["512GB"],
                        "condition": {
                            "operator": ">=",
                            "value": 512,
                            "unit": "GB",
                        },
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "storage_capacity": {
                                "available": True,
                                "values": [
                                    {
                                        "value": 512,
                                        "unit": "GB",
                                        "evidence": "512GB SSD",
                                    }
                                ],
                            }
                        },
                    }
                ]
            }),
        ]

        products = [{"title": "Laptop A 512GB SSD"}]
        rejected_result = validator.validate_answerability(
            "laptop with 512GB storage", products
        )
        self.assertIsNone(rejected_result["status"])
        self.assertEqual(rejected_result["missing_attributes"], [])
        self.assertEqual(
            rejected_result["extraction_failed_attributes"], ["storage"]
        )

        # Canonical identifier "storage" works cleanly without aliases.
        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "storage",
                        "evidence_terms": ["512GB"],
                        "condition": {
                            "operator": ">=",
                            "value": 512,
                            "unit": "GB",
                        },
                    }
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "storage": {
                                "available": True,
                                "values": [
                                    {
                                        "value": 512,
                                        "unit": "GB",
                                        "evidence": "512GB SSD",
                                    }
                                ],
                            }
                        },
                    }
                ]
            }),
        ]

        canonical_result = validator.validate_answerability(
            "laptop with 512GB storage", products
        )
        self.assertEqual(canonical_result["status"], "ANSWERABLE")
        self.assertEqual(canonical_result["matching_product_indices"], [0])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_missing_satisfies_condition_is_extraction_failure_not_mismatch(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()
        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "brand",
                        "evidence_terms": ["Apple"],
                        "condition": {
                            "operator": "==",
                            "value": "Apple",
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
                            "brand": {
                                "available": True,
                                "value": "Apple",
                                "evidence": "Apple Laptop",
                            }
                        },
                    }
                ]
            }),
        ]

        products = [{"title": "Apple Laptop", "store": "Apple"}]
        result = validator.validate_answerability(
            "Apple laptop", products
        )

        self.assertIsNone(result["status"])
        self.assertEqual(result["non_matching_products"], [])
        self.assertEqual(result["missing_attributes"], [])
        self.assertEqual(result["extraction_failed_attributes"], ["brand"])
        self.assertEqual(
            result["product_coverage"][0]["condition_results"]["brand"],
            "EXTRACTION_FAILED",
        )

    def test_context_builder_preserves_unfamiliar_specs_and_excludes_internals(
        self,
    ):
        builder = ContextBuilder()
        products = [
            {
                "id": "INTERNAL_ID_0",
                "product_id": "INTERNAL_PROD_0",
                "chunk_index": 0,
                "total_chunks": 2,
                "semantic_score": 0.91,
                "metadata": {
                    "parent_asin": "B0TEST123",
                    "title": "Gaming Monitor Pro",
                    "refresh_rate": "240Hz",
                    "panel_coating": "Matte Anti-Glare",
                },
            }
        ]

        context = builder.build_context(products)

        self.assertIn("Refresh Rate: 240Hz", context)
        self.assertIn("Panel Coating: Matte Anti-Glare", context)
        self.assertNotIn("INTERNAL_ID_0", context)
        self.assertNotIn("INTERNAL_PROD_0", context)
        self.assertNotIn("Chunk Index", context)
        self.assertNotIn("Total Chunks", context)

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_processor_and_brand_categorical_conditions_supported(self, mock_gen):
        validator = AnswerabilityValidator()
        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "processor",
                        "evidence_terms": ["AMD"],
                        "condition": {
                            "operator": "==",
                            "value": "AMD",
                            "unit": None,
                        },
                    },
                    {
                        "attribute": "brand",
                        "evidence_terms": ["Apple"],
                        "condition": {
                            "operator": "==",
                            "value": "Apple",
                            "unit": None,
                        },
                    },
                ],
            }),
            json.dumps({
                "products": [
                    {
                        "index": 0,
                        "attributes": {
                            "processor": {
                                "available": True,
                                "value": "AMD Ryzen 5",
                                "satisfies_condition": True,
                                "evidence": "AMD Ryzen 5",
                            },
                            "brand": {
                                "available": True,
                                "value": "Apple",
                                "satisfies_condition": True,
                                "evidence": "Apple Laptop",
                            },
                        },
                    }
                ]
            }),
        ]

        products = [
            {
                "title": "Apple Laptop with AMD Ryzen 5",
                "store": "Amazon Renewed",
            }
        ]
        result = validator.validate_answerability(
            "Apple laptop with AMD processor", products
        )

        self.assertEqual(result["status"], "ANSWERABLE")
        self.assertEqual(result["matching_product_indices"], [0])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_partial_batch_failure_preserves_success_and_avoids_false_missing(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()
        products = [
            {"title": f"Laptop {i} 16GB RAM"}
            for i in range(11)
        ]

        batch0 = {
            "products": [
                {
                    "index": i,
                    "attributes": {
                        "ram": {
                            "available": True,
                            "values": [
                                {
                                    "value": 16,
                                    "unit": "GB",
                                    "evidence": "16GB RAM",
                                }
                            ],
                        }
                    },
                }
                for i in range(10)
            ]
        }

        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "ram",
                        "evidence_terms": ["16GB RAM"],
                        "condition": {
                            "operator": ">=",
                            "value": 16,
                            "unit": "GB",
                        },
                    }
                ],
            }),
            json.dumps(batch0),
            "not valid json",
        ]

        result = validator.validate_answerability(
            "laptop with 16GB RAM", products
        )

        self.assertEqual(result["matching_product_indices"], list(range(10)))
        self.assertEqual(result["missing_attributes"], [])
        self.assertEqual(len(result["extraction_failed_products"]), 1)
        self.assertEqual(
            result["product_coverage"][10]["condition_results"]["ram"],
            "EXTRACTION_FAILED",
        )

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_total_extraction_failure_not_reported_as_missing(self, mock_gen):
        validator = AnswerabilityValidator()
        products = [{"title": "Laptop 0 16GB RAM"}]

        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "ram",
                        "evidence_terms": ["16GB RAM"],
                        "condition": {
                            "operator": ">=",
                            "value": 16,
                            "unit": "GB",
                        },
                    }
                ],
            }),
            None,
        ]

        result = validator.validate_answerability(
            "laptop with 16GB RAM", products
        )

        self.assertIsNone(result["status"])
        self.assertEqual(result["missing_attributes"], [])
        self.assertEqual(result["extraction_failed_attributes"], ["ram"])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_relevance_validation_batches_500_candidates_and_handles_partial(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()
        products = [{"title": f"Laptop {i}"} for i in range(500)]

        responses = []
        for start in range(0, 500, 50):
            if start == 50:
                responses.append("invalid json")
            else:
                responses.append(json.dumps({
                    "relevant_product_indices": list(range(start, start + 50)),
                    "excluded_products": [],
                }))

        mock_gen.side_effect = responses

        result = validator.validate_product_relevance(
            "Suggest laptops", products
        )

        self.assertEqual(mock_gen.call_count, 10)
        self.assertEqual(result["status"], "PARTIAL_SUCCESS")
        self.assertEqual(result["failed_batches"], 1)
        self.assertEqual(result["total_batches"], 10)
        self.assertEqual(len(result["relevant_product_indices"]), 450)

    @patch("backend.retrieval_systems.category_selector.generate_response")
    @patch("backend.retrieval_systems.query_rewriter.generate_response")
    def test_distinguishable_error_logs(self, mock_rewriter, mock_selector):
        rewriter = ConversationalQueryRewriter()
        selector = CategorySelector()

        mock_rewriter.return_value = "broken json"
        buf_rw = io.StringIO()
        with patch("sys.stdout", buf_rw):
            rewriter.analyze_query("Find speakers", "")
        self.assertIn("[QUERY_INVALID_JSON]", buf_rw.getvalue())

        mock_selector.return_value = "broken json"
        buf_sel = io.StringIO()
        with patch("sys.stdout", buf_sel):
            selector.select_categories(
                "Find speakers",
                [{"category_path": "Electronics", "product_count": 5}],
            )
        self.assertIn("[CATEGORY_INVALID_JSON]", buf_sel.getvalue())

    @patch("backend.retrieval_systems.category_selector.generate_response")
    def test_category_selector_accepts_xml_escaped_paths(self, mock_selector):
        selector = CategorySelector()
        candidates = [
            {
                "category_path": "Electronics | Computers & Accessories | Laptops | Traditional Laptops",
                "product_count": 120,
            }
        ]
        mock_selector.return_value = json.dumps({
            "selected_categories": [
                "Electronics | Computers &amp; Accessories | Laptops | Traditional Laptops"
            ]
        })

        result = selector.select_categories("512GB SSD laptop", candidates)

        self.assertEqual(
            result,
            ["Electronics | Computers & Accessories | Laptops | Traditional Laptops"],
        )

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_malformed_categorical_structures_become_extraction_failed(
        self, mock_gen
    ):
        malformed_payloads = [
            {"available": True, "value": ""},
            {"available": True, "value": None},
            {"available": True, "value": 123},
            {"available": True, "values": [{"value": "AMD"}]},
        ]

        for payload in malformed_payloads:
            with self.subTest(payload=payload):
                validator = AnswerabilityValidator()
                mock_gen.side_effect = [
                    json.dumps({
                        "is_comparison_query": False,
                        "requested_attributes": [
                            {
                                "attribute": "processor",
                                "evidence_terms": ["AMD"],
                                "condition": {
                                    "operator": "==",
                                    "value": "AMD",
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
                                    "processor": payload
                                },
                            }
                        ]
                    }),
                ]

                products = [{"title": "Laptop with AMD Ryzen 5"}]
                result = validator.validate_answerability(
                    "laptop with AMD processor", products
                )

                self.assertIsNone(result["status"])
                self.assertEqual(result["missing_attributes"], [])
                self.assertEqual(
                    result["extraction_failed_attributes"], ["processor"]
                )
                self.assertEqual(
                    result["product_coverage"][0]["condition_results"]["processor"],
                    "EXTRACTION_FAILED",
                )

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_mixed_batch_preserves_valid_products_around_malformed_categorical(
        self, mock_gen
    ):
        validator = AnswerabilityValidator()
        mock_gen.side_effect = [
            json.dumps({
                "is_comparison_query": False,
                "requested_attributes": [
                    {
                        "attribute": "processor",
                        "evidence_terms": ["AMD"],
                        "condition": {
                            "operator": "==",
                            "value": "AMD",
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
                            "processor": {
                                "available": True,
                                "value": "AMD Ryzen 7",
                                "satisfies_condition": True,
                                "evidence": "AMD Ryzen 7",
                            }
                        },
                    },
                    {
                        "index": 1,
                        "attributes": {
                            "processor": {
                                "available": True,
                                "values": [{"value": "AMD"}],
                            }
                        },
                    },
                    {
                        "index": 2,
                        "attributes": {
                            "processor": {
                                "available": True,
                                "value": "Intel Core i5",
                                "satisfies_condition": False,
                                "evidence": "Intel Core i5",
                            }
                        },
                    },
                ]
            }),
        ]

        products = [
            {"title": "Laptop A AMD Ryzen 7"},
            {"title": "Laptop B AMD"},
            {"title": "Laptop C Intel Core i5"},
        ]

        result = validator.validate_answerability(
            "laptop with AMD processor", products
        )

        self.assertEqual(result["status"], "PARTIALLY_ANSWERABLE")
        self.assertEqual(result["matching_product_indices"], [0])
        self.assertEqual(result["non_matching_products"], ["Laptop C Intel Core i5"])
        self.assertEqual(result["extraction_failed_products"], ["Laptop B AMD"])
        self.assertEqual(result["missing_attributes"], [])
        self.assertEqual(
            result["product_coverage"][0]["condition_results"]["processor"],
            "SATISFIED",
        )
        self.assertEqual(
            result["product_coverage"][1]["condition_results"]["processor"],
            "EXTRACTION_FAILED",
        )
        self.assertEqual(
            result["product_coverage"][2]["condition_results"]["processor"],
            "NOT_SATISFIED",
        )


if __name__ == "__main__":
    unittest.main()
