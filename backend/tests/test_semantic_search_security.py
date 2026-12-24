
import unittest
from unittest.mock import patch

import faiss
import numpy as np

from backend.retrieval_systems.semantic_search import SemanticSearcher


class TestSemanticSearchSecurity(unittest.TestCase):

    def setUp(self):
        self.index = faiss.IndexFlatIP(3)

        vectors = np.asarray([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        self.index.add(vectors)

        self.patcher = patch(
            "backend.retrieval_systems.semantic_search.faiss.read_index",
            return_value=self.index
        )
        self.patcher.start()

        self.retriever = SemanticSearcher()

    def tearDown(self):
        self.patcher.stop()

    def test_valid_search(self):
        results = self.retriever.search(
            [1.0, 0.0, 0.0],
            top_k=2
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["vector_id"], 0)

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([0.0, 0.0, 0.0])

    def test_nan_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([float("nan"), 0.0, 0.0])

    def test_infinite_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([float("inf"), 0.0, 0.0])

    def test_wrong_dimension_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([1.0, 0.0])

    def test_multidimensional_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([[1.0, 0.0, 0.0]])

    def test_zero_top_k_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([1.0, 0.0, 0.0], top_k=0)

    def test_negative_top_k_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search([1.0, 0.0, 0.0], top_k=-1)

    def test_float_top_k_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.search([1.0, 0.0, 0.0], top_k=2.5)

    def test_boolean_top_k_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.search([1.0, 0.0, 0.0], top_k=True)

    def test_top_k_larger_than_index(self):
        results = self.retriever.search(
            [1.0, 0.0, 0.0],
            top_k=100
        )

        self.assertEqual(len(results), 3)


if __name__ == "__main__":
    unittest.main()
