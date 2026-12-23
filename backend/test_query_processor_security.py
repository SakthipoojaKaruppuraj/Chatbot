import unittest
from unittest.mock import Mock

import numpy as np

from backend.retrieval_systems.query_processor import QueryProcessor


class TestQueryProcessorSecurity(unittest.TestCase):

    def setUp(self):
        self.processor = QueryProcessor.__new__(QueryProcessor)
        self.processor.query_prefix = "Represent this sentence: "
        self.processor.model = Mock()

    def test_valid_embedding(self):
        self.processor.model.encode.return_value = np.ones(
            768, dtype=np.float32
        )

        result = self.processor.process_query("laptop")

        self.assertEqual(result.shape, (768,))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            self.processor.process_query("")

    def test_whitespace_query_rejected(self):
        with self.assertRaises(ValueError):
            self.processor.process_query("   ")

    def test_non_string_query_rejected(self):
        with self.assertRaises(ValueError):
            self.processor.process_query(123)

    def test_nan_embedding_rejected(self):
        embedding = np.ones(768, dtype=np.float32)
        embedding[0] = np.nan
        self.processor.model.encode.return_value = embedding

        with self.assertRaises(ValueError):
            self.processor.process_query("laptop")

    def test_infinite_embedding_rejected(self):
        embedding = np.ones(768, dtype=np.float32)
        embedding[0] = np.inf
        self.processor.model.encode.return_value = embedding

        with self.assertRaises(ValueError):
            self.processor.process_query("laptop")

    def test_zero_embedding_rejected(self):
        self.processor.model.encode.return_value = np.zeros(
            768, dtype=np.float32
        )

        with self.assertRaises(ValueError):
            self.processor.process_query("laptop")

    def test_wrong_dimension_rejected(self):
        self.processor.model.encode.return_value = np.ones(
            512, dtype=np.float32
        )

        with self.assertRaises(ValueError):
            self.processor.process_query("laptop")

    def test_multidimensional_embedding_rejected(self):
        self.processor.model.encode.return_value = np.ones(
            (1, 768), dtype=np.float32
        )

        with self.assertRaises(ValueError):
            self.processor.process_query("laptop")

    def test_model_failure_propagates(self):
        self.processor.model.encode.side_effect = RuntimeError(
            "Model inference failed"
        )

        with self.assertRaises(RuntimeError):
            self.processor.process_query("laptop")


if __name__ == "__main__":
    unittest.main()
