import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np

from backend.retrieval_systems.category_searcher import CategorySearcher


class TestCategorySearcherSecurity(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.index_path = Path(self.temp_dir.name) / "index.faiss"
        self.metadata_path = Path(self.temp_dir.name) / "metadata.json"

        self.index = faiss.IndexFlatIP(768)
        self.index.add(np.eye(2, 768, dtype=np.float32))

        faiss.write_index(self.index, str(self.index_path))

        self.valid_metadata = [
            {"category_path": "Electronics", "product_count": 10},
            {"category_path": "Electronics/Audio", "product_count": 5},
        ]

        self.write_metadata(self.valid_metadata)

        self.processor = Mock()
        self.processor.process_query.return_value = np.eye(
            1, 768, dtype=np.float32
        )[0]

        self.patches = [
            patch(
                "backend.retrieval_systems.category_searcher.INDEX_PATH",
                self.index_path
            ),
            patch(
                "backend.retrieval_systems.category_searcher.METADATA_PATH",
                self.metadata_path
            ),
        ]

        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in self.patches:
            item.stop()

        self.temp_dir.cleanup()

    def write_metadata(self, metadata):
        with open(self.metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file)

    def test_valid_category_search(self):
        searcher = CategorySearcher(self.processor)

        results = searcher.search("audio", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["category_path"], "Electronics")

    def test_empty_metadata_rejected(self):
        self.write_metadata([])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_invalid_metadata_record_rejected(self):
        self.write_metadata([{"category_path": "Electronics"}])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_non_dictionary_metadata_record_rejected(self):
        self.write_metadata(["Electronics", "Audio"])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_invalid_category_path_rejected(self):
        self.write_metadata([
            {"category_path": "", "product_count": 10},
            {"category_path": "Audio", "product_count": 5},
        ])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_invalid_product_count_rejected(self):
        self.write_metadata([
            {"category_path": "Electronics", "product_count": -1},
            {"category_path": "Audio", "product_count": 5},
        ])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_boolean_product_count_rejected(self):
        self.write_metadata([
            {"category_path": "Electronics", "product_count": True},
            {"category_path": "Audio", "product_count": 5},
        ])

        with self.assertRaises(ValueError):
            CategorySearcher(self.processor)

    def test_boolean_top_k_rejected(self):
        searcher = CategorySearcher(self.processor)

        with self.assertRaises(TypeError):
            searcher.search("audio", top_k=True)

    def test_float_top_k_rejected(self):
        searcher = CategorySearcher(self.processor)

        with self.assertRaises(TypeError):
            searcher.search("audio", top_k=2.5)

    def test_zero_top_k_rejected(self):
        searcher = CategorySearcher(self.processor)

        with self.assertRaises(ValueError):
            searcher.search("audio", top_k=0)

    def test_negative_top_k_rejected(self):
        searcher = CategorySearcher(self.processor)

        with self.assertRaises(ValueError):
            searcher.search("audio", top_k=-1)

    def test_top_k_larger_than_index(self):
        searcher = CategorySearcher(self.processor)

        results = searcher.search("audio", top_k=100)

        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
