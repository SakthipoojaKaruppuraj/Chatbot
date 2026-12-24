
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.retrieval_systems.metadata_retriever import MetadataRetriever


class TestMetadataRetrieverSecurity(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        self.metadata_path = self.directory / "metadata.jsonl"
        self.offsets_path = self.directory / "offsets.npy"

        self.records = [
            {
                "id": "PRODUCT_1_0",
                "text": "Product one",
                "metadata": {"parent_asin": "PRODUCT_1"}
            },
            {
                "id": "PRODUCT_2_0",
                "text": "Product two",
                "metadata": {"parent_asin": "PRODUCT_2"}
            }
        ]

        offsets = []

        with open(self.metadata_path, "wb") as file:
            for record in self.records:
                offsets.append(file.tell())
                file.write(
                    (json.dumps(record) + "\n").encode("utf-8")
                )

        self.valid_offsets = np.asarray(offsets, dtype=np.int64)
        np.save(self.offsets_path, self.valid_offsets)

        self.patcher_metadata = patch(
            "backend.retrieval_systems.metadata_retriever.METADATA_PATH",
            self.metadata_path
        )

        self.patcher_offsets = patch(
            "backend.retrieval_systems.metadata_retriever.OFFSETS_PATH",
            self.offsets_path
        )

        self.patcher_metadata.start()
        self.patcher_offsets.start()

    def tearDown(self):
        self.patcher_metadata.stop()
        self.patcher_offsets.stop()
        self.temp_dir.cleanup()

    def test_valid_metadata_retrieval(self):
        retriever = MetadataRetriever()

        results = retriever.retrieve_metadata([0, 1])

        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0]["metadata"]["parent_asin"],
            "PRODUCT_1"
        )
        self.assertEqual(
            results[1]["metadata"]["parent_asin"],
            "PRODUCT_2"
        )

    def test_empty_vector_ids(self):
        retriever = MetadataRetriever()

        self.assertEqual(retriever.retrieve_metadata([]), [])

    def test_negative_vector_id_rejected(self):
        retriever = MetadataRetriever()

        with self.assertRaises(IndexError):
            retriever.retrieve_metadata([-1])

    def test_out_of_range_vector_id_rejected(self):
        retriever = MetadataRetriever()

        with self.assertRaises(IndexError):
            retriever.retrieve_metadata([2])

    def test_non_integer_vector_id_rejected(self):
        retriever = MetadataRetriever()

        with self.assertRaises(TypeError):
            retriever.retrieve_metadata(["0"])

    def test_negative_offset_rejected(self):
        np.save(
            self.offsets_path,
            np.asarray([-1, 20], dtype=np.int64)
        )

        with self.assertRaises(ValueError):
            MetadataRetriever()

    def test_non_increasing_offsets_rejected(self):
        np.save(
            self.offsets_path,
            np.asarray([20, 20], dtype=np.int64)
        )

        with self.assertRaises(ValueError):
            MetadataRetriever()

    def test_wrong_offset_dtype_rejected(self):
        np.save(
            self.offsets_path,
            np.asarray([0, 20], dtype=np.int32)
        )

        with self.assertRaises(ValueError):
            MetadataRetriever()

    def test_invalid_metadata_record_rejected(self):
        self.metadata_path.write_text(
            '{"id": "PRODUCT_1_0", "text": "Product one"}\n',
            encoding="utf-8"
        )

        np.save(
            self.offsets_path,
            np.asarray([0], dtype=np.int64)
        )

        retriever = MetadataRetriever()

        with self.assertRaises(ValueError):
            retriever.retrieve_metadata([0])


if __name__ == "__main__":
    unittest.main()
