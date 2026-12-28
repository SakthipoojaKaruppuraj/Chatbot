import json
from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_PATH = BASE_DIR / "data" / "bge_category_index.faiss"
METADATA_PATH = BASE_DIR / "data" / "category_metadata.json"

EXPECTED_DIMENSION = 768


class CategorySearcher:

    def __init__(self, query_processor):

        if not INDEX_PATH.is_file():
            print(f"[CATEGORY_INDEX_VALIDATION_ERROR] Index file missing: {INDEX_PATH}")
            raise FileNotFoundError(INDEX_PATH)

        if not METADATA_PATH.is_file():
            print(f"[CATEGORY_INDEX_VALIDATION_ERROR] Metadata file missing: {METADATA_PATH}")
            raise FileNotFoundError(METADATA_PATH)

        self.query_processor = query_processor

        self.index = faiss.read_index(str(INDEX_PATH))

        if not isinstance(self.index, faiss.IndexFlatIP):
            print("[CATEGORY_INDEX_VALIDATION_ERROR] Invalid category FAISS index type.")
            raise ValueError("Invalid category FAISS index type.")

        if self.index.d != EXPECTED_DIMENSION:
            print("[CATEGORY_INDEX_VALIDATION_ERROR] Unexpected category embedding dimension.")
            raise ValueError("Unexpected category embedding dimension.")

        if self.index.ntotal <= 0:
            print("[CATEGORY_INDEX_VALIDATION_ERROR] Category FAISS index is empty.")
            raise ValueError("Category FAISS index is empty.")

        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                self.categories = json.load(file)
        except json.JSONDecodeError as exc:
            print(f"[CATEGORY_INDEX_VALIDATION_ERROR] Invalid category metadata JSON: {exc}")
            raise ValueError("Invalid category metadata JSON.") from exc

        if not isinstance(self.categories, list) or not self.categories:
            print("[CATEGORY_INDEX_VALIDATION_ERROR] Category metadata must be a non-empty list.")
            raise ValueError("Category metadata must be a non-empty list.")

        if self.index.ntotal != len(self.categories):
            print("[CATEGORY_INDEX_VALIDATION_ERROR] Category index and metadata count mismatch.")
            raise ValueError("Category index and metadata count mismatch.")

        for position, record in enumerate(self.categories):

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid category metadata record at position {position}."
                )

            category_path = record.get("category_path")
            product_count = record.get("product_count")

            if not isinstance(category_path, str) or not category_path.strip():
                raise ValueError(
                    f"Invalid category path at position {position}."
                )

            if (
                isinstance(product_count, bool)
                or not isinstance(product_count, int)
                or product_count <= 0
            ):
                raise ValueError(
                    f"Invalid product count at position {position}."
                )

        print("Category searcher loaded successfully!")
        print("Indexed categories:", self.index.ntotal)

    def search(self, query, top_k=20):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Category query cannot be empty.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = np.asarray(
            self.query_processor.process_query(query),
            dtype=np.float32
        )

        if query_embedding.shape != (EXPECTED_DIMENSION,):
            raise ValueError("Invalid category query embedding shape.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Category query embedding contains non-finite values.")

        norm = float(np.linalg.norm(query_embedding))

        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Category query embedding has an invalid norm.")

        search_results = self.index.search(
            query_embedding.reshape(1, -1),
            min(top_k, self.index.ntotal)
        )

        if not isinstance(search_results, tuple) or len(search_results) != 2:
            raise ValueError("Invalid category search result.")

        scores, indices = search_results

        expected_shape = (1, min(top_k, self.index.ntotal))

        if scores.shape != expected_shape or indices.shape != expected_shape:
            raise ValueError("Unexpected category search result shape.")

        if not np.isfinite(scores).all():
            raise ValueError("Category search returned non-finite scores.")

        categories = []

        for score, index_id in zip(scores[0], indices[0]):

            index_id = int(index_id)

            if index_id == -1:
                continue

            if index_id < 0 or index_id >= len(self.categories):
                raise ValueError("Category search returned an invalid index ID.")

            record = self.categories[index_id]

            categories.append({
                "category_path": record["category_path"],
                "product_count": record["product_count"],
                "similarity_score": float(score)
            })

        return categories
