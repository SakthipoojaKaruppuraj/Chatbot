
import json
from pathlib import Path

import faiss


BASE_DIR = Path(__file__).resolve().parents[2]

INDEX_PATH = BASE_DIR / "data" / "bge_category_index.faiss"
METADATA_PATH = BASE_DIR / "data" / "category_metadata.json"


class CategorySearcher:

    def __init__(self, query_processor):

        if not INDEX_PATH.exists():
            raise FileNotFoundError(INDEX_PATH)

        if not METADATA_PATH.exists():
            raise FileNotFoundError(METADATA_PATH)

        self.query_processor = query_processor

        self.index = faiss.read_index(str(INDEX_PATH))

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            self.categories = json.load(file)

        if self.index.ntotal != len(self.categories):
            raise ValueError("Category index and metadata count mismatch.")

        if self.index.d != 768:
            raise ValueError("Unexpected category embedding dimension.")

        print("Category searcher loaded successfully!")
        print("Indexed categories:", self.index.ntotal)

    def search(self, query, top_k=20):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Category query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.query_processor.process_query(query)

        results = self.index.search(
            query_embedding.reshape(1, -1),
            min(top_k, self.index.ntotal)
        )

        scores, indices = results

        categories = []

        for score, index_id in zip(scores[0], indices[0]):

            if index_id == -1:
                continue

            record = self.categories[int(index_id)]

            categories.append({
                "category_path": record["category_path"],
                "product_count": record["product_count"],
                "similarity_score": float(score)
            })

        return categories
