
from pathlib import Path

import faiss
import numpy as np


# Project data directory
BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_PATH = BASE_DIR / "data" / "bge_product_index.faiss"


class SemanticSearcher:

    def __init__(self):

        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        print("Loading FAISS vector index...")

        self.index = faiss.read_index(str(INDEX_PATH))

        print("FAISS vector index loaded successfully!")
        print("Total indexed vectors:", self.index.ntotal)
        print("Vector dimensions:", self.index.d)

    def search(self, query_embedding, top_k=5):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Convert query embedding to float32
        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        # Ensure correct dimensions
        if query_vector.size != self.index.d:
            raise ValueError(
                f"Expected {self.index.d} dimensions, "
                f"received {query_vector.size}."
            )

        # FAISS expects a 2D array
        query_vector = query_vector.reshape(1, -1).copy()

        # Normalize query vector
        faiss.normalize_L2(query_vector)

        # Search for similar vectors
        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        # Prepare search results
        results = []

        for score, index_id in zip(scores[0], indices[0]):

            if index_id == -1:
                continue

            results.append({
                "vector_id": int(index_id),
                "similarity_score": float(score)
            })

        return results


if __name__ == "__main__":

    # Import the query processor for standalone testing
    from backend.retrieval_systems.query_processor import QueryProcessor

    processor = QueryProcessor()
    searcher = SemanticSearcher()

    sample_query = "Which Bluetooth speakers have the highest ratings?"

    query_embedding = processor.process_query(sample_query)

    search_results = searcher.search(
        query_embedding,
        top_k=5
    )

    print("\nUser Query:", sample_query)
    print("\nTop 5 Similar Vector Results:")

    for rank, result in enumerate(search_results, start=1):

        print(f"\nRank: {rank}")
        print("Vector ID:", result["vector_id"])
        print("Similarity Score:", result["similarity_score"])
