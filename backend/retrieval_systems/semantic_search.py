from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_PATH = BASE_DIR / "data" / "bge_product_index.faiss"


class SemanticSearcher:

    def __init__(self):

        if not INDEX_PATH.is_file():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        print("Loading FAISS vector index...")

        self.index = faiss.read_index(str(INDEX_PATH))

        if not isinstance(self.index, faiss.IndexFlatIP):
            print("[INDEX_VALIDATION_ERROR] Invalid FAISS index type. Expected IndexFlatIP.")
            raise ValueError(
                "Invalid FAISS index type. Expected IndexFlatIP."
            )

        if self.index.d <= 0:
            print("[INDEX_VALIDATION_ERROR] FAISS index dimension must be positive.")
            raise ValueError("FAISS index dimension must be positive.")

        if self.index.ntotal <= 0:
            print("[INDEX_VALIDATION_ERROR] FAISS index contains no vectors.")
            raise ValueError("FAISS index contains no vectors.")

        print("FAISS vector index loaded successfully!")
        print("Total indexed vectors:", self.index.ntotal)
        print("Vector dimensions:", self.index.d)

    def search(self, query_embedding, top_k=5, allowed_vector_ids=None):

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        try:
            query_vector = np.asarray(
                query_embedding,
                dtype=np.float32
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Query embedding must contain valid numeric values."
            ) from exc

        if query_vector.ndim != 1:
            raise ValueError(
                "Query embedding must be a one-dimensional vector."
            )

        if query_vector.size != self.index.d:
            raise ValueError(
                f"Expected {self.index.d} dimensions, "
                f"received {query_vector.size}."
            )

        if not np.all(np.isfinite(query_vector)):
            raise ValueError(
                "Query embedding contains NaN or infinite values."
            )

        norm = np.linalg.norm(query_vector)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError(
                "Query embedding must have a finite, non-zero norm."
            )

        query_vector = query_vector.reshape(1, -1).copy()

        faiss.normalize_L2(query_vector)

        if not np.all(np.isfinite(query_vector)):
            raise ValueError(
                "Normalized query embedding contains invalid values."
            )

        search_k = min(top_k, self.index.ntotal)

        if allowed_vector_ids is not None:
            if not isinstance(allowed_vector_ids, (list, tuple, set)):
                raise TypeError(
                    "allowed_vector_ids must be a collection of integers."
                )

            valid_ids = []

            for vector_id in allowed_vector_ids:
                if (
                    isinstance(vector_id, (bool, np.bool_))
                    or not isinstance(vector_id, (int, np.integer))
                ):
                    raise TypeError(
                        "allowed_vector_ids must contain only integers."
                    )

                vid = int(vector_id)

                if vid < 0 or vid >= self.index.ntotal:
                    raise IndexError(
                        f"Invalid allowed vector ID: {vid}"
                    )

                valid_ids.append(vid)

            if not valid_ids:
                return []

            unique_ids = np.asarray(
                sorted(set(valid_ids)),
                dtype=np.int64
            )
            search_k = min(search_k, len(unique_ids))

            selector = faiss.IDSelectorBatch(unique_ids)
            search_params = faiss.SearchParameters()
            search_params.sel = selector

            scores, indices = self.index.search(
                query_vector,
                search_k,
                params=search_params
            )

        else:
            scores, indices = self.index.search(
                query_vector,
                search_k
            )

        if scores.shape != indices.shape or scores.ndim != 2:
            raise ValueError("FAISS returned invalid search results.")

        results = []

        for score, index_id in zip(scores[0], indices[0]):

            if index_id == -1:
                continue

            if index_id < 0 or index_id >= self.index.ntotal:
                raise ValueError(
                    "FAISS returned an invalid vector ID."
                )

            if not np.isfinite(score):
                raise ValueError(
                    "FAISS returned a non-finite similarity score."
                )

            results.append({
                "vector_id": int(index_id),
                "similarity_score": float(score)
            })

        return results


if __name__ == "__main__":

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
