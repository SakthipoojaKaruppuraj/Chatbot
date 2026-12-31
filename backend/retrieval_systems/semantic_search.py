import time
from pathlib import Path

import faiss
import numpy as np

from backend.config import logger


BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_PATH = BASE_DIR / "data" / "bge_product_index.faiss"


class SemanticSearcher:

    def __init__(self):

        if not INDEX_PATH.is_file():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        logger.info("Loading FAISS vector index...")

        self.index = faiss.read_index(str(INDEX_PATH))

        if not isinstance(self.index, faiss.IndexFlatIP):
            logger.error("[INDEX_VALIDATION_ERROR] Invalid FAISS index type. Expected IndexFlatIP.")
            raise ValueError(
                "Invalid FAISS index type. Expected IndexFlatIP."
            )

        if self.index.d <= 0:
            logger.error("[INDEX_VALIDATION_ERROR] FAISS index dimension must be positive.")
            raise ValueError("FAISS index dimension must be positive.")

        if self.index.ntotal <= 0:
            logger.error("[INDEX_VALIDATION_ERROR] FAISS index contains no vectors.")
            raise ValueError("FAISS index contains no vectors.")

        logger.info(
            "FAISS vector index loaded | vectors=%d | dim=%d",
            self.index.ntotal,
            self.index.d,
        )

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
        search_start = time.perf_counter()
        scoped_count_label = "ALL"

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
                logger.info(
                    "FAISS search completed | top_k=%d | scoped_ids=0 | candidates=0 | duration_ms=0.00",
                    search_k,
                )
                return []

            unique_ids = np.asarray(
                sorted(set(valid_ids)),
                dtype=np.int64
            )
            scoped_count_label = len(unique_ids)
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
            logger.error("FAISS returned invalid search results shape.")
            raise ValueError("FAISS returned invalid search results.")

        results = []

        for score, index_id in zip(scores[0], indices[0]):

            if index_id == -1:
                continue

            if index_id < 0 or index_id >= self.index.ntotal:
                logger.error("FAISS returned an out-of-range vector ID.")
                raise ValueError(
                    "FAISS returned an invalid vector ID."
                )

            if not np.isfinite(score):
                logger.error("FAISS returned a non-finite similarity score.")
                raise ValueError(
                    "FAISS returned a non-finite similarity score."
                )

            results.append({
                "vector_id": int(index_id),
                "similarity_score": float(score)
            })

        duration_ms = (time.perf_counter() - search_start) * 1000
        logger.info(
            "FAISS search completed | top_k=%d | scoped_ids=%s | candidates=%d | duration_ms=%.2f",
            search_k,
            scoped_count_label,
            len(results),
            duration_ms,
        )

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
