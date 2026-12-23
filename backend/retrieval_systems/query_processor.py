from sentence_transformers import SentenceTransformer
import numpy as np


class QueryProcessor:

    def __init__(self):

        self.model_name = "BAAI/bge-base-en-v1.5"
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: "
        )

        print("Loading BGE query embedding model...")

        self.model = SentenceTransformer(
            self.model_name,
            device="mps"
        )

        print("BGE query embedding model loaded successfully!")

    def process_query(self, query):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        prepared_query = self.query_prefix + query.strip()

        query_embedding = self.model.encode(
            prepared_query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        try:
            query_embedding = np.asarray(
                query_embedding,
                dtype=np.float32
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Model returned an invalid embedding."
            ) from exc

        if query_embedding.shape != (768,):
            raise ValueError(
                f"Expected (768,) embedding, got {query_embedding.shape}"
            )

        if not np.all(np.isfinite(query_embedding)):
            raise ValueError(
                "Embedding contains NaN or infinite values."
            )

        norm = np.linalg.norm(query_embedding)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError(
                "Embedding must have a finite, non-zero norm."
            )

        return query_embedding


if __name__ == "__main__":

    processor = QueryProcessor()

    sample_query = "Which Bluetooth speakers have the highest ratings?"

    embedding = processor.process_query(sample_query)

    print("\nOriginal Query:", sample_query)
    print("Embedding Shape:", embedding.shape)
    print("Embedding Data Type:", embedding.dtype)
    print("First 10 Values:", embedding[:10])
