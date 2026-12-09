
from sentence_transformers import SentenceTransformer
import numpy as np


class QueryProcessor:

    def __init__(self):
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"

        print("Loading query embedding model...")

        self.model = SentenceTransformer(self.model_name)

        print("Query embedding model loaded successfully!")

    def process_query(self, query):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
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
