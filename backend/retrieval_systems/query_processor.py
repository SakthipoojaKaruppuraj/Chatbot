import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from backend.config import logger


def _select_device() -> str:
    override = os.getenv("EMBEDDING_DEVICE", "").strip().lower()
    if override:
        if override == "cuda" and torch.cuda.is_available():
            return "cuda"
        if (
            override == "mps"
            and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            return "mps"
        if override == "cpu":
            return "cpu"
        logger.warning(
            "Requested EMBEDDING_DEVICE '%s' is unavailable; falling back safely.",
            override,
        )

    if torch.cuda.is_available():
        return "cuda"

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    return "cpu"


class QueryProcessor:

    def __init__(self):

        self.model_name = "BAAI/bge-base-en-v1.5"
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: "
        )

        target_device = _select_device()
        logger.info("Loading BGE query embedding model on device=%s", target_device)

        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=target_device,
            )
            self.device = target_device
        except Exception as error:
            if target_device != "cpu":
                logger.warning(
                    "Failed to initialize embedding model on '%s' (%s); falling back to cpu.",
                    target_device,
                    type(error).__name__,
                )
                self.model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                )
                self.device = "cpu"
            else:
                raise

        logger.info("BGE query embedding model loaded successfully on %s", self.device)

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
