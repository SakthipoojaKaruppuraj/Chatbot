
from pathlib import Path
import json
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = BASE_DIR / "data" / "embedding_metadata.jsonl"
OFFSETS_PATH = BASE_DIR / "data" / "metadata_offsets.npy"


class MetadataRetriever:

    def __init__(self):

        if not METADATA_PATH.is_file():
            raise FileNotFoundError(
                f"Metadata file not found: {METADATA_PATH}"
            )

        if not OFFSETS_PATH.is_file():
            raise FileNotFoundError(
                f"Metadata offsets not found: {OFFSETS_PATH}"
            )

        print("Loading metadata offsets...")

        self.offsets = np.load(
            OFFSETS_PATH,
            mmap_mode="r",
            allow_pickle=False
        )

        self._validate_offsets()

        print("Metadata offsets loaded successfully!")
        print("Total metadata records:", len(self.offsets))

    def _validate_offsets(self):

        if self.offsets.ndim != 1:
            raise ValueError(
                "Metadata offsets must be a 1D array."
            )

        if self.offsets.dtype != np.int64:
            raise ValueError(
                "Metadata offsets must use int64."
            )

        if len(self.offsets) == 0:
            raise ValueError(
                "Metadata offsets cannot be empty."
            )

        if np.any(self.offsets < 0):
            raise ValueError(
                "Negative metadata offset detected."
            )

        if self.offsets[0] != 0:
            raise ValueError(
                "First metadata offset must be zero."
            )

        if np.any(self.offsets[1:] <= self.offsets[:-1]):
            raise ValueError(
                "Metadata offsets must be strictly increasing."
            )

        metadata_size = METADATA_PATH.stat().st_size

        if np.any(self.offsets >= metadata_size):
            raise ValueError(
                "Metadata offset exceeds file boundaries."
            )
            
        with open(METADATA_PATH, "rb") as file:
            for offset in self.offsets:
                if offset > 0:
                    file.seek(int(offset) - 1)

                    if file.read(1) != b"\n":
                        raise ValueError(
                            "Metadata offset does not point to a line boundary."
                        )

    @staticmethod
    def _validate_record(metadata, vector_id):

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Invalid metadata record at vector ID {vector_id}."
            )

        if not isinstance(metadata.get("id"), str):
            raise ValueError(
                f"Invalid metadata ID at vector ID {vector_id}."
            )

        if (
            not isinstance(metadata.get("text"), str)
            or not metadata["text"].strip()
        ):
            raise ValueError(
                f"Invalid metadata text at vector ID {vector_id}."
            )

        product_metadata = metadata.get("metadata")

        if not isinstance(product_metadata, dict):
            raise ValueError(
                f"Invalid product metadata at vector ID {vector_id}."
            )

        parent_asin = product_metadata.get("parent_asin")

        if not isinstance(parent_asin, str) or not parent_asin.strip():
            raise ValueError(
                f"Invalid parent_asin at vector ID {vector_id}."
            )

    def retrieve_metadata(self, vector_ids):

        if not vector_ids:
            return []

        metadata_records = []

        with open(METADATA_PATH, "rb") as file:

            for vector_id in vector_ids:

                if (
                    isinstance(vector_id, bool)
                    or not isinstance(vector_id, (int, np.integer))
                ):
                    raise TypeError(
                        "Vector IDs must be integers."
                    )

                if vector_id < 0 or vector_id >= len(self.offsets):
                    raise IndexError(
                        f"Invalid vector ID: {vector_id}"
                    )

                offset = int(self.offsets[vector_id])

                file.seek(offset)
                line = file.readline()

                if not line:
                    raise ValueError(
                        f"No metadata found for vector ID: {vector_id}"
                    )

                try:
                    metadata = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"Invalid JSON metadata at vector ID {vector_id}."
                    ) from exc

                self._validate_record(metadata, vector_id)

                metadata_records.append(metadata)

        return metadata_records


if __name__ == "__main__":

    from backend.retrieval_systems.query_processor import QueryProcessor
    from backend.retrieval_systems.semantic_search import SemanticSearcher

    processor = QueryProcessor()
    searcher = SemanticSearcher()
    retriever = MetadataRetriever()

    sample_query = "Which Bluetooth speakers have the highest ratings?"

    query_embedding = processor.process_query(sample_query)

    search_results = searcher.search(
        query_embedding,
        top_k=5
    )

    vector_ids = [
        result["vector_id"]
        for result in search_results
    ]

    products = retriever.retrieve_metadata(vector_ids)

    print("\nRetrieved Product Metadata:")

    for rank, product in enumerate(products, start=1):
        print(f"\nProduct {rank}:")
        print(json.dumps(product, indent=4, ensure_ascii=False))
