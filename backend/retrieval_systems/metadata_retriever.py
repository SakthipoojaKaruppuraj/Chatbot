
from pathlib import Path
import json
import numpy as np


# Project data directory
BASE_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = BASE_DIR / "data" / "embedding_metadata.jsonl"
OFFSETS_PATH = BASE_DIR / "data" / "metadata_offsets.npy"


class MetadataRetriever:

    def __init__(self):

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {METADATA_PATH}"
            )

        if not OFFSETS_PATH.exists():
            raise FileNotFoundError(
                f"Metadata offsets not found: {OFFSETS_PATH}"
            )

        print("Loading metadata offsets...")

        self.offsets = np.load(
            OFFSETS_PATH,
            mmap_mode="r"
        )

        if self.offsets.ndim != 1:
            raise ValueError("Metadata offsets must be a 1D array.")

        print("Metadata offsets loaded successfully!")
        print("Total metadata records:", len(self.offsets))

    def retrieve_metadata(self, vector_ids):

        if not vector_ids:
            return []

        metadata_records = []

        # Open the metadata file in binary mode
        with open(METADATA_PATH, "rb") as file:

            for vector_id in vector_ids:

                if not isinstance(vector_id, (int, np.integer)):
                    raise TypeError("Vector IDs must be integers.")

                if vector_id < 0 or vector_id >= len(self.offsets):
                    raise IndexError(
                        f"Invalid vector ID: {vector_id}"
                    )

                # Get the byte position of the metadata record
                offset = int(self.offsets[vector_id])

                # Jump to the corresponding record
                file.seek(offset)

                # Read and decode the JSON record
                line = file.readline()

                if not line:
                    raise ValueError(
                        f"No metadata found for vector ID: {vector_id}"
                    )

                metadata = json.loads(line.decode("utf-8"))

                metadata_records.append(metadata)

        return metadata_records


if __name__ == "__main__":

    from query_processor import QueryProcessor
    from semantic_search import SemanticSearcher

    # Initialize retrieval components
    processor = QueryProcessor()
    searcher = SemanticSearcher()
    retriever = MetadataRetriever()

    sample_query = "Which Bluetooth speakers have the highest ratings?"

    # Step 1: Convert question into embedding
    query_embedding = processor.process_query(sample_query)

    # Step 2: Search FAISS
    search_results = searcher.search(
        query_embedding,
        top_k=5
    )

    # Step 3: Extract vector IDs
    vector_ids = [
        result["vector_id"]
        for result in search_results
    ]

    # Step 4: Retrieve corresponding metadata
    products = retriever.retrieve_metadata(vector_ids)

    print("\nRetrieved Product Metadata:")

    for rank, product in enumerate(products, start=1):

        print(f"\nProduct {rank}:")
        print(json.dumps(product, indent=4, ensure_ascii=False))
