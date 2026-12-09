
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "prepared_documents.jsonl"

EMBEDDING_FILE = BASE_DIR / "data" / "product_embeddings.npy"

METADATA_FILE = BASE_DIR / "data" / "embedding_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 64


# --------------------------------------------------
# COUNT DOCUMENTS
# --------------------------------------------------

def count_documents():

    count = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                count += 1

    return count


# --------------------------------------------------
# LOAD DOCUMENT BATCH
# --------------------------------------------------

def load_batch(file, batch_size):

    batch = []

    while len(batch) < batch_size:

        line = file.readline()

        if not line:
            break

        if line.strip():

            record = json.loads(line)

            if not record.get("text"):
                raise ValueError(
                    "Document with empty text found."
                )

            batch.append(record)

    return batch


# --------------------------------------------------
# MAIN EMBEDDING GENERATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TEXT EMBEDDING GENERATION")
    print("=" * 60)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    print("\nCounting prepared documents...")

    total_documents = count_documents()

    if total_documents == 0:
        raise ValueError("No documents found in input file.")

    print(f"Total documents: {total_documents}")

    # Load pretrained embedding model
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    embedding_dimension = model.get_sentence_embedding_dimension()

    print(f"Model loaded: {MODEL_NAME}")
    print(f"Embedding dimensions: {embedding_dimension}")

    # Allocate disk-backed NumPy array
    print("\nPreparing embedding output...")

    embeddings = np.lib.format.open_memmap(
        EMBEDDING_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(total_documents, embedding_dimension)
    )

    processed_documents = 0
    batch_number = 0

    print("\nGenerating embeddings...")

    with open(INPUT_FILE, "r", encoding="utf-8") as input_file, \
         open(METADATA_FILE, "w", encoding="utf-8") as metadata_file:

        while True:

            batch = load_batch(input_file, BATCH_SIZE)

            if not batch:
                break

            batch_number += 1

            texts = [
                record["text"]
                for record in batch
            ]

            # Convert text into numerical vectors
            batch_embeddings = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            batch_embeddings = np.asarray(
                batch_embeddings,
                dtype=np.float32
            )

            start = processed_documents
            end = start + len(batch)

            # Save vectors
            embeddings[start:end] = batch_embeddings

            # Save corresponding document information
            for record in batch:

                metadata_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

            processed_documents = end

            print(
                f"Batch {batch_number} completed | "
                f"Documents: {processed_documents}/{total_documents}"
            )

    # Release disk-backed array
    embeddings.flush()
    del embeddings

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("EMBEDDING GENERATION SUMMARY")
    print("=" * 60)

    print(f"Documents processed: {processed_documents}")
    print(f"Embedding dimensions: {embedding_dimension}")

    if processed_documents != total_documents:

        raise RuntimeError(
            "Document count mismatch during embedding generation."
        )

    saved_embeddings = np.load(
        EMBEDDING_FILE,
        mmap_mode="r"
    )

    print(f"Embedding shape: {saved_embeddings.shape}")

    print(
        f"First vector sample: "
        f"{saved_embeddings[0][:10]}"
    )

    print("\nOutput files:")

    print(f"Embeddings: {EMBEDDING_FILE}")
    print(f"Metadata: {METADATA_FILE}")

    print("\nEmbedding generation completed successfully!")


if __name__ == "__main__":
    main()
