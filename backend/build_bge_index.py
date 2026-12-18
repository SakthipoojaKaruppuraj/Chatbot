
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import faiss
import torch
import numpy as np

from sentence_transformers import SentenceTransformer

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)

MODEL_NAME = "BAAI/bge-base-en-v1.5"

DOCUMENT_PATH = "data/prepared_documents.jsonl"
OUTPUT_PATH = "data/bge_product_index.faiss"
CHECKPOINT_PATH = "data/bge_product_index_checkpoint.faiss"

BATCH_SIZE = 16
EXPECTED_DIMENSION = 768
CHECKPOINT_INTERVAL = 10000

print("Loading BGE model...", flush=True)

model = SentenceTransformer(MODEL_NAME, device="mps")

print("BGE model loaded.", flush=True)

index = faiss.IndexFlatIP(EXPECTED_DIMENSION)

total_documents = 0
batch_texts = []

print("Building BGE FAISS index...", flush=True)

with open(DOCUMENT_PATH, "r", encoding="utf-8") as file:

    for line in file:

        record = json.loads(line)
        text = record.get("text", "").strip()

        if not text:
            raise ValueError(
                f"Empty document at position {total_documents}"
            )

        batch_texts.append(text)

        if len(batch_texts) == BATCH_SIZE:

            embeddings = model.encode(
                batch_texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            embeddings = np.asarray(
                embeddings, dtype=np.float32
            )

            if embeddings.shape != (
                len(batch_texts), EXPECTED_DIMENSION
            ):
                raise ValueError("Unexpected embedding shape")

            index.add(embeddings)
            total_documents += len(batch_texts)
            batch_texts.clear()

            if total_documents % CHECKPOINT_INTERVAL == 0:
                faiss.write_index(index, CHECKPOINT_PATH)
                print(
                    f"Checkpoint saved: {total_documents}",
                    flush=True
                )

            if total_documents % 1000 == 0:
                print(f"Indexed: {total_documents}", flush=True)

    if batch_texts:

        embeddings = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        embeddings = np.asarray(
            embeddings, dtype=np.float32
        )

        if embeddings.shape != (
            len(batch_texts), EXPECTED_DIMENSION
        ):
            raise ValueError("Unexpected embedding shape")

        index.add(embeddings)
        total_documents += len(batch_texts)

print("\nValidating index...", flush=True)

if index.ntotal != total_documents:
    raise ValueError("Document count mismatch")

if index.d != EXPECTED_DIMENSION:
    raise ValueError("Embedding dimension mismatch")

print("Saving final BGE index...", flush=True)

faiss.write_index(index, OUTPUT_PATH)

print("\n========== BGE INDEX RESULTS ==========")
print("Total documents:", total_documents)
print("FAISS vectors:", index.ntotal)
print("Dimensions:", index.d)
print("Saved:", OUTPUT_PATH)
print("=======================================")
