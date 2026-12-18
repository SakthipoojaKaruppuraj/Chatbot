
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import time
import numpy as np
import torch
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SAMPLE_SIZE = 10_000
BATCH_SIZE = 16

DOCUMENTS_PATH = Path("data/prepared_documents.jsonl")
MINILM_EMBEDDINGS_PATH = Path("data/product_embeddings.npy")

SAMPLE_DOCUMENTS_PATH = Path("data/benchmark_10k_documents.jsonl")
MINILM_INDEX_PATH = Path("data/benchmark_10k_minilm.faiss")
BGE_INDEX_PATH = Path("data/benchmark_10k_bge.faiss")

MODEL_NAME = "BAAI/bge-base-en-v1.5"

torch.set_num_threads(4)
faiss.omp_set_num_threads(1)


def build_index(embeddings, dimension, output_path):
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(output_path))

    print(f"Saved: {output_path}")
    print(f"Vectors: {index.ntotal}")


def main():

    outputs = [
        SAMPLE_DOCUMENTS_PATH,
        MINILM_INDEX_PATH,
        BGE_INDEX_PATH,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"{path} already exists. Rename or remove the old benchmark file first."
            )

    print("\nCounting documents...")

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        total_documents = sum(1 for _ in file)

    print("Total documents:", total_documents)

    if total_documents < SAMPLE_SIZE:
        raise ValueError("Not enough documents for benchmark.")

    # Select evenly spaced documents across the full dataset.
    sample_indices = np.linspace(
        0,
        total_documents - 1,
        SAMPLE_SIZE,
        dtype=np.int64,
    )

    selected_indices = set(sample_indices.tolist())
    selected_documents = []

    print("\nSelecting representative documents...")

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i in selected_indices:
                selected_documents.append(json.loads(line))

    assert len(selected_documents) == SAMPLE_SIZE

    texts = [doc["text"] for doc in selected_documents]

    with open(SAMPLE_DOCUMENTS_PATH, "w", encoding="utf-8") as file:
        for doc in selected_documents:
            file.write(json.dumps(doc) + "\n")

    print("Selected documents:", len(texts))

    # --------------------------------------------------
    # MINI LM BENCHMARK INDEX
    # --------------------------------------------------

    print("\nBuilding MiniLM benchmark index...")

    start = time.perf_counter()

    original_embeddings = np.load(
        MINILM_EMBEDDINGS_PATH,
        mmap_mode="r",
    )

    if len(original_embeddings) != total_documents:
        raise ValueError(
            "Document count and MiniLM embedding count do not match."
        )

    minilm_embeddings = np.asarray(
        original_embeddings[sample_indices],
        dtype=np.float32,
    )

    build_index(
        minilm_embeddings,
        384,
        MINILM_INDEX_PATH,
    )

    print(
        "MiniLM indexing time:",
        round(time.perf_counter() - start, 2),
        "seconds",
    )

    del original_embeddings, minilm_embeddings

    # --------------------------------------------------
    # BGE BENCHMARK INDEX
    # --------------------------------------------------

    print("\nLoading BGE model on CPU...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

    print("BGE model loaded.")

    print("\nGenerating BGE embeddings...")

    start = time.perf_counter()

    bge_embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    bge_embeddings = np.asarray(
        bge_embeddings,
        dtype=np.float32,
    )

    print("BGE embedding shape:", bge_embeddings.shape)

    build_index(
        bge_embeddings,
        768,
        BGE_INDEX_PATH,
    )

    print(
        "BGE embedding and indexing time:",
        round(time.perf_counter() - start, 2),
        "seconds",
    )

    print("\nBenchmark indexes created successfully!")


if __name__ == "__main__":
    main()
