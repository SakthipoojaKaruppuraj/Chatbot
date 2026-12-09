
import json
from pathlib import Path

import faiss
import numpy as np


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

EMBEDDINGS_PATH = DATA_DIR / "product_embeddings.npy"
METADATA_PATH = DATA_DIR / "embedding_metadata.jsonl"

INDEX_PATH = DATA_DIR / "product_index.faiss"
OFFSETS_PATH = DATA_DIR / "metadata_offsets.npy"

BATCH_SIZE = 10_000


# --------------------------------------------------
# 2. BUILD METADATA OFFSETS
# --------------------------------------------------

def build_metadata_offsets():

    print("\nReading metadata file...")

    offsets = []

    with open(METADATA_PATH, "rb") as file:
        while True:
            position = file.tell()
            line = file.readline()

            if not line:
                break

            if line.strip():
                offsets.append(position)

    offsets = np.array(offsets, dtype=np.int64)

    np.save(OFFSETS_PATH, offsets)

    print("Metadata records:", len(offsets))

    return offsets


# --------------------------------------------------
# 3. CREATE FAISS INDEX
# --------------------------------------------------

def create_vector_index():

    print("\nLoading embeddings...")

    embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r"
    )

    total_vectors, dimensions = embeddings.shape

    print("Total vectors:", total_vectors)
    print("Dimensions:", dimensions)

    if embeddings.dtype != np.float32:
        raise ValueError("Embeddings must have float32 dtype.")

    print("\nCreating FAISS index...")

    index = faiss.IndexFlatIP(dimensions)

    print("\nAdding vectors in batches...")

    for start in range(0, total_vectors, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_vectors)

        batch = np.ascontiguousarray(
            embeddings[start:end],
            dtype=np.float32
        )

        index.add(batch)

        print(f"Indexed {end}/{total_vectors} vectors")

    print("\nBuilding metadata offsets...")

    offsets = build_metadata_offsets()

    if len(offsets) != total_vectors:
        raise ValueError(
            f"Count mismatch: {total_vectors} vectors "
            f"but {len(offsets)} metadata records."
        )

    print("\nSaving FAISS index...")

    faiss.write_index(index, str(INDEX_PATH))

    print("\nVector database created successfully!")

    print("Total indexed vectors:", index.ntotal)
    print("Vector dimensions:", index.d)

    return index, offsets


# --------------------------------------------------
# 4. SEARCH SIMILAR PRODUCTS
# --------------------------------------------------

def search_similar_products(index, offsets, query_vector, top_k=5):

    query_vector = np.asarray(
        query_vector,
        dtype=np.float32
    ).reshape(1, -1)

    if query_vector.shape[1] != index.d:
        raise ValueError("Query vector dimension mismatch.")

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    results = []

    with open(METADATA_PATH, "rb") as file:

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            file.seek(int(offsets[idx]))
            record = json.loads(file.readline())

            results.append({
                "similarity_score": float(score),
                "metadata": record
            })

    return results


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    index, offsets = create_vector_index()

    print("\nTesting similarity search...")

    embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r"
    )

    # Use an existing product embedding for this test.
    sample_query = np.array(
        embeddings[0],
        dtype=np.float32
    )

    results = search_similar_products(
        index,
        offsets,
        sample_query,
        top_k=5
    )

    print("\nTop 5 similar product records:")

    for position, result in enumerate(results, start=1):

        print(f"\nResult {position}")
        print("Similarity:", round(result["similarity_score"], 4))
        print(
            json.dumps(
                result["metadata"],
                indent=2,
                ensure_ascii=False
            )
        )
