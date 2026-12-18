
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "processed_products.csv"
INDEX_PATH = BASE_DIR / "data" / "bge_category_index.faiss"
METADATA_PATH = BASE_DIR / "data" / "category_metadata.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"
DIMENSION = 768
BATCH_SIZE = 16


def main():

    print("Loading product categories...")

    df = pd.read_csv(CSV_PATH, usecols=["categories"])

    categories = (
        df["categories"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    categories = categories[
        categories.ne("")
        & categories.str.lower().ne("nan")
    ]

    category_counts = categories.value_counts()

    records = [
        {
            "category_path": str(category),
            "product_count": int(count)
        }
        for category, count in category_counts.items()
    ]

    if not records:
        raise ValueError("No valid category paths found.")

    print("Unique category paths:", len(records))

    print("\nLoading BGE model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="mps"
    )

    documents = [
        f"Product category: {record['category_path']}"
        for record in records
    ]

    print("\nGenerating category embeddings...")

    embeddings = model.encode(
        documents,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.shape != (len(records), DIMENSION):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    print("\nBuilding category FAISS index...")

    index = faiss.IndexFlatIP(DIMENSION)
    index.add(embeddings)

    if index.ntotal != len(records):
        raise ValueError("Category index count mismatch.")

    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== CATEGORY INDEX SUMMARY ==========")
    print("Unique categories:", len(records))
    print("Embedding dimensions:", DIMENSION)
    print("FAISS vectors:", index.ntotal)
    print("Index:", INDEX_PATH)
    print("Metadata:", METADATA_PATH)
    print("============================================")


if __name__ == "__main__":
    main()

