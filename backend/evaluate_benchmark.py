
import json
import time
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_PATH = BASE_DIR / "data" / "benchmark_10k_documents.jsonl"
MINILM_INDEX_PATH = BASE_DIR / "data" / "benchmark_10k_minilm.faiss"
BGE_INDEX_PATH = BASE_DIR / "data" / "benchmark_10k_bge.faiss"

OUTPUT_PATH = BASE_DIR / "data" / "benchmark_candidates.json"

TOP_K = 10

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


QUERIES = [
    "Laptops featuring 16GB RAM",
    "Laptops with 512GB SSD storage",
    "Lightweight laptops for students",
    "High-performance gaming laptops",
    "Affordable laptops for everyday use",
    "Wireless Bluetooth speakers",
    "Waterproof Bluetooth speakers for outdoor use",
    "Portable speakers with long battery life",
    "Noise cancelling headphones",
    "Wireless earbuds for listening to music",
    "Smartphones with excellent camera quality",
    "Budget smartphones with large storage",
    "Tablets suitable for online classes",
    "Digital cameras for professional photography",
    "4K monitors for gaming",
    "Mechanical keyboards for programmers",
    "Wireless mouse for office work",
    "External hard drives for data backup",
    "Power banks with high battery capacity",
    "Smartwatches with fitness tracking features",
]


def load_documents():
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def retrieve(model, index, documents, query, model_name):

    formatted_query = (
        BGE_PREFIX + query if model_name == "BGE" else query
    )

    start = time.perf_counter()

    embedding = model.encode(
        [formatted_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embedding_time = (time.perf_counter() - start) * 1000

    embedding = np.asarray(embedding, dtype=np.float32)

    start = time.perf_counter()

    scores, indices = index.search(embedding, TOP_K)

    search_time = (time.perf_counter() - start) * 1000

    results = []

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        metadata = documents[idx]["metadata"]

        results.append({
            "rank": rank,
            "score": float(score),
            "parent_asin": metadata["parent_asin"],
            "title": metadata.get("title", ""),
            "category": metadata.get("main_category", ""),
            "store": metadata.get("store", ""),
        })

    return {
        "results": results,
        "embedding_latency_ms": round(embedding_time, 3),
        "search_latency_ms": round(search_time, 3),
        "total_latency_ms": round(
            embedding_time + search_time, 3
        ),
    }


def main():

    print("Loading benchmark documents...")

    documents = load_documents()

    minilm_index = faiss.read_index(str(MINILM_INDEX_PATH))
    bge_index = faiss.read_index(str(BGE_INDEX_PATH))

    if len(documents) != minilm_index.ntotal:
        raise ValueError("MiniLM index/document count mismatch")

    if len(documents) != bge_index.ntotal:
        raise ValueError("BGE index/document count mismatch")

    print("Loading MiniLM...")
    minilm_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Loading BGE...")
    bge_model = SentenceTransformer(
        "BAAI/bge-base-en-v1.5"
    )

    # Warm-up
    minilm_model.encode(["wireless Bluetooth speakers"])
    bge_model.encode([BGE_PREFIX + "wireless Bluetooth speakers"])

    benchmark_results = []

    for number, query in enumerate(QUERIES, start=1):

        print(f"\n[{number}/{len(QUERIES)}] {query}")

        minilm_result = retrieve(
            minilm_model, minilm_index, documents, query, "MiniLM"
        )

        bge_result = retrieve(
            bge_model, bge_index, documents, query, "BGE"
        )

        benchmark_results.append({
            "query_id": number,
            "query": query,
            "MiniLM": minilm_result,
            "BGE": bge_result,
        })

        print(
            "MiniLM:",
            minilm_result["total_latency_ms"], "ms"
        )
        print(
            "BGE:",
            bge_result["total_latency_ms"], "ms"
        )

    output = {
        "description": "MiniLM vs BGE top-10 retrieval candidates",
        "total_queries": len(QUERIES),
        "top_k": TOP_K,
        "results": benchmark_results,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\nCandidate generation completed.")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
