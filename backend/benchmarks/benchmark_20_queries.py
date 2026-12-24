import json
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load benchmark documents
documents = []

with open("data/benchmark_10k_documents.jsonl", "r") as f:
    for line in f:
        documents.append(json.loads(line))

# Load indexes
minilm_index = faiss.read_index("data/benchmark_10k_minilm.faiss")
bge_index = faiss.read_index("data/benchmark_10k_bge.faiss")

# Load models
print("Loading MiniLM...")
minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Loading BGE...")
bge = SentenceTransformer("BAAI/bge-base-en-v1.5")

queries = [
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

def search(model, index, query, prefix=""):
    encoded_query = model.encode(
        [prefix + query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    start = time.perf_counter()
    scores, indices = index.search(encoded_query, 5)
    latency = (time.perf_counter() - start) * 1000

    results = []
    for idx in indices[0]:
        if idx < 0:
            continue
        results.append(documents[idx].get("text", str(documents[idx])))

    return results, latency


# Warm-up both models
minilm.encode(["wireless Bluetooth speakers"], normalize_embeddings=True)
bge.encode(
    ["Represent this sentence for searching relevant passages: wireless Bluetooth speakers"],
    normalize_embeddings=True
)

for number, query in enumerate(queries, 1):
    print("\n" + "=" * 100)
    print(f"QUERY {number}: {query}")
    print("=" * 100)

    minilm_results, minilm_times = [], []
    bge_results, bge_times = [], []

    # Repeat retrieval for stable latency measurement
    for _ in range(3):
        results, latency = search(minilm, minilm_index, query)
        minilm_results = results
        minilm_times.append(latency)

        results, latency = search(
            bge,
            bge_index,
            query,
            prefix="Represent this sentence for searching relevant passages: "
        )
        bge_results = results
        bge_times.append(latency)

    print(f"\nMINILM | Median latency: {np.median(minilm_times):.2f} ms")
    for i, result in enumerate(minilm_results, 1):
        print(f"{i}. {result[:300]}")

    print(f"\nBGE | Median latency: {np.median(bge_times):.2f} ms")
    for i, result in enumerate(bge_results, 1):
        print(f"{i}. {result[:300]}")

print("\n" + "=" * 100)
print("20-QUERY BENCHMARK COMPLETED")
