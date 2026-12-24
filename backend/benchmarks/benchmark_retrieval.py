
import json
import time
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

# Load benchmark indexes
minilm_index = faiss.read_index("data/benchmark_10k_minilm.faiss")
bge_index = faiss.read_index("data/benchmark_10k_bge.faiss")

# Load sampled documents
with open("data/benchmark_10k_documents.jsonl", "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f]

# Load models
print("Loading MiniLM...")
minilm_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Loading BGE...")
bge_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

# Test queries
queries = [
    "Laptops featuring 16GB RAM",
    "Wireless Bluetooth speakers",
    "Waterproof Bluetooth speakers",
    "Budget gaming laptops",
    "Noise cancelling headphones",
]

def search(model, index, query, model_name, top_k=5):

    if model_name == "BGE":
        query = "Represent this sentence for searching relevant passages: " + query

    start = time.perf_counter()

    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embedding = np.asarray(embedding, dtype=np.float32)

    scores, indices = index.search(embedding, top_k)

    elapsed = (time.perf_counter() - start) * 1000

    print(f"\n{model_name} | Query latency: {elapsed:.2f} ms")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        doc = documents[idx]

        print(f"\n{rank}. Score: {score:.4f}")
        print(doc["text"][:350])


for query in queries:

    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("=" * 90)

    search(minilm_model, minilm_index, query, "MiniLM")
    search(bge_model, bge_index, query, "BGE")
