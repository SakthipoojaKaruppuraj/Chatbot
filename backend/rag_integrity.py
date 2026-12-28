
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SOURCE_PATH = DATA_DIR / "prepared_documents.jsonl"
INDEX_PATH = DATA_DIR / "bge_product_index.faiss"
METADATA_PATH = DATA_DIR / "embedding_metadata.jsonl"
OFFSETS_PATH = DATA_DIR / "metadata_offsets.npy"

PRODUCTS_PATH = DATA_DIR / "processed_products.csv"
CATEGORY_INDEX_PATH = DATA_DIR / "bge_category_index.faiss"
CATEGORY_METADATA_PATH = DATA_DIR / "category_metadata.json"

MANIFEST_PATH = DATA_DIR / "rag_manifest.json"

EXPECTED_MODEL = "BAAI/bge-base-en-v1.5"
EXPECTED_DIMENSION = 768
EXPECTED_CATEGORY_DIMENSION = 768
MANIFEST_VERSION = 2


def sha256_file(path):
    """Calculate a file's SHA-256 fingerprint."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def verify_source_metadata_alignment():
    """Verify every source record matches its metadata counterpart."""

    checked = 0

    with open(SOURCE_PATH, encoding="utf-8") as source, \
         open(METADATA_PATH, encoding="utf-8") as metadata:

        for line_number, (source_line, metadata_line) in enumerate(
            zip(source, metadata), start=1
        ):
            source_record = json.loads(source_line)
            metadata_record = json.loads(metadata_line)

            if (
                source_record.get("id") != metadata_record.get("id")
                or source_record.get("text") != metadata_record.get("text")
            ):
                raise ValueError(
                    f"Source/metadata mismatch at line {line_number}"
                )

            checked += 1

        if next(source, None) is not None or next(metadata, None) is not None:
            raise ValueError("Source and metadata record counts differ.")

    return checked


def build_metadata_offsets():
    """Generate byte offsets for non-empty metadata records."""

    offsets = []

    with open(METADATA_PATH, "rb") as file:
        while True:
            position = file.tell()
            line = file.readline()

            if not line:
                break

            if line.strip():
                offsets.append(position)

    offsets = np.asarray(offsets, dtype=np.int64)

    np.save(OFFSETS_PATH, offsets)

    return offsets


def validate_offsets(offsets, metadata_size):
    """Validate metadata offsets."""

    if offsets.ndim != 1:
        raise ValueError("Metadata offsets must be one-dimensional.")

    if offsets.dtype != np.int64:
        raise ValueError("Metadata offsets must use int64.")

    if len(offsets) == 0:
        raise ValueError("Metadata offsets cannot be empty.")

    if np.any(offsets < 0):
        raise ValueError("Negative metadata offset detected.")

    if np.any(offsets >= metadata_size):
        raise ValueError("Metadata offset exceeds file boundaries.")

    if np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("Metadata offsets must be strictly increasing.")
    
    with open(METADATA_PATH, "rb") as file:
        for offset in offsets:
            if offset > 0:
                file.seek(int(offset) - 1)

                if file.read(1) != b"\n":
                    raise ValueError(
                        "Metadata offset does not point to a line boundary."
                    ) 

def validate_metadata_records(offsets):
    """Validate metadata JSON records and required structure."""

    with open(METADATA_PATH, "rb") as file:
        for vector_id, offset in enumerate(offsets):

            file.seek(int(offset))
            line = file.readline()

            if not line:
                raise ValueError(
                    f"Missing metadata record at vector ID {vector_id}"
                )

            record = json.loads(line.decode("utf-8"))

            if not isinstance(record, dict):
                raise ValueError("Metadata record must be an object.")

            if not isinstance(record.get("id"), str):
                raise ValueError(
                    f"Invalid metadata ID at vector ID {vector_id}"
                )

            if not isinstance(record.get("text"), str) or not record["text"]:
                raise ValueError(
                    f"Invalid metadata text at vector ID {vector_id}"
                )

            metadata = record.get("metadata")

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata object at vector ID {vector_id}"
                )

            if not isinstance(metadata.get("parent_asin"), str):
                raise ValueError(
                    f"Missing parent_asin at vector ID {vector_id}"
                )
                
            product_id = metadata.get("product_id")

            if (
                not isinstance(product_id, str)
                or product_id != metadata["parent_asin"]
            ):
                raise ValueError(
                    f"Product ID mismatch at vector ID {vector_id}"
                )
                
def validate_category_files():
    """Validate category index and its metadata."""

    for path in (CATEGORY_INDEX_PATH, CATEGORY_METADATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    category_index = faiss.read_index(str(CATEGORY_INDEX_PATH))

    if not isinstance(category_index, faiss.IndexFlatIP):
        raise ValueError("Invalid category FAISS index type.")

    if category_index.d != EXPECTED_CATEGORY_DIMENSION:
        raise ValueError("Category embedding dimension mismatch.")

    if category_index.ntotal <= 0:
        raise ValueError("Category FAISS index is empty.")

    with open(CATEGORY_METADATA_PATH, encoding="utf-8") as file:
        categories = json.load(file)

    if not isinstance(categories, list) or not categories:
        raise ValueError("Category metadata must be a non-empty list.")

    if category_index.ntotal != len(categories):
        raise ValueError("Category index and metadata count mismatch.")

    for position, record in enumerate(categories):

        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid category metadata record at position {position}."
            )

        category_path = record.get("category_path")
        product_count = record.get("product_count")

        if not isinstance(category_path, str) or not category_path.strip():
            raise ValueError(
                f"Invalid category path at position {position}."
            )

        if (
            isinstance(product_count, bool)
            or not isinstance(product_count, int)
            or product_count <= 0
        ):
            raise ValueError(
                f"Invalid product count at position {position}."
            )

    return category_index, categories

def validate_products_dataset():
    """Validate the structured product dataset schema."""

    import pandas as pd

    if not PRODUCTS_PATH.is_file():
        raise FileNotFoundError(PRODUCTS_PATH)

    required_columns = {
        "parent_asin",
        "title",
        "main_category",
        "average_rating",
        "rating_number",
        "price",
        "store",
        "categories",
        "total_interactions",
        "unique_users",
        "average_rating_given",
        "rating_variability",
        "active_years",
        "first_interaction",
        "latest_interaction"
    }

    columns = set(pd.read_csv(PRODUCTS_PATH, nrows=0).columns)

    missing_columns = required_columns - columns

    if missing_columns:
        raise ValueError(
            f"Product dataset missing columns: {sorted(missing_columns)}"
        )


def verify_existing_alignment():
    """Verify existing files before creating a trusted manifest."""

    for path in (
        SOURCE_PATH,
        INDEX_PATH,
        METADATA_PATH,
        PRODUCTS_PATH,
        CATEGORY_INDEX_PATH,
        CATEGORY_METADATA_PATH
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
        
    print("[RAG INTEGRITY] Checking structured product dataset...")
    validate_products_dataset()

    print("[RAG INTEGRITY] Checking source/metadata alignment...")

    source_count = verify_source_metadata_alignment()

    print("[RAG INTEGRITY] Checking FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))
    
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Invalid product FAISS index type.")


    if index.d != EXPECTED_DIMENSION:
        raise ValueError("Unexpected FAISS embedding dimension.")

    if index.ntotal != source_count:
        raise ValueError(
            "FAISS vector count does not match source document count."
        )

    print("[RAG INTEGRITY] Generating metadata offsets...")

    offsets = build_metadata_offsets()

    if len(offsets) != index.ntotal:
        raise ValueError("Metadata offset count does not match FAISS index.")

    validate_offsets(offsets, METADATA_PATH.stat().st_size)
    validate_metadata_records(offsets)
    
    print("[RAG INTEGRITY] Checking category index...")
    category_index, categories = validate_category_files()

    print("[RAG INTEGRITY] Existing alignment verified.")

    return index, offsets, category_index


def create_manifest():
    """Create a manifest only after verifying existing alignment."""

    index, offsets, category_index = verify_existing_alignment()

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "embedding_model": EXPECTED_MODEL,
        "embedding_dimension": index.d,
        "index_type": type(index).__name__,
        "vector_count": index.ntotal,
        "metadata_record_count": len(offsets),

        "source_sha256": sha256_file(SOURCE_PATH),
        "index_sha256": sha256_file(INDEX_PATH),
        "metadata_sha256": sha256_file(METADATA_PATH),
        "offsets_sha256": sha256_file(OFFSETS_PATH),

        "products_sha256": sha256_file(PRODUCTS_PATH),
        "category_index_sha256": sha256_file(CATEGORY_INDEX_PATH),
        "category_metadata_sha256": sha256_file(CATEGORY_METADATA_PATH),
        
        "category_embedding_dimension": category_index.d,
        "category_vector_count": category_index.ntotal,
        "category_index_type": type(category_index).__name__,
    }

    temporary_path = MANIFEST_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    temporary_path.replace(MANIFEST_PATH)

    print("[RAG INTEGRITY] Manifest created:", MANIFEST_PATH)


def verify_manifest():
    """Verify existing files against the trusted manifest."""

    if not MANIFEST_PATH.is_file():
        print("[MANIFEST_VALIDATION_ERROR] RAG manifest file is missing.")
        raise FileNotFoundError(
            "RAG manifest is missing. Run the verified manifest "
            "creation process manually."
        )

    try:
        with open(MANIFEST_PATH, encoding="utf-8") as file:
            manifest = json.load(file)
    except json.JSONDecodeError as exc:
        print(f"[MANIFEST_VALIDATION_ERROR] RAG manifest contains invalid JSON: {exc}")
        raise ValueError("RAG manifest contains invalid JSON.") from exc
        
    if not isinstance(manifest, dict):
        print("[MANIFEST_VALIDATION_ERROR] RAG manifest must be a JSON object.")
        raise ValueError("RAG manifest must be a JSON object.")

    if manifest.get("manifest_version") != MANIFEST_VERSION:
        print("[MANIFEST_VALIDATION_ERROR] Unsupported RAG manifest version.")
        raise ValueError("Unsupported RAG manifest version.")

    expected_files = {
        "source_sha256": SOURCE_PATH,
        "index_sha256": INDEX_PATH,
        "metadata_sha256": METADATA_PATH,
        "offsets_sha256": OFFSETS_PATH,
        "products_sha256": PRODUCTS_PATH,
        "category_index_sha256": CATEGORY_INDEX_PATH,
        "category_metadata_sha256": CATEGORY_METADATA_PATH
    }

    for key, path in expected_files.items():

        if not path.is_file():
            print(f"[INDEX_VALIDATION_ERROR] Required RAG file missing: {path.name}")
            raise FileNotFoundError(path)

        if sha256_file(path) != manifest.get(key):
            print(
                f"[INDEX_VALIDATION_ERROR] SHA-256 mismatch for {path.name}."
            )
            raise ValueError(
                f"RAG integrity verification failed: {path.name}"
            )
            
    print("[RAG INTEGRITY] Checking structured product dataset...")
    validate_products_dataset()

    index = faiss.read_index(str(INDEX_PATH))
    
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Invalid product FAISS index type.")

    if manifest.get("index_type") != type(index).__name__:
        raise ValueError("Manifest product index type mismatch.")

    if manifest.get("embedding_dimension") != index.d:
        raise ValueError("Manifest embedding dimension mismatch.")

    offsets = np.load(OFFSETS_PATH, mmap_mode="r")

    if index.d != EXPECTED_DIMENSION:
        raise ValueError("FAISS dimension mismatch.")

    if index.ntotal != manifest.get("vector_count"):
        raise ValueError("FAISS vector count mismatch.")

    if index.ntotal != len(offsets):
        raise ValueError("Index and metadata offset counts differ.")

    if len(offsets) != manifest.get("metadata_record_count"):
        raise ValueError("Manifest metadata count mismatch.")

    if manifest.get("embedding_model") != EXPECTED_MODEL:
        raise ValueError("Embedding model mismatch.")

    validate_offsets(offsets, METADATA_PATH.stat().st_size)
    category_index, categories = validate_category_files()
    
    if manifest.get("category_index_type") != type(category_index).__name__:
        raise ValueError("Manifest category index type mismatch.")

    if manifest.get("category_embedding_dimension") != category_index.d:
        raise ValueError("Manifest category embedding dimension mismatch.")

    if manifest.get("category_vector_count") != category_index.ntotal:
        raise ValueError("Manifest category vector count mismatch.")

    print("[RAG INTEGRITY] Manifest verification successful.")
