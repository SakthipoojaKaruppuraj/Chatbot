
import json
import math
import re
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed_products.csv"
OUTPUT_FILE = BASE_DIR / "data" / "prepared_documents.jsonl"

BATCH_SIZE = 5000

MAX_WORDS = 180
OVERLAP_WORDS = 30


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_value(value):
    """Convert missing values to None and clean text values."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in ("", "nan", "none", "null"):
        return None

    return re.sub(r"\s+", " ", value)


def format_field(label, value):
    """Create a readable document field."""

    value = clean_value(value)

    if value is None:
        return None

    return f"{label}: {value}"


def create_product_document(row):
    """Convert one product row into readable text."""

    fields = [
        format_field("Product ID", row["parent_asin"]),
        format_field("Product Name", row["title"]),
        format_field("Category", row["main_category"]),
        format_field("Brand / Store", row["store"]),
        format_field("Product Categories", row["categories"]),
        format_field("Average Product Rating", row["average_rating"]),
        format_field("Number of Ratings", row["rating_number"]),
        format_field("Price", row["price"]),
        format_field("Total Interactions", row["total_interactions"]),
        format_field("Unique Users", row["unique_users"]),
        format_field("Average Rating Given", row["average_rating_given"]),
        format_field("Rating Variability", row["rating_variability"]),
        format_field("Active Years", row["active_years"]),
        format_field("First Interaction", row["first_interaction"]),
        format_field("Latest Interaction", row["latest_interaction"]),
    ]

    # Remove unavailable fields
    fields = [field for field in fields if field is not None]

    return "\n".join(fields)


def split_into_chunks(text):
    """
    Split long documents into overlapping word-based chunks.

    Short documents remain as a single chunk.
    """

    words = text.split()

    if len(words) <= MAX_WORDS:
        return [text]

    chunks = []
    start = 0

    while start < len(words):

        end = start + MAX_WORDS

        chunk_words = words[start:end]

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - OVERLAP_WORDS

    return chunks


def create_metadata(row):
    """Preserve original product information as metadata."""

    metadata = {}

    for column, value in row.items():

        value = clean_value(value)

        if value is not None:
            metadata[column] = value

    return metadata


# --------------------------------------------------
# MAIN DOCUMENT PREPARATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("DOCUMENT PREPARATION AND CHUNKING")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}"
        )

    # Create output directory if necessary
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_products = 0
    total_documents = 0
    total_chunks = 0
    multi_chunk_products = 0

    print("\nLoading processed product dataset...")

    # Start a fresh output file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as output_file:

        # Read CSV in batches
        for batch_number, batch in enumerate(
            pd.read_csv(
                INPUT_FILE,
                chunksize=BATCH_SIZE
            ),
            start=1
        ):

            print(f"\nProcessing batch {batch_number}...")

            for _, row in batch.iterrows():

                product_id = clean_value(row["parent_asin"])
                product_title = clean_value(row["title"])

                # Skip invalid product records
                if product_id is None or product_title is None:
                    continue

                # Convert product row into document text
                document_text = create_product_document(row)

                if not document_text:
                    continue

                # Split only if document exceeds the limit
                chunks = split_into_chunks(document_text)

                metadata = create_metadata(row)

                total_products += 1
                total_documents += 1

                if len(chunks) > 1:
                    multi_chunk_products += 1

                # Save every chunk as an individual JSONL record
                for chunk_index, chunk_text in enumerate(chunks):

                    record = {
                        "id": f"{product_id}_{chunk_index}",
                        "text": chunk_text,
                        "metadata": {
                            **metadata,
                            "product_id": product_id,
                            "chunk_index": chunk_index,
                            "total_chunks": len(chunks)
                        }
                    }

                    output_file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    total_chunks += 1

            print(
                f"Products processed so far: {total_products}"
            )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("DOCUMENT PREPARATION SUMMARY")
    print("=" * 60)

    print(f"Products processed: {total_products}")
    print(f"Documents created: {total_documents}")
    print(f"Total chunks created: {total_chunks}")
    print(f"Products split into multiple chunks: {multi_chunk_products}")

    print(f"\nOutput saved to:\n{OUTPUT_FILE}")

    # --------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------

    print("\nValidating output...")

    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:

        first_record = file.readline()

    if first_record:

        sample = json.loads(first_record)

        print("\nFirst document preview:")
        print(json.dumps(sample, indent=4, ensure_ascii=False))

        print("\nOutput validation successful!")

    else:
        print("Warning: No documents were generated.")

    print("\nDocument preparation completed!")


if __name__ == "__main__":
    main()
