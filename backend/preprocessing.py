
import json
import re
from itertools import islice
from pathlib import Path

import pandas as pd
from datasets import load_dataset


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_NAME = "athrvmrjkr/athrv-review-dataset"

DATA_FILE = "engineered/analytics_products.parquet"

MAX_RECORDS = 250_000
BATCH_SIZE = 1000

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data"

OUTPUT_FILE = OUTPUT_DIR / "processed_products.csv"


# ============================================================
# DATASET COLUMNS
# ============================================================

EXPECTED_COLUMNS = [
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
]


TEXT_COLUMNS = [
    "parent_asin",
    "title",
    "main_category",
    "store"
]


NUMERIC_COLUMNS = [
    "average_rating",
    "rating_number",
    "total_interactions",
    "unique_users",
    "average_rating_given",
    "rating_variability",
    "active_years"
]


DATE_COLUMNS = [
    "first_interaction",
    "latest_interaction"
]


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(value):

    if value is None or value is pd.NA:
        return pd.NA

    if pd.isna(value):
        return pd.NA

    text = str(value).strip()

    text = re.sub(r"\s+", " ", text)

    if not text:
        return pd.NA

    return text


# ============================================================
# CATEGORY CLEANING
# ============================================================

def clean_categories(value):

    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)

    return clean_text(value)


# ============================================================
# PRICE CLEANING
# ============================================================

def clean_price(value):

    if value is None or value is pd.NA:
        return pd.NA

    if pd.isna(value):
        return pd.NA

    if isinstance(value, (int, float)):
        return value

    text = str(value).strip()
    text = text.replace(",", "")

    match = re.fullmatch(
        r"[^0-9.+-]*([+-]?(?:\d+(?:\.\d*)?|\.\d+))[^0-9.+-]*",
        text
    )

    if match:
        return float(match.group(1))

    return pd.NA


# ============================================================
# DATA PREPROCESSING
# ============================================================

def preprocess_batch(df):

    df = df.copy()

    # Validate columns
    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    df = df[EXPECTED_COLUMNS]

    # Clean text columns
    for column in TEXT_COLUMNS:

        df[column] = (
            df[column]
            .map(clean_text)
            .astype("string")
        )

    # Clean categories
    df["categories"] = (
        df["categories"]
        .map(clean_categories)
        .astype("string")
    )

    # Handle missing categorical values
    df["main_category"] = df["main_category"].fillna("Unknown")
    df["store"] = df["store"].fillna("Unknown")

    # Convert price into numeric format
    df["price"] = pd.to_numeric(
        df["price"].map(clean_price),
        errors="coerce"
    )

    # Convert numerical columns
    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Convert date columns
    for column in DATE_COLUMNS:

        dates = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True
        )

        df[column] = dates.dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    # Remove records without product ID or title
    original_count = len(df)

    df = df.dropna(
        subset=["parent_asin", "title"]
    )

    invalid_records = original_count - len(df)

    # Remove duplicates within current batch
    original_count = len(df)

    df = df.drop_duplicates(
        subset=["parent_asin"],
        keep="first"
    )

    duplicate_records = original_count - len(df)

    return df, invalid_records, duplicate_records


# ============================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("PRODUCT DATA PREPROCESSING")
    print("=" * 60)

    print(f"\nMaximum records: {MAX_RECORDS:,}")
    print(f"Batch size: {BATCH_SIZE:,}")

    # Load dataset using streaming
    print("\nLoading Hugging Face dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        data_files=DATA_FILE,
        split="train",
        streaming=True
    )

    print("Dataset connection successful!")

    # Prepare output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous output
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    # Initialize tracking variables
    total_records = 0
    total_cleaned = 0
    total_invalid = 0
    total_duplicates = 0

    seen_product_ids = set()

    first_batch = True

    iterator = iter(dataset)

    print("\nStarting batch preprocessing...")

    # Process only MAX_RECORDS
    while total_records < MAX_RECORDS:

        remaining_records = MAX_RECORDS - total_records

        current_batch_size = min(
            BATCH_SIZE,
            remaining_records
        )

        records = list(
            islice(iterator, current_batch_size)
        )

        if not records:
            print("\nDataset ended before reaching the record limit.")
            break

        total_records += len(records)

        df = pd.DataFrame(records)

        # Preprocess current batch
        df, invalid, duplicates = preprocess_batch(df)

        total_invalid += invalid
        total_duplicates += duplicates

        # Remove duplicates across batches
        new_product_mask = ~df["parent_asin"].isin(
            seen_product_ids
        )

        global_duplicates = (
            len(df) - new_product_mask.sum()
        )

        total_duplicates += global_duplicates

        df = df.loc[new_product_mask].copy()

        seen_product_ids.update(
            df["parent_asin"].tolist()
        )

        # Save cleaned batch to CSV
        if not df.empty:

            df.to_csv(
                OUTPUT_FILE,
                index=False,
                mode="w" if first_batch else "a",
                header=first_batch,
                encoding="utf-8"
            )

            first_batch = False

            total_cleaned += len(df)

        print(
            f"Processed: {total_records:,}/{MAX_RECORDS:,} | "
            f"Cleaned: {total_cleaned:,}"
        )

    # Final validation
    if first_batch:
        raise ValueError(
            "No valid product records were found."
        )

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    print("Total records read:", total_records)
    print("Valid cleaned records:", total_cleaned)
    print("Invalid records removed:", total_invalid)
    print("Duplicate records removed:", total_duplicates)

    print("\nSaved dataset:", OUTPUT_FILE)

    # Verify saved CSV
    print("\nValidating output CSV...")

    validation_df = pd.read_csv(
        OUTPUT_FILE,
        nrows=5
    )

    print("Output columns:", len(validation_df.columns))
    print("Preview shape:", validation_df.shape)

    print("\nOutput preview:")
    print(validation_df.head())

    print("\nPreprocessing completed successfully!")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
