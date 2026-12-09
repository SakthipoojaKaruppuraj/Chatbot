
import os
import sys
import pandas as pd
from datasets import load_dataset

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_NAME = "athrvmrjkr/athrv-review-dataset"
DATA_FILE = "engineered/analytics_products.parquet"
SAMPLE_SIZE = 10000

print("=" * 60)
print("DATASET ANALYSIS")
print("=" * 60)


# ==========================================
# 2. LOAD DATASET USING STREAMING
# ==========================================

print("\nLoading dataset...")

dataset = load_dataset(
    DATASET_NAME,
    data_files=DATA_FILE,
    split="train",
    streaming=True
)

# Retrieve the first 10,000 records
sample = list(dataset.take(SAMPLE_SIZE))

df = pd.DataFrame(sample)

print("Dataset sample loaded successfully!")
print("Sample size:", len(df))


# ==========================================
# 3. BASIC DATASET INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("BASIC DATASET INFORMATION")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# ==========================================
# 4. MISSING VALUE ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("MISSING VALUE ANALYSIS")
print("=" * 60)

missing_values = df.isnull().sum()

missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

missing_report = pd.DataFrame({
    "Missing_Count": missing_values,
    "Missing_Percentage": missing_percentage
})

print(
    missing_report.sort_values(
        by="Missing_Percentage",
        ascending=False
    )
)

# ==========================================
# 5. DUPLICATE ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

duplicate_rows = df.duplicated().sum()

duplicate_products = (
    df["parent_asin"].duplicated().sum()
)

print("Duplicate Rows:", duplicate_rows)

print("Duplicate Product IDs:", duplicate_products)

# ==========================================
# 6. NUMERICAL ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("NUMERICAL ANALYSIS")
print("=" * 60)

numeric_columns = [
    "average_rating",
    "rating_number",
    "total_interactions",
    "unique_users",
    "average_rating_given",
    "rating_variability",
    "active_years"
]

print(df[numeric_columns].describe())

# ==========================================
# 7. PRODUCT CATEGORY ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("PRODUCT CATEGORY ANALYSIS")
print("=" * 60)

print(
    df["main_category"]
    .value_counts()
    .head(15)
)

# ==========================================
# 8. BRAND ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("TOP BRANDS")
print("=" * 60)

print(
    df["store"]
    .value_counts()
    .head(15)
)

# ==========================================
# 9. RATING ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("RATING ANALYSIS")
print("=" * 60)

rating_distribution = df["average_rating"].describe()

print(rating_distribution)

print("\nRating Groups:")

print(
    df["average_rating"]
    .value_counts(bins=10)
    .sort_index()
)

# ==========================================
# 10. PRICE ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("PRICE ANALYSIS")
print("=" * 60)

df["price_numeric"] = pd.to_numeric(
    df["price"],
    errors="coerce"
)

print("\nPrice Statistics:")

print(df["price_numeric"].describe())

print(
    "\nMissing or Invalid Prices:",
    df["price_numeric"].isnull().sum()
)

# ==========================================
# 11. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("DATASET ANALYSIS COMPLETED")
print("=" * 60)

# Flush output and exit directly to avoid a macOS libarrow C++ ThreadPool::~ThreadPool()
# shutdown deadlock in __cxa_finalize_ranges when Arrow streaming stops early.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)