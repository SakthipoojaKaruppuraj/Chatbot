
from datasets import load_dataset

# -----------------------------------
# 1. Dataset Configuration
# -----------------------------------

DATASET_NAME = "athrvmrjkr/athrv-review-dataset"
SPLIT = "train"

# -----------------------------------
# 2. Connect to Hugging Face
# -----------------------------------

print("=" * 60)
print("CONNECTING TO HUGGING FACE")
print("=" * 60)

try:
    dataset = load_dataset(
        DATASET_NAME,
        split=SPLIT,
        streaming=True
    )

    print("\nDataset connected successfully!")

except Exception as e:
    print(f"\nConnection failed: {e}")
    raise

# -----------------------------------
# 3. Display Dataset Information
# -----------------------------------

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(f"Dataset Name : {DATASET_NAME}")
print(f"Dataset Split: {SPLIT}")
print(f"Streaming    : Enabled")

# -----------------------------------
# 4. Display Dataset Schema
# -----------------------------------

print("\n" + "=" * 60)
print("DATASET SCHEMA")
print("=" * 60)

print(dataset.features)

# -----------------------------------
# 5. Display Column Names
# -----------------------------------

print("\n" + "=" * 60)
print("DATASET COLUMNS")
print("=" * 60)

columns = list(dataset.features.keys())

for index, column in enumerate(columns, start=1):
    print(f"{index}. {column}")

print(f"\nTotal Columns: {len(columns)}")

# -----------------------------------
# 6. Inspect First 5 Records
# -----------------------------------

print("\n" + "=" * 60)
print("FIRST 5 RECORDS")
print("=" * 60)

for index, record in enumerate(dataset.take(5), start=1):

    print(f"\nRECORD {index}")
    print("-" * 40)

    for column, value in record.items():
        print(f"{column}: {value}")

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)
