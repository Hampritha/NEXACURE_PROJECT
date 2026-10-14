from datasets import load_dataset
import pandas as pd


print("=" * 70)
print("NexaCure - Disease Dataset Inspection")
print("=" * 70)

print("\nLoading dataset...")
dataset = load_dataset(
    "kamruzzaman-asif/Diseases_Dataset",
    split="dhivyeshrk"
)

print("\nDataset loaded successfully!")

# Convert to pandas
df = dataset.to_pandas()

print("\n" + "=" * 70)
print("1. BASIC INFORMATION")
print("=" * 70)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn names:")
for column in df.columns:
    print("-", column)


print("\n" + "=" * 70)
print("2. FIRST 5 RECORDS")
print("=" * 70)

print(df.head().to_string())


print("\n" + "=" * 70)
print("3. DATA TYPES")
print("=" * 70)

print(df.dtypes)


print("\n" + "=" * 70)
print("4. MISSING VALUES")
print("=" * 70)

missing = df.isnull().sum()

print(missing)


print("\n" + "=" * 70)
print("5. DUPLICATE RECORDS")
print("=" * 70)

duplicates = df.duplicated().sum()

print("Duplicate rows:", duplicates)


print("\n" + "=" * 70)
print("6. UNIQUE VALUES PER COLUMN")
print("=" * 70)

for column in df.columns:
    print(f"\n{column}: {df[column].nunique()} unique values")


print("\n" + "=" * 70)
print("7. DISEASE DISTRIBUTION")
print("=" * 70)

# Find likely disease column automatically
disease_column = None

for column in df.columns:
    if column.lower() == "disease":
        disease_column = column
        break

if disease_column is None:
    print("Disease column was not found automatically.")
else:
    print("Disease column:", disease_column)

    disease_counts = df[disease_column].value_counts()

    print("\nNumber of diseases:", len(disease_counts))

    print("\nTop 20 diseases:")
    print(disease_counts.head(20).to_string())

    print("\nSmallest disease classes:")
    print(disease_counts.tail(20).to_string())


print("\n" + "=" * 70)
print("8. SYMPTOM DATA SAMPLE")
print("=" * 70)

for column in df.columns:
    if "symptom" in column.lower():
        print("\nSymptom column:", column)
        print(df[column].head(10).to_string(index=False))


print("\n" + "=" * 70)
print("9. ROW LENGTH INFORMATION")
print("=" * 70)

for column in df.columns:
    if df[column].dtype == "object":
        lengths = df[column].astype(str).str.len()

        print(f"\n{column}:")
        print("Minimum length:", lengths.min())
        print("Maximum length:", lengths.max())
        print("Average length:", round(lengths.mean(), 2))


print("\n" + "=" * 70)
print("10. COMPLETE DATASET SUMMARY")
print("=" * 70)

print(df.info())

print("\nInspection completed.")
print("=" * 70)