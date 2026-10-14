from datasets import load_dataset
import pandas as pd


print("=" * 70)
print("NexaCure - Disease Class Analysis")
print("=" * 70)

# Load dataset
dataset = load_dataset(
    "kamruzzaman-asif/Diseases_Dataset",
    split="dhivyeshrk"
)

df = dataset.to_pandas()

# Keep required columns
df = df[["Disease", "Symptoms"]].copy()

# Clean text
df["Disease"] = df["Disease"].astype(str).str.strip().str.lower()
df["Symptoms"] = df["Symptoms"].astype(str).str.strip().str.lower()

# Remove empty rows
df = df[
    (df["Disease"] != "") &
    (df["Symptoms"] != "")
]

# Remove duplicate disease + symptom combinations
df = df.drop_duplicates(
    subset=["Disease", "Symptoms"]
)

# Disease counts
counts = df["Disease"].value_counts()

print("\nTotal usable rows:", len(df))
print("Total diseases:", len(counts))

print("\n" + "=" * 70)
print("DISEASE SAMPLE COUNTS")
print("=" * 70)

thresholds = [2, 5, 10, 20, 30, 50, 100, 200, 500, 1000]

for threshold in thresholds:

    selected = counts[counts >= threshold]

    print(
        f"At least {threshold:4} samples:"
        f" {len(selected):4} diseases"
        f" | {selected.sum():7} rows"
    )


print("\n" + "=" * 70)
print("SAMPLE COUNT STATISTICS")
print("=" * 70)

print(counts.describe())


print("\n" + "=" * 70)
print("10 MOST COMMON DISEASES")
print("=" * 70)

print(counts.head(10).to_string())


print("\n" + "=" * 70)
print("10 LEAST COMMON DISEASES")
print("=" * 70)

print(counts.tail(10).to_string())


print("\n" + "=" * 70)
print("DISEASE CLASS ANALYSIS COMPLETE")
print("=" * 70)