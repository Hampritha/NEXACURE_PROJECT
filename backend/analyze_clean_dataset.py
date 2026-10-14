from datasets import load_dataset
import pandas as pd


print("=" * 70)
print("NexaCure - Clean Dataset Analysis")
print("=" * 70)

print("\nLoading dataset...")

dataset = load_dataset(
    "kamruzzaman-asif/Diseases_Dataset",
    split="dhivyeshrk"
)

df = dataset.to_pandas()

print("Original rows:", len(df))


# ============================================================
# 1. KEEP ONLY REQUIRED COLUMNS
# ============================================================

df = df[["Disease", "Symptoms"]].copy()

print("\nColumns kept:")
print(df.columns.tolist())


# ============================================================
# 2. REMOVE EMPTY VALUES
# ============================================================

df["Disease"] = df["Disease"].astype(str).str.strip()
df["Symptoms"] = df["Symptoms"].astype(str).str.strip()

df = df[
    (df["Disease"] != "") &
    (df["Symptoms"] != "")
].copy()

print("\nRows after removing empty values:", len(df))


# ============================================================
# 3. REMOVE EXACT DUPLICATES
# ============================================================

before_duplicates = len(df)

df = df.drop_duplicates()

after_duplicates = len(df)

print("\nDuplicate rows removed:", before_duplicates - after_duplicates)
print("Rows after duplicate removal:", after_duplicates)


# ============================================================
# 4. DISEASE DISTRIBUTION
# ============================================================

disease_counts = df["Disease"].value_counts()

print("\n" + "=" * 70)
print("DISEASE DISTRIBUTION")
print("=" * 70)

print("Total unique diseases:", len(disease_counts))

print("\nDistribution statistics:")
print(disease_counts.describe())


# ============================================================
# 5. TEST DIFFERENT MINIMUM SAMPLE THRESHOLDS
# ============================================================

print("\n" + "=" * 70)
print("MINIMUM SAMPLES PER DISEASE ANALYSIS")
print("=" * 70)

thresholds = [1, 2, 5, 10, 20, 30, 50, 100]

for threshold in thresholds:

    valid_diseases = disease_counts[
        disease_counts >= threshold
    ]

    valid_rows = disease_counts[
        disease_counts >= threshold
    ].sum()

    print(
        f"\nMinimum {threshold:>3} samples:"
        f" {len(valid_diseases):>4} diseases"
        f" | {valid_rows:>6} rows"
    )


# ============================================================
# 6. SHOW VERY SMALL CLASSES
# ============================================================

print("\n" + "=" * 70)
print("DISEASES WITH FEWER THAN 20 RECORDS")
print("=" * 70)

small_classes = disease_counts[disease_counts < 20]

print("Number of such diseases:", len(small_classes))

print("\nSmall classes:")
print(small_classes.to_string())


# ============================================================
# 7. SYMPTOM STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("SYMPTOM INFORMATION")
print("=" * 70)

df["Symptom_Count"] = df["Symptoms"].apply(
    lambda x: len([s.strip() for s in x.split(",") if s.strip()])
)

print("\nSymptom count statistics:")
print(df["Symptom_Count"].describe())


# ============================================================
# 8. CHECK UNIQUE DISEASE-SYMPTOM COMBINATIONS
# ============================================================

unique_combinations = df[
    ["Disease", "Symptoms"]
].drop_duplicates()

print("\n" + "=" * 70)
print("UNIQUE DISEASE-SYMPTOM COMBINATIONS")
print("=" * 70)

print(
    "Unique Disease + Symptoms combinations:",
    len(unique_combinations)
)

print(
    "Removed duplicate combinations:",
    len(df) - len(unique_combinations)
)


# ============================================================
# 9. MOST COMMON SYMPTOMS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON SYMPTOMS")
print("=" * 70)

from collections import Counter

symptom_counter = Counter()

for symptoms in df["Symptoms"]:

    symptom_list = [
        s.strip().lower()
        for s in symptoms.split(",")
        if s.strip()
    ]

    symptom_counter.update(symptom_list)


print("\nTop 30 symptoms:")

for symptom, count in symptom_counter.most_common(30):

    print(f"{count:>7}  {symptom}")


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL ANALYSIS")
print("=" * 70)

print("Original rows:", len(dataset))
print("After cleaning:", len(df))
print("Unique diseases:", df["Disease"].nunique())
print("Unique symptoms:", len(symptom_counter))
print(
    "Unique disease-symptom combinations:",
    len(unique_combinations)
)

print("\nAnalysis completed.")
print("=" * 70)