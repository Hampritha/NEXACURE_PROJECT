from datasets import load_dataset
import pandas as pd

print("=" * 70)
print("NexaCure - Preparing Disease Prediction Dataset")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------

print("\nLoading dataset...")

dataset = load_dataset(
    "kamruzzaman-asif/Diseases_Dataset",
    split="dhivyeshrk"
)

df = dataset.to_pandas()

print("Original rows:", len(df))

# ---------------------------------------------------------
# 2. Keep only required columns
# ---------------------------------------------------------

df = df[["Disease", "Symptoms"]].copy()

# ---------------------------------------------------------
# 3. Clean text
# ---------------------------------------------------------

df["Disease"] = (
    df["Disease"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["Symptoms"] = (
    df["Symptoms"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# ---------------------------------------------------------
# 4. Remove empty rows
# ---------------------------------------------------------

df = df[
    (df["Disease"] != "") &
    (df["Symptoms"] != "")
].copy()

print("After removing empty rows:", len(df))

# ---------------------------------------------------------
# 5. Remove duplicate disease + symptom combinations
# ---------------------------------------------------------

df = df.drop_duplicates(
    subset=["Disease", "Symptoms"]
).copy()

print("After removing duplicates:", len(df))

# ---------------------------------------------------------
# 6. Count samples per disease
# ---------------------------------------------------------

disease_counts = df["Disease"].value_counts()

# ---------------------------------------------------------
# 7. Keep diseases with at least 30 samples
# ---------------------------------------------------------

MIN_SAMPLES = 30

selected_diseases = disease_counts[
    disease_counts >= MIN_SAMPLES
].index

df = df[
    df["Disease"].isin(selected_diseases)
].copy()

# ---------------------------------------------------------
# 8. Reset index
# ---------------------------------------------------------

df = df.reset_index(drop=True)

# ---------------------------------------------------------
# 9. Display statistics
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FILTERED DATASET")
print("=" * 70)

print("Minimum samples per disease:", MIN_SAMPLES)
print("Number of diseases:", df["Disease"].nunique())
print("Number of rows:", len(df))
print("Number of unique symptom strings:", df["Symptoms"].nunique())

# ---------------------------------------------------------
# 10. Extract individual symptoms
# ---------------------------------------------------------

all_symptoms = set()

for symptom_text in df["Symptoms"]:

    symptoms = symptom_text.split(",")

    for symptom in symptoms:

        symptom = symptom.strip()

        if symptom:
            all_symptoms.add(symptom)

print("Number of individual symptoms:", len(all_symptoms))

# ---------------------------------------------------------
# 11. Disease distribution
# ---------------------------------------------------------

counts = df["Disease"].value_counts()

print("\nDisease sample statistics:")
print(counts.describe())

print("\nSmallest disease classes:")
print(counts.sort_values().head(10).to_string())

print("\nLargest disease classes:")
print(counts.head(10).to_string())

# ---------------------------------------------------------
# 12. Save prepared dataset
# ---------------------------------------------------------

output_file = "disease_prediction_dataset.csv"

df.to_csv(
    output_file,
    index=False
)

print("\nSaved dataset:")
print(output_file)

# ---------------------------------------------------------
# 13. Final summary
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("DATASET PREPARATION COMPLETE")
print("=" * 70)

print(f"""
Diseases: {df["Disease"].nunique()}
Rows: {len(df)}
Individual symptoms: {len(all_symptoms)}
Minimum samples per disease: {MIN_SAMPLES}

Dataset saved as:
{output_file}
""")