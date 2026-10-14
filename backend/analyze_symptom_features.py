import pandas as pd

print("=" * 70)
print("NexaCure - Symptom Feature Analysis")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load prepared dataset
# ---------------------------------------------------------

df = pd.read_csv("disease_prediction_dataset.csv")

print("\nRows:", len(df))
print("Diseases:", df["Disease"].nunique())

# ---------------------------------------------------------
# 2. Extract individual symptoms
# ---------------------------------------------------------

symptom_sets = []

all_symptoms = set()

for symptom_text in df["Symptoms"]:

    symptoms = {
        symptom.strip()
        for symptom in str(symptom_text).split(",")
        if symptom.strip()
    }

    symptom_sets.append(symptoms)
    all_symptoms.update(symptoms)

# ---------------------------------------------------------
# 3. Basic statistics
# ---------------------------------------------------------

symptoms_per_record = [
    len(symptoms)
    for symptoms in symptom_sets
]

print("\n" + "=" * 70)
print("SYMPTOM STATISTICS")
print("=" * 70)

print("Unique symptoms:", len(all_symptoms))

print(
    "Average symptoms per record:",
    round(sum(symptoms_per_record) / len(symptoms_per_record), 2)
)

print(
    "Minimum symptoms in a record:",
    min(symptoms_per_record)
)

print(
    "Maximum symptoms in a record:",
    max(symptoms_per_record)
)

# ---------------------------------------------------------
# 4. Symptom frequency
# ---------------------------------------------------------

symptom_counts = {}

for symptoms in symptom_sets:

    for symptom in symptoms:

        symptom_counts[symptom] = (
            symptom_counts.get(symptom, 0) + 1
        )

symptom_frequency = (
    pd.Series(symptom_counts)
    .sort_values(ascending=False)
)

print("\n" + "=" * 70)
print("TOP 30 SYMPTOMS")
print("=" * 70)

print(
    symptom_frequency.head(30).to_string()
)

# ---------------------------------------------------------
# 5. Rare symptoms
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("RAREST SYMPTOMS")
print("=" * 70)

print(
    symptom_frequency
    .sort_values()
    .head(30)
    .to_string()
)

# ---------------------------------------------------------
# 6. Symptoms occurring only once
# ---------------------------------------------------------

single_occurrence = (
    symptom_frequency[
        symptom_frequency == 1
    ]
)

print("\n" + "=" * 70)
print("RARE SYMPTOM SUMMARY")
print("=" * 70)

print(
    "Symptoms occurring only once:",
    len(single_occurrence)
)

print(
    "Symptoms occurring <= 5 times:",
    len(
        symptom_frequency[
            symptom_frequency <= 5
        ]
    )
)

print(
    "Symptoms occurring <= 10 times:",
    len(
        symptom_frequency[
            symptom_frequency <= 10
        ]
    )
)

# ---------------------------------------------------------
# 7. Check suspicious symptom formatting
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("POTENTIAL FORMATTING CHECK")
print("=" * 70)

patterns = [
    "  ",
    "or ",
    " or",
    "and ",
    " and",
]

for pattern in patterns:

    matches = [
        symptom
        for symptom in all_symptoms
        if pattern in symptom
    ]

    print(
        f"Pattern '{pattern}': {len(matches)} symptoms"
    )

# ---------------------------------------------------------
# 8. Save symptom vocabulary
# ---------------------------------------------------------

symptom_vocabulary = sorted(all_symptoms)

pd.DataFrame(
    {"symptom": symptom_vocabulary}
).to_csv(
    "symptom_vocabulary.csv",
    index=False
)

print("\nSaved:")
print("symptom_vocabulary.csv")

print("\n" + "=" * 70)
print("SYMPTOM FEATURE ANALYSIS COMPLETE")
print("=" * 70)