import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

df = pd.read_csv("disease_prediction_dataset.csv")

df = df.dropna(subset=["Disease", "Symptoms"])

df["Disease"] = df["Disease"].astype(str).str.strip()
df["Symptoms"] = df["Symptoms"].astype(str).str.strip()

print("Rows:", len(df))
print("Diseases:", df["Disease"].nunique())


# ============================================================
# 2. FEATURES AND TARGET
# ============================================================

X = df["Symptoms"]
y = df["Disease"]


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("SPLITTING DATA")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 4. TF-IDF + LINEAR SVM
# ============================================================

print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(
            C=1.0,
            max_iter=2000
        )
    )
])

model.fit(X_train, y_train)

print("Training completed successfully.")


# ============================================================
# 5. EVALUATE
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING MODEL")
print("=" * 70)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


# ============================================================
# 6. SAVE MODEL
# ============================================================

MODEL_DIR = "ml_models"

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "disease_prediction_model.pkl"
)

joblib.dump(model, MODEL_PATH)

print("\n" + "=" * 70)
print("MODEL SAVED")
print("=" * 70)

print("Location:", MODEL_PATH)


# ============================================================
# 7. TEST SAMPLE
# ============================================================

print("\n" + "=" * 70)
print("TEST PREDICTION")
print("=" * 70)

sample_symptoms = (
    "anxiety and nervousness, shortness of breath, "
    "chest tightness, palpitations, dizziness"
)

prediction = model.predict([sample_symptoms])[0]

print("\nInput symptoms:")
print(sample_symptoms)

print("\nPredicted disease:")
print(prediction)


# ============================================================
# 8. DECISION SCORES
# ============================================================

decision_scores = model.decision_function([sample_symptoms])[0]

classes = model.classes_

top_indices = decision_scores.argsort()[-5:][::-1]

print("\nTop 5 predictions:")

for rank, index in enumerate(top_indices, start=1):
    print(
        f"{rank}. {classes[index]} "
        f"(score: {decision_scores[index]:.4f})"
    )


print("\n" + "=" * 70)
print("TRAINING FINISHED")
print("=" * 70)