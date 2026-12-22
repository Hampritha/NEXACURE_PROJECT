
import os
import joblib

from django.conf import settings


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "ml_models",
    "disease_prediction_model.pkl"
)

model = joblib.load(MODEL_PATH)


# ============================================================
# FIND THE MODEL'S VECTORIZER
# ============================================================

vectorizer = None

if hasattr(model, "named_steps"):
    for step in model.named_steps.values():
        if hasattr(step, "vocabulary_"):
            vectorizer = step
            break


# ============================================================
# DISEASE PREDICTION
# ============================================================

def predict_disease(symptoms):
    """
    Predict possible diseases from user-provided symptoms.
    """

    if not symptoms or not isinstance(symptoms, str):
        raise ValueError("Symptoms are required.")

    # Clean and normalize input
    symptoms = " ".join(symptoms.strip().split())

    if not symptoms:
        raise ValueError("Symptoms are required.")

    # Check whether the model recognizes any input terms
    if vectorizer is not None:
        transformed_symptoms = vectorizer.transform([symptoms])

        if transformed_symptoms.nnz == 0:
            return {
                "disease": "Insufficient symptom information",
                "top_predictions": [],
                "model_accuracy": 82.95
            }

    # Main prediction
    prediction = model.predict([symptoms])[0]

    # Get decision scores
    decision_scores = model.decision_function([symptoms])

    # Handle prediction scores
    if len(decision_scores.shape) == 2:
        decision_scores = decision_scores[0]

    classes = model.classes_

    # Get top 5 possible predictions
    top_indices = decision_scores.argsort()[-5:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "disease": str(classes[index]),
            "score": round(float(decision_scores[index]), 4)
        })

    return {
        "disease": str(prediction),
        "top_predictions": top_predictions,
        "model_accuracy": 82.95
    }
