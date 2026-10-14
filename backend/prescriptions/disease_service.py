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
# DISEASE PREDICTION
# ============================================================

def predict_disease(symptoms):
    """
    Predict disease from user-provided symptoms.
    """

    if not symptoms or not symptoms.strip():
        raise ValueError("Symptoms are required.")

    symptoms = symptoms.strip()

    # Main prediction
    prediction = model.predict([symptoms])[0]

    # Decision scores for ranking
    decision_scores = model.decision_function([symptoms])[0]

    classes = model.classes_

    # Get top 5 predictions
    top_indices = decision_scores.argsort()[-5:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append(
            {
                "disease": classes[index],
                "score": round(
                    float(decision_scores[index]),
                    4
                )
            }
        )

    return {
        "disease": prediction,
        "top_predictions": top_predictions,
        "model_accuracy": 82.95
    }