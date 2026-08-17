"""
Chargement du modèle et logique de prédiction.
"""
import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "fraud_model.joblib"
AMOUNT_SCALER_PATH = BASE_DIR / "amount_scaler.joblib"
TIME_SCALER_PATH = BASE_DIR / "time_scaler.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.joblib"

# Chargement unique au démarrage de l'app (pas à chaque requête)
model = joblib.load(MODEL_PATH)
amount_scaler = joblib.load(AMOUNT_SCALER_PATH)
time_scaler = joblib.load(TIME_SCALER_PATH)
metadata = joblib.load(METADATA_PATH)

FEATURE_COLS = metadata["feature_cols"]
THRESHOLD = metadata["threshold"]


def predict_fraud(features: dict) -> dict:
    """
    features : dict avec les clés V1..V28, Amount, Time
    """
    amount_scaled = amount_scaler.transform([[features["Amount"]]])[0][0]
    time_scaled = time_scaler.transform([[features["Time"]]])[0][0]

    row = {k: features[k] for k in FEATURE_COLS if k.startswith("V")}
    row["Amount_scaled"] = amount_scaled
    row["Time_scaled"] = time_scaled

    X = np.array([[row[col] for col in FEATURE_COLS]])
    proba = model.predict_proba(X)[:, 1][0]
    is_fraud = bool(proba >= THRESHOLD)

    return {
        "fraud_probability": float(proba),
        "is_fraud": is_fraud,
        "threshold_used": float(THRESHOLD),
    }
    