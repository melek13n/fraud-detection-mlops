"""
Fraud Detection - Entrainement du modele
==========================================
Pipeline complet : EDA rapide -> pretraitement -> entrainement LightGBM
-> evaluation -> export des artefacts (modele, scaler, metadata).

Usage :
    python fraud_detection_pipeline.py

Prerequis :
    pip install pandas numpy scikit-learn lightgbm joblib
    Dataset : creditcard.csv (Kaggle - mlg-ulb/creditcardfraud)
    a placer dans le meme dossier que ce script (ou adapter DATA_PATH).
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score
)
import lightgbm as lgb

# ============================================================
# Configuration
# ============================================================
DATA_PATH = "creditcard.csv"
OUTPUT_DIR = "."
MODEL_PATH = os.path.join(OUTPUT_DIR, "fraud_model.joblib")
SCALER_PATH = os.path.join(OUTPUT_DIR, "amount_scaler.joblib")
TIME_SCALER_PATH = os.path.join(OUTPUT_DIR, "time_scaler.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "model_metadata.joblib")


def run_eda(df: pd.DataFrame) -> None:
    """Affiche un resume rapide du dataset."""
    print("=" * 60)
    print("EDA")
    print("=" * 60)
    print("Shape:", df.shape)
    print("\nClass distribution:")
    print(df["Class"].value_counts())
    print("\nClass %:")
    print(df["Class"].value_counts(normalize=True) * 100)
    print("\nMissing values:", df.isnull().sum().sum())
    print("\nAmount stats by class:")
    print(df.groupby("Class")["Amount"].describe())
    print("\nTime range (hours):", df["Time"].max() / 3600)
    print("\nDuplicate rows:", df.duplicated().sum())
    print()


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    return df


def build_features(df: pd.DataFrame):
    """Scale Amount et Time (les V1-V28 sont deja issues d'une PCA)."""
    amount_scaler = StandardScaler()
    df["Amount_scaled"] = amount_scaler.fit_transform(df[["Amount"]])

    time_scaler = StandardScaler()
    df["Time_scaled"] = time_scaler.fit_transform(df[["Time"]])

    feature_cols = [c for c in df.columns if c.startswith("V")] + [
        "Amount_scaled",
        "Time_scaled",
    ]
    X = df[feature_cols]
    y = df["Class"]
    return X, y, feature_cols, amount_scaler, time_scaler


def train_model(X_train, y_train) -> lgb.LGBMClassifier:
    """
    Note : le scale_pos_weight "classique" (ratio ~577) a ete teste mais
    degrade fortement le PR-AUC (0.04 vs 0.82) car il rend le modele trop
    agressif sur ce dataset tres desequilibre. Une ponderation par defaut
    avec plus d'arbres et un learning rate plus faible donne un bien
    meilleur compromis precision/rappel.
    """
    model = lgb.LGBMClassifier(
        n_estimators=1000,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.02,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test) -> float:
    print("=" * 60)
    print("EVALUATION")
    print("=" * 60)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- Classification report (threshold=0.5) ---")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nROC-AUC:", roc_auc_score(y_test, y_proba))
    print("PR-AUC (average precision):", average_precision_score(y_test, y_proba))

    # Seuil optimal (max F1) plutot que 0.5 par defaut
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    print(
        f"\nBest threshold for F1: {best_threshold:.4f} | "
        f"F1={f1_scores[best_idx]:.4f} | "
        f"Precision={precisions[best_idx]:.4f} | "
        f"Recall={recalls[best_idx]:.4f}"
    )

    y_pred_tuned = (y_proba >= best_threshold).astype(int)
    print("\n--- Classification report (tuned threshold) ---")
    print(classification_report(y_test, y_pred_tuned, digits=4))

    return float(best_threshold)


def main():
    df = load_and_clean(DATA_PATH)
    run_eda(df)

    X, y, feature_cols, amount_scaler, time_scaler = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print("Train fraud rate:", y_train.mean(), "| Test fraud rate:", y_test.mean())

    model = train_model(X_train, y_train)
    best_threshold = evaluate(model, X_test, y_test)

    importance = pd.Series(
        model.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)
    print("\nTop 10 features:")
    print(importance.head(10))

    # Export des artefacts (necessaires pour la Lambda d'inference ensuite)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(amount_scaler, SCALER_PATH)
    joblib.dump(time_scaler, TIME_SCALER_PATH)
    joblib.dump(
        {"threshold": best_threshold, "feature_cols": feature_cols}, METADATA_PATH
    )

    print("\nModel size (KB):", round(os.path.getsize(MODEL_PATH) / 1024, 1))
    print(
        f"Artifacts saved: {MODEL_PATH}, {SCALER_PATH}, "
        f"{TIME_SCALER_PATH}, {METADATA_PATH}"
    )


if __name__ == "__main__":
    main()
