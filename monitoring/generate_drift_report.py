"""
Génère un rapport de data drift avec Evidently AI.
Compare un échantillon "référence" (training) à un échantillon
"production" simulé (avec bruit ajouté pour simuler une dérive).
"""
import pandas as pd
import numpy as np
from pathlib import Path
from evidently import Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "creditcard.csv"
OUTPUT_PATH = BASE_DIR / "monitoring" / "drift_report.html"

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]


def load_reference_and_production(n_samples: int = 5000, noise_level: float = 0.5):
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()

    reference = df[FEATURE_COLS].sample(n=n_samples, random_state=42).reset_index(drop=True)
    production = df[FEATURE_COLS].sample(n=n_samples, random_state=123).reset_index(drop=True)

    # Simulation de dérive : bruit gaussien ajouté sur quelques features clés
    drifted_cols = ["V1", "V3", "V4", "V14", "Amount"]
    for col in drifted_cols:
        std = production[col].std()
        production[col] = production[col] + np.random.normal(0, noise_level * std, size=len(production))

    return reference, production


def main():
    reference, production = load_reference_and_production()

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=production)
    result.save_html(str(OUTPUT_PATH))

    print(f"Rapport de drift généré : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()