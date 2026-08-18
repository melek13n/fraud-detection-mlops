# Fraud Detection MLOps API

API de détection de fraude bancaire packagée avec un pipeline MLOps complet : service du modèle, conteneurisation, CI/CD, monitoring de dérive et métriques applicatives.

Ce projet réutilise le modèle LightGBM déjà entraîné dans [fraud-detection-serverless-aws](https://github.com/melek13nf/fraud-detection-serverless-aws) (dataset public [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)) — l'objectif ici n'est pas le modèle lui-même, mais son cycle de vie complet en production.

## Architecture

```mermaid
flowchart LR
    A[Client] -->|POST /predict| B[FastAPI]
    B --> C[Validation Pydantic]
    C --> D[Scaling Amount/Time]
    D --> E[Modèle LightGBM]
    E --> F[Réponse JSON]

    B -.->|/metrics| G[Prometheus]
    H[creditcard.csv] -->|référence| I[Evidently AI]
    H -->|+ bruit simulé| I
    I --> J[Rapport de drift HTML]

    K[GitHub Actions] --> L[Tests pytest]
    L --> M[Build Docker]
    M --> N[Déploiement local simulé]
```

## Stack

- **API** : FastAPI, Pydantic
- **Modèle** : LightGBM (via joblib), scikit-learn (scalers)
- **Conteneurisation** : Docker
- **CI/CD** : GitHub Actions (tests → build → déploiement simulé)
- **Monitoring de dérive** : Evidently AI
- **Métriques** : Prometheus (via `prometheus-fastapi-instrumentator`)
- **Tests** : pytest, httpx

## Structure du projet

```
fraud-detection-mlops-api/
├── app/
│   ├── main.py          # point d'entrée FastAPI
│   ├── schemas.py        # validation Pydantic
│   └── model.py          # chargement modèle + inférence
├── monitoring/
│   └── generate_drift_report.py
├── tests/
│   └── test_api.py
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── fraud_model.joblib, amount_scaler.joblib, time_scaler.joblib, model_metadata.joblib
```

## Installation locale

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt

uvicorn app.main:app --reload
```

L'API est alors disponible sur `http://127.0.0.1:8000/docs` (documentation Swagger interactive).

## Avec Docker

```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

## Endpoints

| Méthode | Route      | Description                          |
|---------|-----------|---------------------------------------|
| GET     | `/`       | Statut de l'API                       |
| GET     | `/health` | Health check                          |
| POST    | `/predict`| Prédiction de fraude sur une transaction |
| GET     | `/metrics`| Métriques Prometheus                  |

## Tests

```bash
pytest tests/ -v
```

## Monitoring de dérive (data drift)

```bash
python monitoring/generate_drift_report.py
```

Génère `monitoring/drift_report.html` : compare un échantillon de référence (training) à un échantillon "production" simulé (bruit gaussien injecté sur certaines features), via Evidently AI.

**Résultat obtenu** : drift détecté sur 4 des 5 colonnes volontairement bruitées (`Amount`, `V1`, `V14`, `V4`) — la 5ᵉ (`V3`) restant sous le seuil de détection statistique (Wasserstein distance), illustrant qu'un test de drift a ses limites de sensibilité selon la variance de chaque feature.

## CI/CD

Le pipeline GitHub Actions (`.github/workflows/ci.yml`) s'exécute à chaque push sur `main` :
1. **test** — exécution de la suite pytest
2. **build** — construction de l'image Docker
3. **deploy** — déploiement local simulé (pas de déploiement public pour ce projet)

## Lessons learned

- **Scaler manquant à l'export** : le script d'entraînement original scalait `Time` avec un `StandardScaler` créé à la volée, jamais sauvegardé — impossible de reproduire ce scaling en production à l'identique. Correction : le script a été modifié pour exporter aussi `time_scaler.joblib`, et le modèle a été réentraîné.
- **`libgomp.so.1` manquant dans le conteneur** : LightGBM dépend en interne d'OpenMP, absent de l'image `python:3.13-slim`. Résolu en ajoutant `apt-get install libgomp1` dans le `Dockerfile`.
- **Espace disque C: saturé bloquant WSL2/Docker Desktop** : la mise à jour WSL (nécessaire au bon fonctionnement de Docker) échouait faute d'espace disque, alors même que le projet était stocké sur D:. Rappel que Docker Desktop dépend de WSL2, installé par défaut sur C: quel que soit l'emplacement du projet.
- **Déplacement d'un projet avec venv actif** : déplacer un dossier contenant un environnement virtuel Python actif échoue silencieusement (fichiers "en cours d'utilisation"). Un venv déplacé doit de toute façon être recréé à son nouvel emplacement (chemins absolus internes cassés sinon).

## Limites

- Dataset et modèle repris tels quels du projet Cloud AWS (pas de réentraînement dans ce projet)
- Dashboard Grafana non mis en place (version allégée : exposition Prometheus seule via `/metrics`)
- Déploiement local uniquement, pas de déploiement public

## Projets liés

- [olist-etl-pipeline](https://github.com/melek13nf/olist-etl-pipeline) — Pipeline ETL (Mois 1)
- [fraud-detection-serverless-aws](https://github.com/melek13nf/fraud-detection-serverless-aws) — Projet Cloud AWS (Mois 2), source du modèle
- [local-rag-assistant](https://github.com/melek13nf/local-rag-assistant) — Assistant RAG local (Mois 3)