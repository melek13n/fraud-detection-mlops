"""
API FastAPI - Fraud Detection
"""
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from app.schemas import TransactionInput, PredictionOutput
from app.model import predict_fraud

app = FastAPI(
    title="Fraud Detection API",
    description="API de détection de fraude par carte bancaire (LightGBM)",
    version="1.0.0",
)

# Instrumentation Prometheus (expose /metrics automatiquement)
Instrumentator().instrument(app).expose(app)


@app.get("/")
def root():
    return {"status": "ok", "message": "Fraud Detection API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionOutput)
def predict(transaction: TransactionInput):
    try:
        features = transaction.model_dump()
        result = predict_fraud(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))