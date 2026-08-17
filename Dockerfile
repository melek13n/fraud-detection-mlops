FROM python:3.13-slim

WORKDIR /app

# Dépendance système requise par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY fraud_model.joblib .
COPY amount_scaler.joblib .
COPY time_scaler.joblib .
COPY model_metadata.joblib .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]