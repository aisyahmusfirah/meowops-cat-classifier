import os
import json
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from api.schemas import CatMeowFeatures, PredictionResponse, HealthResponse

app = FastAPI(title="MeowOps Cat Classifier API", version="1.0.0")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "cat_meow_classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
LOG_PATH = "reports/predictions.jsonl"

CLASS_LABELS = {
    0: "Brushing",
    1: "Waiting for Food",
    2: "Isolation",
}

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

model = None
active_version = "not_loaded"


def load_champion_model():
    global model, active_version
    try:
        model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        model = mlflow.pyfunc.load_model(model_uri)
        version_info = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        active_version = str(version_info.version)
    except Exception as e:
        print(f"[WARNING] Model belum dapat dimuat dari MLflow Registry: {e}")
        model = None
        active_version = "not_loaded"


@app.on_event("startup")
def startup_event():
    os.makedirs("reports", exist_ok=True)
    load_champion_model()


@app.get("/health", response_model=HealthResponse)
def health_check():
    if model is None:
        load_champion_model()
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_name=MODEL_NAME,
        model_alias=MODEL_ALIAS,
        model_version=active_version,
    )


@app.post("/reload", response_model=HealthResponse)
def reload_model():
    load_champion_model()
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_name=MODEL_NAME,
        model_alias=MODEL_ALIAS,
        model_version=active_version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CatMeowFeatures):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model @champion belum tersedia di MLflow Model Registry.",
        )

    try:
        input_dict = features.model_dump()
        df = pd.DataFrame([input_dict])
        raw_pred = model.predict(df)

        if isinstance(raw_pred, np.ndarray) and raw_pred.ndim == 2 and raw_pred.shape[1] == 3:
            probs = raw_pred[0].tolist()
            pred_class = int(np.argmax(probs))
        else:
            pred_class = int(raw_pred[0])
            probs = [1.0 if i == pred_class else 0.0 for i in range(3)]

        prob_dict = {
            "Brushing": round(float(probs[0]), 4),
            "Waiting for Food": round(float(probs[1]), 4),
            "Isolation": round(float(probs[2]), 4),
        }

        timestamp = datetime.now(timezone.utc).isoformat()
        response_data = {
            "predicted_class": pred_class,
            "predicted_label": CLASS_LABELS.get(pred_class, "Unknown"),
            "probabilities": prob_dict,
            "model_version": active_version,
            "timestamp": timestamp,
        }

        os.makedirs("reports", exist_ok=True)
        log_record = {
            "timestamp": timestamp,
            "model_version": active_version,
            "input": input_dict,
            "output": response_data,
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_record) + "\n")

        return PredictionResponse(**response_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kesalahan saat inferensi: {str(e)}")
