from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import joblib
import logging

# --- Logging setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ml_api")

app = FastAPI(
    title="ML Model API - Iris Classifier",
    description="FastAPI service for Iris species prediction (setosa/versicolor/virginica).",
    version="1.0.0"
)

# Load model on startup
MODEL = None
METADATA = None

@app.on_event("startup")
def load_model():
    global MODEL, METADATA
    try:
        bundle = joblib.load("model.pkl")
        MODEL = bundle["model"]
        METADATA = bundle["metadata"]
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.exception("Failed to load model: %s", e)
        raise

# --- Schemas ---
class PredictionInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm")
    sepal_width: float = Field(..., description="Sepal width in cm")
    petal_length: float = Field(..., description="Petal length in cm")
    petal_width: float = Field(..., description="Petal width in cm")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None

class BatchPredictionInput(BaseModel):
    items: List[PredictionInput]

class BatchPredictionOutput(BaseModel):
    predictions: List[PredictionOutput]

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        if MODEL is None:
            raise RuntimeError("Model not loaded")
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]], dtype=float)

        pred_idx = int(MODEL.predict(features)[0])
        # Confidence via predict_proba if available
        confidence = None
        if hasattr(MODEL, "predict_proba"):
            proba = MODEL.predict_proba(features)[0]
            confidence = float(np.max(proba))
        prediction = METADATA["classes"][pred_idx]
        logger.info("Prediction: %s (confidence=%s)", prediction, confidence)
        return PredictionOutput(prediction=prediction, confidence=confidence)
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-batch", response_model=BatchPredictionOutput)
def predict_batch(batch: BatchPredictionInput):
    try:
        if MODEL is None:
            raise RuntimeError("Model not loaded")
        arr = np.array([[
            item.sepal_length,
            item.sepal_width,
            item.petal_length,
            item.petal_width
        ] for item in batch.items], dtype=float)

        pred_idxs = MODEL.predict(arr).astype(int).tolist()
        confidences = None
        if hasattr(MODEL, "predict_proba"):
            probs = MODEL.predict_proba(arr)
            confidences = [float(np.max(p)) for p in probs]
        outputs = []
        for i, idx in enumerate(pred_idxs):
            outputs.append(PredictionOutput(
                prediction=METADATA["classes"][idx],
                confidence=(confidences[i] if confidences is not None else None)
            ))
        logger.info("Batch predicted %d items", len(outputs))
        return BatchPredictionOutput(predictions=outputs)
    except Exception as e:
        logger.exception("Batch prediction failed: %s", e)
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    if METADATA is None:
        raise HTTPException(status_code=500, detail="Metadata unavailable")
    return {
        "model_type": METADATA.get("model_type"),
        "problem_type": "classification",
        "features": METADATA.get("features"),
        "classes": METADATA.get("classes"),
        "test_accuracy": METADATA.get("test_accuracy"),
        "notes": METADATA.get("notes"),
    }