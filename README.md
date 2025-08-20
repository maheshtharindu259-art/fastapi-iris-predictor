
# ML Model Inference with FastAPI — Iris Classification

FastAPI app serving a scikit-learn model for Iris species prediction. Includes health check, single and batch prediction, and model info.

## Problem
- **Task**: Predict iris species (`setosa`, `versicolor`, `virginica`) from 4 numeric features.
- **Dataset**: scikit-learn's built-in Iris dataset.

## Model
- Pipeline: `StandardScaler` → `LogisticRegression` (max_iter=1000)
- Test accuracy: 0.9333

## API Endpoints
- `GET /` — Health check
- `POST /predict` — Single prediction
- `POST /predict-batch` — Batch predictions (list of items)
- `GET /model-info` — Model metadata

### Request/Response Examples

**POST /predict**

Request JSON
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Response JSON
```json
{
  "prediction": "setosa",
  "confidence": 0.99
}
```

**POST /predict-batch**

Request JSON
```json
{
  "items": [
    {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    },
    {
      "sepal_length": 6.2,
      "sepal_width": 2.9,
      "petal_length": 4.3,
      "petal_width": 1.3
    }
  ]
}
```

## How to Run

```bash
# 1) Create & activate a virtualenv (optional)
python -m venv .venv
# Windows PowerShell
. .venv\Scripts\Activate.ps1
# Linux/Mac
# source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Start the API
uvicorn main:app --reload

# 4) Open docs
# http://localhost:8000/docs
```

## Files
- `main.py` — FastAPI app
- `model.pkl` — Trained and serialized model
- `requirements.txt` — Dependencies
- `README.md` — This file

## Notes
- Input validation via Pydantic models
- Error handling and simple logging included
- Confidence scores via `predict_proba`

