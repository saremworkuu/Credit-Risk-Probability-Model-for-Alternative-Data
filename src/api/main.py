from fastapi import FastAPI, HTTPException
import mlflow.sklearn
import numpy as np
import pandas as pd
import os
from .pydantic_models import CustomerFeatureRow, PredictionResponse

app = FastAPI(title="Credit Risk Predictive API")

# Assuming the model was pushed as "CreditRisk_RandomForest" Version 1
# You can also load it locally via artifact path if MLflow server isn't running in Docker
MODEL_URI = os.getenv("MODEL_URI", "models:/CreditRisk_RandomForest/1")

model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model = mlflow.sklearn.load_model(MODEL_URI)
    except Exception as e:
        print(f"Failed to load model from MLflow: {e}")
        # Setup local fallback path here if necessary.

@app.post("/predict", response_model=PredictionResponse)
def predict_risk(data: CustomerFeatureRow):
    if model is None:
         raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    # Convert list back to 2D numpy array
    input_data = np.array(data.features).reshape(1, -1)
    
    try:
        probability = model.predict_proba(input_data)[0][1] # Probability of risk (class 1)
        prediction = bool(model.predict(input_data)[0])
        
        return PredictionResponse(
            risk_probability=float(probability),
            is_high_risk=prediction
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))