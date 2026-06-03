from pydantic import BaseModel
from typing import List

class CustomerFeatureRow(BaseModel):
    # Depending on how many features your preprocessing pipeline output.
    # For a real system you'd map this, but we use a dynamic array to ingest processed inputs for simplicity:
    features: List[float]

class PredictionResponse(BaseModel):
    risk_probability: float
    is_high_risk: bool