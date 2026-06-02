from fastapi import FastAPI
from .pydantic_models import PredictRequest, PredictResponse

app = FastAPI(title="Credit Risk Model API")


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    # Placeholder: echo a dummy prediction
    return PredictResponse(prediction=0)
