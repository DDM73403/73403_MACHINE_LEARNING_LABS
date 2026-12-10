import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.model import load_model
from src.monitoring import log_request
from src.preprocess import InputError, to_tensor, validate_image

MODEL_PATH = "models/model.pt"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model(MODEL_PATH)      # loaded ONCE at startup
    yield
    state.clear()


app = FastAPI(title="Lab 10 Fashion-MNIST Inference Service", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: list[list[float]]          # 28x28 grayscale, values in [0, 1]


class PredictResponse(BaseModel):
    prediction: int
    probabilities: list[float]        # 10 class probabilities
    confidence: float
    latency_ms: float


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # FastAPI returns 422 by default; the lab asks for clear 400 errors
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid request body: expected {'image': 28x28 list of floats in [0, 1]}"},
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    try:
        arr = validate_image(req.image)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))

    with torch.no_grad():
        probs = torch.softmax(state["model"](to_tensor(arr)), dim=1)[0]

    pred = int(probs.argmax())
    conf = float(probs[pred])
    latency_ms = (time.perf_counter() - start) * 1000
    log_request(arr, pred, conf, latency_ms)

    return PredictResponse(
        prediction=pred,
        probabilities=probs.tolist(),
        confidence=conf,
        latency_ms=round(latency_ms, 3),
    )