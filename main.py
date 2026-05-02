import joblib
import logging
import uuid
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, validator
from typing import Optional, Dict

# ---------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("spam-api")

# Load the saved model.
model = joblib.load("model.joblib")
DEFAULT_THRESHOLD = 0.8
MODEL_VERSION = "spam-bert-1.2.0"


# ---------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------


class PredictOptions(BaseModel):
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Optional override for spam decision threshold")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Message body to classify")
    metadata: Optional[Dict[str, str]] = Field(None, description="Optional metadata such as subject or sender domain")
    options: Optional[PredictOptions] = None

    @validator("text")
    def validate_text(cls, v):
        if len(v.strip()) == 0:
            raise ValueError("Text cannot be empty or whitespace")
        return v


class PredictResponse(BaseModel):
    label: str
    score: float
    threshold_used: float
    model_version: str
    request_id: str


# ---------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------

app = FastAPI(title="Spam Detection API", version="1.0.0", description="Minimal spam detection inference service")


# ---------------------------------------------------------
# /v1/predict endpoint
# ---------------------------------------------------------


@app.post("/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    request_id = str(uuid.uuid4())

    # Log request received
    logger.info(f"request_id={request_id} | event=request_received | text_length={len(req.text)}")

    # Inference
    try:
        score = model.predict_proba(req.text)
    except Exception as e:
        logger.error(f"request_id={request_id} | event=inference_error | error={str(e)}")
        raise HTTPException(status_code=500, detail="Model inference failed")

    # Threshold selection
    threshold = req.options.threshold if req.options and req.options.threshold is not None else DEFAULT_THRESHOLD

    label = "spam" if score >= threshold else "ham"

    # Log prediction output
    logger.info(f"request_id={request_id} | event=prediction | label={label} | " f"score={score:.4f} | threshold={threshold}")

    return PredictResponse(label=label, score=score, threshold_used=threshold, model_version=MODEL_VERSION, request_id=request_id)
