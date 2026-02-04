"""
FastAPI service.  Run:
    uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

Requires the trained model artifacts in model/ (run src.train first).
"""

from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import MODEL_ARTIFACT_PATH, FEATURE_COLS_PATH, BASE_DIR

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Mental Health Treatment Prediction API", version="1.0.0")

# ---------------------------------------------------------------------------
# Serve the frontend
# ---------------------------------------------------------------------------
_FRONTEND_DIR = BASE_DIR / "frontend"

# Mount static files at /static so CSS/JS/images can be fetched explicitly if
# needed later.  The actual page is served by the root route below.
app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Return index.html for every GET / request."""
    return (_FRONTEND_DIR / "index.html").read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# Load model once at startup
# ---------------------------------------------------------------------------
_pipeline = joblib.load(MODEL_ARTIFACT_PATH)
_feature_columns: list[str] = joblib.load(FEATURE_COLS_PATH)

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    """All fields are optional — the Pipeline imputes any that are missing."""

    age: Optional[int] = Field(default=None, ge=18, le=90)
    gender: Optional[str] = None
    self_employed: Optional[int] = None
    company_size: Optional[str] = None
    tech_company: Optional[int] = None
    mh_benefits: Optional[str] = None
    mh_options_known: Optional[str] = None
    mh_discussed: Optional[str] = None
    mh_resources: Optional[str] = None
    mh_anonymity: Optional[str] = None
    mh_medical_leave: Optional[str] = None
    mh_neg_consequences_employer: Optional[str] = None
    ph_neg_consequences_employer: Optional[str] = None
    mh_comfortable_coworkers: Optional[str] = None
    mh_comfortable_supervisor: Optional[str] = None
    mh_as_serious_as_ph: Optional[str] = None
    mh_observed_neg_consequences: Optional[str] = None
    previous_employers: Optional[int] = None
    ph_interview: Optional[str] = None
    mh_interview: Optional[str] = None
    mh_career_hurt: Optional[str] = None
    mh_viewed_negatively: Optional[str] = None
    mh_share_friends_family: Optional[str] = None
    mh_unsupportive_response: Optional[str] = None
    mh_less_likely_reveal: Optional[str] = None
    mh_family_history: Optional[str] = None
    mh_past: Optional[str] = None
    mh_current: Optional[str] = None
    mh_diagnosed: Optional[str] = None
    mh_interfere_treated: Optional[str] = None
    mh_interfere_not_treated: Optional[str] = None
    work_remote: Optional[str] = None
    work_country: Optional[str] = None
    resident_country: Optional[str] = None
    work_state: Optional[str] = None
    resident_state: Optional[str] = None
    work_position: Optional[str] = None


class PredictionResponse(BaseModel):
    treatment_needed: bool
    probability: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    # Convert to single-row DataFrame with the exact columns the Pipeline saw
    input_df = pd.DataFrame([request.model_dump()])
    input_df = input_df.reindex(columns=_feature_columns)

    proba = float(_pipeline.predict_proba(input_df)[0][1])
    return PredictionResponse(
        treatment_needed=proba >= 0.5,
        probability=round(proba, 4),
    )
