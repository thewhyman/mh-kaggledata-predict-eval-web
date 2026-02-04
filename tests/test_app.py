"""
Integration tests for the FastAPI prediction service.

Requires trained model artifacts in model/ (run `python -m src.train` first).
"""

import pytest
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------
def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Predict — valid payloads
# ---------------------------------------------------------------------------
_FULL_PAYLOAD = {
    "age": 32,
    "gender": "Female",
    "self_employed": 0,
    "company_size": "26-100",
    "tech_company": 1,
    "mh_benefits": "Yes",
    "mh_options_known": "Yes",
    "mh_discussed": "No",
    "mh_resources": "Yes",
    "mh_anonymity": "Yes",
    "mh_medical_leave": "Very easy",
    "mh_neg_consequences_employer": "No",
    "ph_neg_consequences_employer": "No",
    "mh_comfortable_coworkers": "Yes",
    "mh_comfortable_supervisor": "Yes",
    "mh_as_serious_as_ph": "Yes",
    "mh_observed_neg_consequences": "No",
    "mh_coverage": "Yes",
    "mh_local_resources": "Yes",
    "mh_reveal_clients": "No",
    "mh_reveal_clients_impact": "No",
    "mh_reveal_coworkers": "No",
    "mh_reveal_coworkers_impact": "No",
    "mh_productivity": "Yes",
    "previous_employers": 1,
    "ph_interview": "Yes",
    "mh_interview": "No",
    "mh_career_hurt": "Yes",
    "mh_viewed_negatively": "Yes",
    "mh_share_friends_family": "Yes",
    "mh_unsupportive_response": "No",
    "mh_less_likely_reveal": "No",
    "mh_family_history": "Yes",
    "mh_past": "Yes",
    "mh_current": "Yes",
    "mh_diagnosed": "Yes",
    "mh_interfere_treated": "Sometimes",
    "mh_interfere_not_treated": "Often",
    "work_remote": "Sometimes",
    "work_country": "US",
    "resident_country": "US",
    "work_state": "CA",
    "resident_state": "CA",
    "work_position": "Back-End Developer",
}


def test_predict_full_payload():
    response = client.post("/predict", json=_FULL_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "treatment_needed" in body
    assert "probability" in body
    assert isinstance(body["treatment_needed"], bool)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_minimal_payload():
    """Only age + gender; everything else imputed."""
    response = client.post("/predict", json={"age": 28, "gender": "Male"})
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["treatment_needed"], bool)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_empty_payload():
    """Completely empty body; all fields imputed."""
    response = client.post("/predict", json={})
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["treatment_needed"], bool)
    assert 0.0 <= body["probability"] <= 1.0


# ---------------------------------------------------------------------------
# Predict — validation errors
# ---------------------------------------------------------------------------
def test_predict_invalid_age_negative():
    response = client.post("/predict", json={"age": -5})
    assert response.status_code == 422


def test_predict_invalid_age_too_old():
    response = client.post("/predict", json={"age": 200})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Response shape
# ---------------------------------------------------------------------------
def test_predict_response_keys_only():
    """Response must contain exactly treatment_needed and probability."""
    response = client.post("/predict", json={"age": 40})
    assert set(response.json().keys()) == {"treatment_needed", "probability"}
