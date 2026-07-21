"""
Basic tests for the /extract endpoint and the underlying model artifacts.
Run with: pytest tests/
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_extract_returns_all_attributes():
    payload = {"description": "Women's red cotton round neck half sleeve kurti with embroidery"}
    response = client.post("/extract", json=payload)
    assert response.status_code == 200
    body = response.json()
    expected_keys = {"category", "silhouette", "fabric", "neckline", "sleeve", "length", "embellishment", "color"}
    assert set(body.keys()) == expected_keys
    for v in body.values():
        assert isinstance(v, str) and len(v) > 0


def test_extract_rejects_empty_description():
    response = client.post("/extract", json={"description": "   "})
    assert response.status_code == 400


def test_extract_rejects_missing_field():
    response = client.post("/extract", json={})
    assert response.status_code == 422
