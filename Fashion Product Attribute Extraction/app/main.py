"""
FastAPI service exposing POST /extract, which converts a raw product description
into structured JSON attributes (category, silhouette, fabric, neckline, sleeve,
length, embellishment, color).

Run locally:
    uvicorn app.main:app --reload --port 8000

Then:
    curl -X POST http://localhost:8000/extract \
         -H "Content-Type: application/json" \
         -d '{"description": "Women'"'"'s red cotton round neck half sleeve kurti with embroidery"}'
"""

import os
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ATTRS = ["category", "silhouette", "fabric", "neckline", "sleeve", "length", "embellishment", "color"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_pipeline = None
_encoders = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Product Attribute Extraction API",
    description="Converts unstructured fashion product descriptions into structured attributes.",
    version="1.0.0",
    lifespan=lifespan,
)


class ExtractRequest(BaseModel):
    description: str = Field(..., min_length=3, description="Raw product description text")


class ExtractResponse(BaseModel):
    category: str
    silhouette: str
    fabric: str
    neckline: str
    sleeve: str
    length: str
    embellishment: str
    color: str


def load_model():
    global _pipeline, _encoders
    if _pipeline is None:
        model_path = os.path.join(MODEL_DIR, "product_attribute_model.pkl")
        encoders_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
        if not os.path.exists(model_path):
            raise RuntimeError(
                "Model artifacts not found. Run `python models/train.py` first."
            )
        _pipeline = joblib.load(model_path)
        _encoders = joblib.load(encoders_path)
    return _pipeline, _encoders


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    pipeline, encoders = load_model()

    if not req.description.strip():
        raise HTTPException(status_code=400, detail="description must not be empty")

    prediction = pipeline.predict([req.description])[0]

    decoded = {}
    for i, col in enumerate(ATTRS):
        decoded[col] = encoders[col].inverse_transform([prediction[i]])[0]

    return decoded
