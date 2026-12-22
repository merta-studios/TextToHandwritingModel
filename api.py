"""JSON API for iOS/web clients. User handwriting is processed in-memory only."""
from __future__ import annotations

from typing import Literal
import os

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from fontgen import service
from fontgen.vectorize import VectorizeError, vectorize
from handwriting import svg_content
from neural_handwriting import make_document

app = FastAPI(
    title="TextToHandwriting API",
    version="1.0.0",
    description="Writer-conditioned pen-stroke synthesis. Style samples are never persisted.",
)
API_KEY = os.environ.get("HANDWRITING_API_KEY")


def require_api_key(authorization: str | None = Header(default=None)):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="valid bearer token required")


class StrokeSample(BaseModel):
    char: str = Field(min_length=1, max_length=1, description="Known transcript character for these strokes")
    # Coordinates are millimetres in the UJI writer box (x right, y down).
    strokes: list[list[list[float]]]


class StyleProfile(BaseModel):
    format: Literal["texttohandwriting-style-v1"] = "texttohandwriting-style-v1"
    encoder_version: str = "uji-lstm-v1"
    embedding: list[float] = Field(min_length=64, max_length=64)
    samples: list[StrokeSample] = Field(default_factory=list, max_length=40)
    reference_chars: list[str] = Field(default_factory=list)

    @field_validator("embedding")
    @classmethod
    def finite_embedding(cls, value):
        if not np.isfinite(np.asarray(value, dtype=np.float64)).all():
            raise ValueError("embedding values must be finite")
        return value


class StyleRequest(BaseModel):
    samples: list[StrokeSample] = Field(min_length=1, max_length=40)


class StyleMergeRequest(BaseModel):
    profiles: list[StyleProfile] = Field(min_length=1, max_length=20)


class GenerateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    style_profile: StyleProfile | None = None
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    temperature: float = Field(default=0.15, ge=0.01, le=1.5)
    candidates: int = Field(default=8, ge=1, le=8)
    line_width_mm: float = Field(default=185, ge=40, le=300)
    preview_width: int = Field(default=1200, ge=320, le=2400)


@app.get("/v1/health")
def health():
    model = service.load_model()
    return {"ok": True, "model": "uji-lstm-v1", "style_dimensions": model.cfg["style_dim"],
            "alphabet_size": len(model.char_emb), "device": "numpy/cpu"}


def _create_profile(raw_samples: list[dict]) -> StyleProfile:
    try:
        glyphs, chars = service.parse_samples(raw_samples)
        embedding = service.encode(glyphs, chars)
    except service.BadRequest as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Normalize to plain JSON-compatible coordinates; do not write them to disk/logs.
    normalized = [
        {"char": c, "strokes": [np.asarray(s, dtype=float).round(4).tolist() for s in g]}
        for c, g in zip(chars, glyphs)
    ]
    return StyleProfile(embedding=embedding.astype(float).tolist(), samples=normalized,
                        reference_chars=list(dict.fromkeys(chars)))


@app.post("/v1/style/strokes", response_model=StyleProfile, dependencies=[Depends(require_api_key)])
def style_from_strokes(payload: StyleRequest):
    """Encode a few labelled pen-written glyphs. Feed the returned profile to /v1/generate."""
    return _create_profile([sample.model_dump() for sample in payload.samples])


@app.post("/v1/style/image", response_model=StyleProfile, dependencies=[Depends(require_api_key)])
async def style_from_image(
    image: UploadFile = File(...),
    transcript: str = Form(..., description="Exact left-to-right text on the uploaded line"),
):
    """Vectorize one line image using its transcript, then encode its handwriting style."""
    blob = await image.read(8 * 1024 * 1024 + 1)
    if len(blob) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="image exceeds 8 MB")
    try:
        result = vectorize(blob, transcript)
    except VectorizeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _create_profile(result["samples"])


@app.post("/v1/style/merge", response_model=StyleProfile, dependencies=[Depends(require_api_key)])
def merge_style_profiles(payload: StyleMergeRequest):
    """Combine strokes from multiple line crops/profiles for a richer style vector.

    Repeated characters are kept (up to the sample cap) because the encoder
    averages them; a single glyph per character discards useful variation.
    """
    merged = []
    seen = set()
    for profile in payload.profiles:
        for sample in profile.samples:
            key = (sample.char, len(sample.strokes), round(sum(len(s) for s in sample.strokes), 3))
            if key in seen:
                continue
            seen.add(key)
            merged.append(sample.model_dump())
    if not merged:
        raise HTTPException(status_code=422, detail="profiles must include reference strokes, not only embeddings")
    return _create_profile(merged[:40])


@app.post("/v1/generate", dependencies=[Depends(require_api_key)])
def generate(payload: GenerateRequest):
    """Generate strokes and SVG; style profile can contain strokes or image-derived references."""
    style_vector = None
    style_samples = None
    style_path = None
    if payload.style_profile:
        profile = payload.style_profile
        try:
            style_vector = service.parse_style(profile.embedding)
            if profile.samples:
                raw_samples = [sample.model_dump() for sample in profile.samples]
                service.parse_samples(raw_samples)  # enforce coordinate/point limits before model work
                style_samples = raw_samples
        except service.BadRequest as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        document = make_document(
            payload.text,
            seed=payload.seed,
            temperature=payload.temperature,
            candidates=payload.candidates,
            line_width=payload.line_width_mm,
            style_path=style_path,
            style_vector=style_vector,
            style_samples=style_samples,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    svg = svg_content(document, stroke_width=2.2)
    return {"stroke_data": document, "preview_svg": svg,
            "model": "uji-lstm-v1", "style_reference_count": len(style_samples or [])}
