"""FastAPI real-time & batch inference microservice for Traffic Demand Prediction.

Endpoints:
- ``GET  /health``                         Service & model readiness metadata
- ``GET  /diagnostics``                    Validation, CQR, Moran's I, and PSI/KS drift telemetry
- ``POST /predict``                        Single-query point + 80% CQR interval + TreeSHAP drivers
- ``POST /predict/batch``                  Vectorized batch inference (up to 500 rows)
- ``GET  /locations/{geohash}/trajectory`` 96-slot (15-min) 24-hour demand curve
- ``GET  /city/snapshot``                  All-cell demand scoring for one time slot and weather
- ``GET  /config``                         Cross-links between the web console and the Streamlit app
- ``/console``                             Static web console (served from ``web/``)
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from functools import lru_cache
from pathlib import Path as FsPath
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.inference import TrafficDemandPredictor, classify_intensity
from src.monitoring import RequestMonitor, load_reference
from src.ratelimit import client_key, cost_for, limiter_from_env

_VALID_B32 = set("0123456789bcdefghjkmnpqrstuvwxyz")


@lru_cache(maxsize=1)
def get_predictor() -> TrafficDemandPredictor:
    """Singleton predictor loaded once per worker process."""
    return TrafficDemandPredictor()


@lru_cache(maxsize=1)
def get_monitor() -> RequestMonitor:
    """Singleton window of recent requests used for serving-time drift checks."""
    return RequestMonitor(load_reference())


class ShapDriver(BaseModel):
    feature: str
    label: str
    value: float
    impact: float
    shap_log: float


class DemandQuery(BaseModel):
    geohash: str = Field(..., min_length=4, max_length=12, examples=["qp02zt"])
    hour: int = Field(8, ge=0, le=23, description="Hour of day in 24h format (0..23)")
    minute: int = Field(30, ge=0, le=59, description="Minute of hour (0..59)")
    road_type: Literal["Highway", "Residential", "Street"] = "Residential"
    lanes: int = Field(2, ge=1, le=8)
    large_vehicles: Literal["Allowed", "Not Allowed"] = "Not Allowed"
    landmarks: Literal["Yes", "No"] = "No"
    weather: Literal["Foggy", "Rainy", "Snowy", "Sunny"] = "Sunny"
    temperature: float = Field(24.0, ge=-30.0, le=55.0)
    day: int = Field(49, ge=1, le=366)
    explain: bool = Field(True, description="Include exact TreeSHAP top feature attributions")

    @field_validator("geohash")
    @classmethod
    def validate_geohash_chars(cls, v: str) -> str:
        clean = v.strip().lower()
        if not clean or any(ch not in _VALID_B32 for ch in clean):
            raise ValueError(
                "geohash must contain valid base-32 geohash characters (0-9, b-z excluding a, i, l, o)"
            )
        return clean


class DemandPrediction(BaseModel):
    geohash: str
    lat: float
    lon: float
    timestamp: str
    predicted_demand: float
    lower_80: float
    upper_80: float
    intensity: Literal["low", "moderate", "high", "severe"]
    base_demand: float = 0.0
    top_drivers: list[ShapDriver] = Field(default_factory=list)
    latency_ms: float


class BatchDemandRequest(BaseModel):
    items: list[DemandQuery] = Field(..., min_length=1, max_length=500)


class BatchPredictionItem(BaseModel):
    geohash: str
    timestamp: str
    predicted_demand: float
    lower_80: float
    upper_80: float
    intensity: Literal["low", "moderate", "high", "severe"]


class BatchDemandResponse(BaseModel):
    batch_size: int
    latency_ms: float
    per_item_ms: float
    predictions: list[BatchPredictionItem]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    backend: str
    n_features: int
    n_geohashes: int
    conformal_empirical_coverage: float
    demand_drift_status: str


app = FastAPI(
    title="Traffic Demand Prediction API",
    description=(
        "Spatio-temporal gradient-boosted traffic demand forecasting service with "
        "Conformalized Quantile Regression (80% CQR intervals) and exact TreeSHAP explanations."
    ),
    version="5.0.0",
)


# Per-client token bucket so one caller cannot starve the single CPU of a free instance.
# Added before the CORS middleware so that the 429 reply also carries CORS headers.
rate_limiter = limiter_from_env()


@app.middleware("http")
async def rate_limit(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    cost = cost_for(request.url.path)
    if request.method in ("OPTIONS", "HEAD") or cost == 0:
        return await call_next(request)
    key = client_key(
        request.headers.get("x-forwarded-for"), request.client.host if request.client else None
    )
    allowed, wait = rate_limiter.allow(key, cost)
    if not allowed:
        retry = max(1, int(wait) + 1)
        return JSONResponse(
            status_code=429,
            content={"detail": f"Too many requests. Retry in about {retry} s."},
            headers={"Retry-After": str(retry)},
        )
    return await call_next(request)


# The console may be hosted on GitHub Pages while the API runs elsewhere. The API is
# read-only and holds no user data, so cross-origin GET and POST are allowed for the
# configured origins (override with CORS_ORIGINS, comma separated).
_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "CORS_ORIGINS", "https://simply-mihir.github.io,http://localhost:8000,http://127.0.0.1:8000"
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware, allow_origins=_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"]
)


# HEAD is allowed so uptime monitors (free plans send HEAD) get a 200 with no body.
@app.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    pred = get_predictor()
    meta = pred.metadata
    return HealthResponse(
        status="ok",
        model_version=str(meta["model_version"]),
        backend=str(meta["backend"]),
        n_features=int(meta["n_features"]),
        n_geohashes=int(meta["n_geohashes"]),
        conformal_empirical_coverage=float(meta["conformal"]["calibrated_picp"]),
        demand_drift_status=str(meta["drift_report"]["demand_drift_status"]),
    )


@app.get("/diagnostics", tags=["Diagnostics"])
def get_diagnostics() -> dict[str, Any]:
    return get_predictor().metadata


@app.get("/monitoring/drift", tags=["Diagnostics"])
def serving_drift() -> dict[str, Any]:
    """PSI of recent requests and predictions against the training distribution.

    Needs at least 50 requests in the window; keeps no identifiers and nothing is persisted.
    """
    return get_monitor().report()


@app.post("/predict", response_model=DemandPrediction, tags=["Inference"])
def predict_single(query: DemandQuery) -> DemandPrediction:
    pred = get_predictor()
    res = pred.predict_one(
        geohash=query.geohash,
        hour=query.hour,
        minute=query.minute,
        road_type=query.road_type,
        lanes=query.lanes,
        large_vehicles=query.large_vehicles,
        landmarks=query.landmarks,
        weather=query.weather,
        temperature=query.temperature,
        day=query.day,
        explain=query.explain,
    )
    get_monitor().record(
        hour=query.hour,
        temperature=query.temperature,
        weather=query.weather,
        road_type=query.road_type,
        predicted=float(res["predicted_demand"]),
    )
    return DemandPrediction(**res)


@app.post("/predict/batch", response_model=BatchDemandResponse, tags=["Inference"])
def predict_batch(req: BatchDemandRequest) -> BatchDemandResponse:
    pred = get_predictor()
    rows = [
        {
            "geohash": q.geohash,
            "day": q.day,
            "timestamp": f"{q.hour}:{q.minute}",
            "RoadType": q.road_type,
            "NumberofLanes": q.lanes,
            "LargeVehicles": q.large_vehicles,
            "Landmarks": q.landmarks,
            "Temperature": q.temperature,
            "Weather": q.weather,
        }
        for q in req.items
    ]
    res = pred.predict_df(pd.DataFrame(rows), explain=False)
    items_out: list[BatchPredictionItem] = []
    for i, q in enumerate(req.items):
        val = round(float(res["point"][i]), 5)
        items_out.append(
            BatchPredictionItem(
                geohash=q.geohash,
                timestamp=f"{q.hour:02d}:{q.minute:02d}",
                predicted_demand=val,
                lower_80=round(float(res["lower_80"][i]), 5),
                upper_80=round(float(res["upper_80"][i]), 5),
                intensity=classify_intensity(val),  # type: ignore[arg-type]
            )
        )
        get_monitor().record(
            hour=q.hour,
            temperature=q.temperature,
            weather=q.weather,
            road_type=q.road_type,
            predicted=val,
        )
    lat_ms = float(res["latency_ms"])
    n = len(req.items)
    return BatchDemandResponse(
        batch_size=n,
        latency_ms=lat_ms,
        per_item_ms=round(lat_ms / n, 4),
        predictions=items_out,
    )


@app.get("/locations/{geohash}/trajectory", tags=["Inference"])
def location_trajectory(
    geohash: str = Path(..., min_length=4, max_length=12),
    road_type: Literal["Highway", "Residential", "Street"] | None = Query(None),
    lanes: int | None = Query(None, ge=1, le=8),
    weather: Literal["Foggy", "Rainy", "Snowy", "Sunny"] | None = Query(None),
    temperature: float | None = Query(None, ge=-30.0, le=55.0),
) -> dict[str, Any]:
    clean_gh = geohash.strip().lower()
    if any(ch not in _VALID_B32 for ch in clean_gh):
        raise HTTPException(status_code=422, detail="Invalid base-32 geohash string.")

    pred = get_predictor()
    defaults = pred.location_defaults(clean_gh)
    curve = pred.predict_24h_curve(
        geohash=clean_gh,
        road_type=road_type or str(defaults["default_road_type"]),
        lanes=lanes if lanes is not None else int(defaults["default_lanes"]),
        large_vehicles=str(defaults["default_large_vehicles"]),
        landmarks=str(defaults["default_landmarks"]),
        weather=weather or str(defaults["default_weather"]),
        temperature=temperature
        if temperature is not None
        else float(defaults["default_temperature"]),
    )
    return {
        "geohash": clean_gh,
        "known_in_catalog": clean_gh in pred.location_catalog,
        "location_stats": defaults,
        "slots": curve.round(5).to_dict(orient="records"),
    }


@lru_cache(maxsize=256)
def _city_snapshot_rows(
    hour: int, minute: int, weather: str, temperature: float, road_override: str | None
) -> list[dict[str, Any]]:
    snap = get_predictor().predict_city_snapshot(
        hour=hour,
        minute=minute,
        weather=weather,
        temperature=temperature,
        road_override=road_override,
    )
    out = snap.rename(
        columns={
            "RoadType": "road",
            "NumberofLanes": "lanes",
            "LargeVehicles": "large",
            "Landmarks": "marks",
            "predicted": "pred",
            "lower_80": "lo",
            "upper_80": "hi",
            "hist_mean": "hist",
        }
    )[
        [
            "geohash",
            "lat",
            "lon",
            "cluster",
            "road",
            "lanes",
            "large",
            "marks",
            "pred",
            "lo",
            "hi",
            "hist",
        ]
    ]
    return out.round(5).to_dict(orient="records")


@app.get("/city/snapshot", tags=["Inference"])
def city_snapshot(
    hour: int = Query(8, ge=0, le=23),
    minute: int = Query(30, ge=0, le=59),
    weather: Literal["Foggy", "Rainy", "Snowy", "Sunny"] = "Sunny",
    temperature: float = Query(24.0, ge=-30.0, le=55.0),
    road_override: Literal["Highway", "Residential", "Street"] | None = None,
) -> dict[str, Any]:
    """Score every catalogued geohash at one time slot under one weather scenario."""
    rows = _city_snapshot_rows(hour, minute, weather, round(temperature, 1), road_override)
    return {"timestamp": f"{hour:02d}:{minute:02d}", "n_cells": len(rows), "cells": rows}


@app.get("/config", tags=["System"])
def console_config() -> dict[str, str]:
    """Where the sibling Streamlit dashboard lives (override with ``STREAMLIT_URL``)."""
    return {"streamlit_url": os.environ.get("STREAMLIT_URL", "http://localhost:8501")}


_WEB_DIR = FsPath(__file__).resolve().parents[1] / "web"
if _WEB_DIR.is_dir():
    app.mount("/console", StaticFiles(directory=_WEB_DIR, html=True), name="console")
