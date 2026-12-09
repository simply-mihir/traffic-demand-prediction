"""Contract and validation tests for the FastAPI inference microservice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_and_diagnostics_endpoints() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_features"] == 42
    assert body["n_geohashes"] > 1000
    assert 0.75 <= body["conformal_empirical_coverage"] <= 0.98

    d = client.get("/diagnostics")
    assert d.status_code == 200
    diag = d.json()
    assert "validation" in diag and "spatial_autocorrelation" in diag and "drift_report" in diag


def test_single_prediction_responds_to_context_and_includes_shap() -> None:
    q_res = {
        "geohash": "qp02zt",
        "hour": 8,
        "minute": 30,
        "road_type": "Residential",
        "lanes": 1,
        "weather": "Sunny",
        "temperature": 24.0,
        "explain": True,
    }
    q_hwy = {
        **q_res,
        "road_type": "Highway",
        "lanes": 5,
        "weather": "Rainy",
        "temperature": 16.0,
    }

    r1 = client.post("/predict", json=q_res)
    r2 = client.post("/predict", json=q_hwy)
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()

    assert 0.0 <= b1["lower_80"] <= b1["predicted_demand"] <= b1["upper_80"] <= 1.0
    assert 0.0 <= b2["lower_80"] <= b2["predicted_demand"] <= b2["upper_80"] <= 1.0
    assert b1["predicted_demand"] != b2["predicted_demand"]
    assert len(b1["top_drivers"]) == 8


def test_batch_and_trajectory_endpoints() -> None:
    batch_req = {
        "items": [
            {"geohash": "qp02zt", "hour": 7, "minute": 15, "road_type": "Highway", "lanes": 4},
            {"geohash": "qp08bj", "hour": 22, "minute": 0, "road_type": "Residential", "lanes": 1},
        ]
    }
    rb = client.post("/predict/batch", json=batch_req)
    assert rb.status_code == 200
    bb = rb.json()
    assert bb["batch_size"] == 2
    assert len(bb["predictions"]) == 2

    rt = client.get("/locations/qp02zt/trajectory?road_type=Highway&lanes=4")
    assert rt.status_code == 200
    bt = rt.json()
    assert bt["known_in_catalog"] is True
    assert len(bt["slots"]) == 96


def test_validation_rejects_invalid_geohash_and_hour() -> None:
    # 'a' and '!' are invalid base-32 geohash characters
    r_bad_gh = client.post("/predict", json={"geohash": "aaaa!!", "hour": 8, "minute": 0})
    assert r_bad_gh.status_code == 422

    r_bad_hr = client.post("/predict", json={"geohash": "qp02zt", "hour": 27, "minute": 0})
    assert r_bad_hr.status_code == 422
