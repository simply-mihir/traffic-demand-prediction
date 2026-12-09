"""Real-time and batch inference engine for Traffic Demand Prediction.

Loads compact pre-trained LightGBM point & quantile models alongside the fitted
``SpatioTemporalFeatureBuilder`` and CQR conformal interval calibrator from
``app/artifacts/``. Powers both the Streamlit dashboard and the FastAPI service.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.diagnostics import ConformalQuantileCalibrator, friendly_feature_name
from src.feature_engineering import SpatioTemporalFeatureBuilder, gh_decode

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "app" / "artifacts"


def classify_intensity(demand: float) -> str:
    """Categorize normalized traffic demand into an operational congestion tier."""
    if demand < 0.05:
        return "low"
    if demand < 0.15:
        return "moderate"
    if demand < 0.35:
        return "high"
    return "severe"


def _load_gzip_booster(path: Path) -> lgb.Booster:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        model_str = fh.read()
    return lgb.Booster(model_str=model_str)


class TrafficDemandPredictor:
    """Production inference wrapper providing point estimates, calibrated 80% intervals,
    exact TreeSHAP attributions, 24-hour trajectories, and city-wide spatial snapshots.
    """

    def __init__(self, artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR) -> None:
        self.artifact_dir = Path(artifact_dir)
        if not self.artifact_dir.exists():
            raise FileNotFoundError(
                f"Artifact directory {self.artifact_dir} not found. Run `python src/export_artifacts.py`."
            )

        json_fb_path = self.artifact_dir / "feature_builder.json.gz"
        if json_fb_path.exists():
            self.feature_builder = SpatioTemporalFeatureBuilder.load_json_gz(json_fb_path)
        else:
            self.feature_builder = joblib.load(self.artifact_dir / "feature_builder.joblib")
        self.point_booster = _load_gzip_booster(self.artifact_dir / "lgbm_point.txt.gz")
        self.q10_booster = _load_gzip_booster(self.artifact_dir / "lgbm_q10.txt.gz")
        self.q90_booster = _load_gzip_booster(self.artifact_dir / "lgbm_q90.txt.gz")

        with open(self.artifact_dir / "diagnostics.json", encoding="utf-8") as fh:
            self.metadata: dict[str, Any] = json.load(fh)

        with open(self.artifact_dir / "location_catalog.json", encoding="utf-8") as fh:
            self.location_catalog: dict[str, dict[str, Any]] = json.load(fh)

        cqr_cfg = self.metadata.get("conformal", {})
        self.calibrator = ConformalQuantileCalibrator(
            alpha=float(cqr_cfg.get("alpha", 0.20)),
            offset_=float(cqr_cfg.get("offset", 0.0)),
        )
        self.feature_names: list[str] = self.feature_builder.feature_names_out_
        self.geohashes: list[str] = sorted(self.location_catalog.keys())

        # Pre-build static city frame for fast city-wide snapshot scoring
        rows = []
        for gh in self.geohashes:
            info = self.location_catalog[gh]
            rows.append(
                {
                    "geohash": gh,
                    "lat": float(info["lat"]),
                    "lon": float(info["lon"]),
                    "cluster": int(info["cluster"]),
                    "RoadType": str(info["default_road_type"]),
                    "NumberofLanes": int(info["default_lanes"]),
                    "LargeVehicles": str(info["default_large_vehicles"]),
                    "Landmarks": str(info["default_landmarks"]),
                    "hist_mean": float(info["demand_mean"]),
                    "hist_max": float(info["demand_max"]),
                }
            )
        self._city_base_df = pd.DataFrame(rows)

    def location_defaults(self, geohash: str) -> dict[str, Any]:
        """Return empirical default context and stats for a geohash."""
        if geohash in self.location_catalog:
            return self.location_catalog[geohash]
        lat, lon = gh_decode(geohash)
        return {
            "lat": lat,
            "lon": lon,
            "cluster": 0,
            "count": 0,
            "demand_mean": float(self.metadata.get("global_mean", 0.094)),
            "demand_min": 0.0,
            "demand_max": 1.0,
            "n_timestamps": 0,
            "default_road_type": "Residential",
            "default_lanes": 2,
            "default_large_vehicles": "Not Allowed",
            "default_landmarks": "No",
            "default_weather": "Sunny",
            "default_temperature": 22.0,
        }

    def predict_df(
        self,
        df: pd.DataFrame,
        explain: bool = False,
        top_k_shap: int = 8,
    ) -> dict[str, Any]:
        """Run vectorized point + calibrated 80% interval inference on ``df``."""
        t0 = time.perf_counter()
        X = self.feature_builder.transform(df)

        n_threads = 1 if len(X) <= 256 else 0
        point_log = np.asarray(self.point_booster.predict(X, num_threads=n_threads), dtype=float)
        q10_log = np.asarray(self.q10_booster.predict(X, num_threads=n_threads), dtype=float)
        q90_log = np.asarray(self.q90_booster.predict(X, num_threads=n_threads), dtype=float)

        point = np.clip(np.expm1(point_log), 0.0, 1.0)
        q10_raw = np.clip(np.expm1(q10_log), 0.0, 1.0)
        q90_raw = np.clip(np.expm1(q90_log), 0.0, 1.0)
        lower, upper = self.calibrator.calibrate(point, q10_raw, q90_raw)

        result: dict[str, Any] = {
            "point": point,
            "lower_80": lower,
            "upper_80": upper,
            "features": X,
        }

        if explain:
            # LightGBM pred_contrib returns exact TreeSHAP values in log1p space:
            # shape = (n_rows, n_features + 1), last column = expected base value.
            contrib = np.asarray(
                self.point_booster.predict(X, pred_contrib=True, num_threads=n_threads),
                dtype=float,
            )
            shap_matrix = contrib[:, :-1]
            base_log = contrib[:, -1]

            explanations: list[list[dict[str, Any]]] = []
            for row_idx in range(len(X)):
                vals = shap_matrix[row_idx]
                # Convert log1p additive effects into approximate demand-scale impacts
                scale = float(np.expm1(point_log[row_idx]) + 1.0)
                impacts = vals * scale
                order = np.argsort(np.abs(impacts))[::-1][:top_k_shap]
                items = []
                for j in order:
                    fname = self.feature_names[j]
                    items.append(
                        {
                            "feature": fname,
                            "label": friendly_feature_name(fname),
                            "value": round(float(X.iloc[row_idx, j]), 5),
                            "impact": round(float(impacts[j]), 5),
                            "shap_log": round(float(vals[j]), 5),
                        }
                    )
                explanations.append(items)
            result["explanations"] = explanations
            result["base_demand"] = np.clip(np.expm1(base_log), 0.0, 1.0)

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return result

    def predict_one(
        self,
        geohash: str,
        hour: int,
        minute: int,
        road_type: str = "Residential",
        lanes: int = 2,
        large_vehicles: str = "Not Allowed",
        landmarks: str = "No",
        weather: str = "Sunny",
        temperature: float = 24.0,
        day: int = 49,
        explain: bool = True,
        top_k_shap: int = 8,
    ) -> dict[str, Any]:
        """Predict demand, calibrated 80% interval, and SHAP drivers for a single query."""
        row = pd.DataFrame(
            [
                {
                    "geohash": geohash,
                    "day": day,
                    "timestamp": f"{int(hour)}:{int(minute)}",
                    "RoadType": road_type,
                    "NumberofLanes": lanes,
                    "LargeVehicles": large_vehicles,
                    "Landmarks": landmarks,
                    "Temperature": temperature,
                    "Weather": weather,
                }
            ]
        )
        res = self.predict_df(row, explain=explain, top_k_shap=top_k_shap)
        pred = float(res["point"][0])
        lo = float(res["lower_80"][0])
        hi = float(res["upper_80"][0])
        lat, lon = gh_decode(geohash)
        return {
            "geohash": geohash,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "timestamp": f"{int(hour):02d}:{int(minute):02d}",
            "predicted_demand": round(pred, 5),
            "lower_80": round(lo, 5),
            "upper_80": round(hi, 5),
            "intensity": classify_intensity(pred),
            "top_drivers": res.get("explanations", [[]])[0],
            "base_demand": round(float(res.get("base_demand", [0.0])[0]), 5),
            "latency_ms": res["latency_ms"],
        }

    def predict_24h_curve(
        self,
        geohash: str,
        road_type: str,
        lanes: int,
        large_vehicles: str,
        landmarks: str,
        weather: str,
        temperature: float,
        day: int = 49,
    ) -> pd.DataFrame:
        """Forecast all 96 15-minute intervals across 24 hours for ``geohash``."""
        rows = []
        for slot in range(96):
            h, m = divmod(slot * 15, 60)
            rows.append(
                {
                    "slot": slot,
                    "hour": h,
                    "minute": m,
                    "time_label": f"{h:02d}:{m:02d}",
                    "geohash": geohash,
                    "day": day,
                    "timestamp": f"{h}:{m}",
                    "RoadType": road_type,
                    "NumberofLanes": lanes,
                    "LargeVehicles": large_vehicles,
                    "Landmarks": landmarks,
                    "Temperature": temperature,
                    "Weather": weather,
                }
            )
        query_df = pd.DataFrame(rows)
        res = self.predict_df(query_df, explain=False)
        feats = res["features"]
        out = query_df[["slot", "hour", "minute", "time_label"]].copy()
        out["predicted"] = res["point"]
        out["lower_80"] = res["lower_80"]
        out["upper_80"] = res["upper_80"]
        out["ref_day_profile"] = feats["d48_smooth"].to_numpy(dtype=float)
        out["spatial_spillover"] = feats["nb_demand"].to_numpy(dtype=float)
        return out

    def predict_city_snapshot(
        self,
        hour: int,
        minute: int,
        weather: str = "Sunny",
        temperature: float = 24.0,
        road_override: str | None = None,
        day: int = 49,
    ) -> pd.DataFrame:
        """Score all ~1,250 city geohashes simultaneously for a selected time & weather."""
        query = pd.DataFrame(
            {
                "geohash": self._city_base_df["geohash"],
                "day": day,
                "timestamp": f"{int(hour)}:{int(minute)}",
                "RoadType": road_override if road_override else self._city_base_df["RoadType"],
                "NumberofLanes": self._city_base_df["NumberofLanes"],
                "LargeVehicles": self._city_base_df["LargeVehicles"],
                "Landmarks": self._city_base_df["Landmarks"],
                "Temperature": float(temperature),
                "Weather": weather,
            }
        )
        res = self.predict_df(query, explain=False)
        snap = self._city_base_df[
            [
                "geohash",
                "lat",
                "lon",
                "cluster",
                "RoadType",
                "NumberofLanes",
                "LargeVehicles",
                "Landmarks",
                "hist_mean",
                "hist_max",
            ]
        ].copy()
        snap["predicted"] = res["point"]
        snap["lower_80"] = res["lower_80"]
        snap["upper_80"] = res["upper_80"]
        snap["uncertainty_width"] = snap["upper_80"] - snap["lower_80"]
        snap["delta_vs_hist"] = snap["predicted"] - snap["hist_mean"]
        return snap
