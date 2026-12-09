"""Statistical, spatial, uncertainty, and drift diagnostics for traffic demand forecasting.

Includes:
- Conformalized Quantile Regression (CQR, Romano et al. 2019) for finite-sample
  calibrated prediction intervals with empirical coverage (PICP) and width (MPIW).
- Global Moran's I spatial autocorrelation test over a k-NN geohash weight graph.
- Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) temporal
  regime-shift / drift diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

FEATURE_LABELS: dict[str, str] = {
    "cal_profile": "Calibrated Reference Profile",
    "cal_factor": "Day-Level Regime Factor",
    "d48_smooth": "Smoothed Day-48 Slot Profile",
    "d48_prev": "Lag -15m Reference Demand",
    "d48_next": "Lead +15m Reference Demand",
    "d48_prev2": "Lag -30m Reference Demand",
    "d48_next2": "Lead +30m Reference Demand",
    "d48_trend": "Local 30m Demand Slope",
    "nb_demand": "k-NN Spatial Spillover",
    "recent_gh": "Recent Geohash Demand Level",
    "te_geohash": "Location Historical Mean (TE)",
    "te_geohash_hour": "Location x Hour Mean (TE)",
    "te_geohash_mod": "Location x 15m Slot Mean (TE)",
    "te_geohash_RoadType": "Location x Road Type (TE)",
    "te_gh4": "Macro-District Mean (gh4 TE)",
    "te_gh4_hour": "Macro-District x Hour (gh4 TE)",
    "te_gh5_hour": "Neighborhood x Hour (gh5 TE)",
    "te_RoadType": "Road Type Historical Mean (TE)",
    "te_RoadType_hour": "Road Type x Hour Mean (TE)",
    "te_Weather": "Weather Historical Mean (TE)",
    "te_Weather_hour": "Weather x Hour Mean (TE)",
    "RoadType": "Road Type Category",
    "NumberofLanes": "Number of Lanes",
    "LargeVehicles": "Large Vehicles Permitted",
    "Landmarks": "Nearby Landmarks",
    "Weather": "Weather Condition",
    "Temperature": "Ambient Temperature (C)",
    "gh_lat": "Latitude",
    "gh_lon": "Longitude",
    "geo_cluster": "K-Means Geo-Cluster (k=30)",
    "gh_code": "Geohash Identifier",
    "gh_pre4": "Geohash-4 Prefix",
    "gh_pre5": "Geohash-5 Prefix",
    "mod": "Minutes of Day",
    "hour": "Hour of Day",
    "minute": "Minute Bucket",
    "mod_sin": "Time-of-Day Sine",
    "mod_cos": "Time-of-Day Cosine",
    "hour_sin": "Hour Sine",
    "hour_cos": "Hour Cosine",
    "day": "Day Index",
    "day_of_week": "Day of Week",
}


def friendly_feature_name(col: str) -> str:
    """Return a clean human-readable label for a feature column."""
    return FEATURE_LABELS.get(col, col)


@dataclass
class ConformalQuantileCalibrator:
    """Conformalized Quantile Regression (CQR) interval calibrator.

    Given lower/upper quantile estimates ``(q_low, q_high)`` and target miscoverage
    ``alpha`` (default ``0.20`` for 80% intervals), computes the finite-sample
    conformal adjustment ``offset_`` on a held-out calibration split:

        E_i = max(q_low_i - y_i, y_i - q_high_i)
        offset_ = Quantile(E, ceil((n + 1) * (1 - alpha)) / n)
    """

    alpha: float = 0.20
    clip_min: float = 0.0
    clip_max: float = 1.0
    offset_: float = 0.0

    def fit(
        self,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
    ) -> ConformalQuantileCalibrator:
        y_arr = np.asarray(y_cal, dtype=float)
        lo_arr = np.minimum(q_low_cal, q_high_cal)
        hi_arr = np.maximum(q_low_cal, q_high_cal)
        scores = np.maximum(lo_arr - y_arr, y_arr - hi_arr)
        n = len(scores)
        if n == 0:
            self.offset_ = 0.0
            return self
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha)) / n))
        self.offset_ = float(np.quantile(scores, q_level))
        return self

    def calibrate(
        self,
        point: np.ndarray,
        q_low: np.ndarray,
        q_high: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated ``(lower, upper)`` arrays guaranteed to bracket ``point``."""
        pt = np.clip(np.asarray(point, dtype=float), self.clip_min, self.clip_max)
        raw_lo = np.minimum(q_low, q_high) - self.offset_
        raw_hi = np.maximum(q_low, q_high) + self.offset_
        lower = np.clip(np.minimum(raw_lo, pt), self.clip_min, self.clip_max)
        upper = np.clip(np.maximum(raw_hi, pt), self.clip_min, self.clip_max)
        return lower, upper


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    """Compute Prediction Interval Coverage Probability (PICP) and Mean Width (MPIW)."""
    y_arr = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    covered = (y_arr >= lo) & (y_arr <= hi)
    return {
        "picp": float(np.mean(covered)) if len(y_arr) > 0 else 0.0,
        "mpiw": float(np.mean(hi - lo)) if len(y_arr) > 0 else 0.0,
    }


def morans_i_knn(
    coords: np.ndarray,
    values: np.ndarray,
    k: int = 6,
    n_permutations: int = 199,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Global Moran's I spatial autocorrelation over a row-standardized k-NN graph.

    Args:
        coords: Array of shape ``(N, 2)`` containing ``(lat, lon)`` per location.
        values: Array of shape ``(N,)`` containing mean residual or demand per location.
        k: Number of nearest spatial neighbours.
        n_permutations: Monte Carlo permutations for empirical p-value and z-score.
        seed: Random seed for permutation reproducibility.

    Returns:
        Dictionary with ``morans_i``, ``expected_i``, ``z_score``, and ``p_value``.
    """
    pts = np.asarray(coords, dtype=float)
    z = np.asarray(values, dtype=float) - float(np.mean(values))
    n = len(z)
    denom = float(np.sum(z**2))
    if n <= 3 or denom <= 1e-15:
        return {"morans_i": 0.0, "expected_i": 0.0, "z_score": 0.0, "p_value": 1.0}

    k_eff = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1)
    nn.fit(pts)
    _, indices = nn.kneighbors(pts)
    nb_idx = indices[:, 1:]  # shape (N, k_eff), row-standardized weight = 1 / k_eff

    lag_z = np.mean(z[nb_idx], axis=1)
    observed_i = float(np.sum(z * lag_z) / denom)
    expected_i = -1.0 / (n - 1)

    rng = np.random.default_rng(seed)
    perm_i = np.empty(n_permutations, dtype=float)
    for p in range(n_permutations):
        zp = rng.permutation(z)
        perm_i[p] = float(np.sum(zp * np.mean(zp[nb_idx], axis=1)) / denom)

    std_perm = float(np.std(perm_i))
    z_score = (observed_i - float(np.mean(perm_i))) / std_perm if std_perm > 1e-12 else 0.0
    extreme = int(np.sum(np.abs(perm_i - expected_i) >= abs(observed_i - expected_i)))
    p_value = float((extreme + 1) / (n_permutations + 1))

    return {
        "morans_i": round(observed_i, 5),
        "expected_i": round(expected_i, 5),
        "z_score": round(z_score, 3),
        "p_value": round(p_value, 5),
    }


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between ``reference`` and ``current``."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        edges = np.linspace(
            float(min(ref.min(), cur.min())), float(max(ref.max(), cur.max())) + eps, 5
        )
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 5)


def psi_severity(psi_val: float) -> str:
    """Classify PSI drift magnitude using industry thresholds."""
    if psi_val < 0.10:
        return "stable"
    if psi_val < 0.25:
        return "moderate_shift"
    return "significant_regime_shift"


def compute_drift_report(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compare Day 48 vs Day 49 matched night-window (00:00–02:00) distributions."""
    df = train_df.copy()
    mods = df["timestamp"].map(lambda s: int(str(s).split(":")[0]) * 60 + int(str(s).split(":")[1]))
    df["mod"] = mods
    max_d49_mod = int(df.loc[df["day"] == 49, "mod"].max()) if (df["day"] == 49).any() else 120

    ref_night = df[(df["day"] == 48) & (df["mod"] <= max_d49_mod)]
    cur_night = df[(df["day"] == 49) & (df["mod"] <= max_d49_mod)]

    ref_y = pd.to_numeric(ref_night["demand"], errors="coerce").dropna().to_numpy(dtype=float)
    cur_y = pd.to_numeric(cur_night["demand"], errors="coerce").dropna().to_numpy(dtype=float)

    demand_psi = compute_psi(ref_y, cur_y)
    ks_res = stats.ks_2samp(ref_y, cur_y) if len(ref_y) > 0 and len(cur_y) > 0 else None
    ref_mean = float(np.mean(ref_y)) if len(ref_y) > 0 else 0.0
    cur_mean = float(np.mean(cur_y)) if len(cur_y) > 0 else 0.0
    surge_ratio = cur_mean / ref_mean if ref_mean > 1e-9 else 1.0

    ref_temp = (
        pd.to_numeric(ref_night["Temperature"], errors="coerce").dropna().to_numpy(dtype=float)
    )
    cur_temp = (
        pd.to_numeric(cur_night["Temperature"], errors="coerce").dropna().to_numpy(dtype=float)
    )
    temp_psi = compute_psi(ref_temp, cur_temp)

    return {
        "matched_window": f"00:00 - {max_d49_mod // 60:02d}:{max_d49_mod % 60:02d}",
        "ref_day": 48,
        "cur_day": 49,
        "ref_samples": int(len(ref_y)),
        "cur_samples": int(len(cur_y)),
        "ref_mean_demand": round(ref_mean, 5),
        "cur_mean_demand": round(cur_mean, 5),
        "demand_surge_ratio": round(float(surge_ratio), 4),
        "demand_psi": demand_psi,
        "demand_drift_status": psi_severity(demand_psi),
        "ks_statistic": round(float(ks_res.statistic), 5) if ks_res is not None else 0.0,
        "ks_pvalue": float(ks_res.pvalue) if ks_res is not None else 1.0,
        "temperature_psi": temp_psi,
        "temperature_drift_status": psi_severity(temp_psi),
    }
