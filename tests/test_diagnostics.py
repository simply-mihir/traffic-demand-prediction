"""Unit tests for Conformal Quantile calibration, Moran's I, and PSI drift metrics."""

from __future__ import annotations

import numpy as np

from src.diagnostics import (
    ConformalQuantileCalibrator,
    compute_psi,
    interval_metrics,
    morans_i_knn,
    psi_severity,
)


def test_conformal_quantile_calibrator_coverage_and_ordering() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test = 600, 600
    x_cal = rng.uniform(0.05, 0.8, n_cal)
    y_cal = np.clip(x_cal + rng.normal(0.0, 0.08, n_cal), 0.0, 1.0)
    # Intentionally narrow raw quantile bands (~50% coverage before CQR)
    q_lo_cal = np.clip(x_cal - 0.04, 0.0, 1.0)
    q_hi_cal = np.clip(x_cal + 0.04, 0.0, 1.0)

    cqr = ConformalQuantileCalibrator(alpha=0.20).fit(y_cal, q_lo_cal, q_hi_cal)
    assert cqr.offset_ > 0.03

    x_te = rng.uniform(0.05, 0.8, n_test)
    y_te = np.clip(x_te + rng.normal(0.0, 0.08, n_test), 0.0, 1.0)
    lo, hi = cqr.calibrate(x_te, np.clip(x_te - 0.04, 0.0, 1.0), np.clip(x_te + 0.04, 0.0, 1.0))

    assert np.all(lo >= 0.0) and np.all(hi <= 1.0)
    assert np.all(lo <= x_te) and np.all(x_te <= hi)
    stats = interval_metrics(y_te, lo, hi)
    assert 0.75 <= stats["picp"] <= 0.90


def test_morans_i_distinguishes_spatial_clusters_from_noise() -> None:
    rng = np.random.default_rng(42)
    coords = rng.uniform(0.0, 10.0, size=(120, 2))
    smooth_signal = np.sin(coords[:, 0] * 0.5) + np.cos(coords[:, 1] * 0.5)
    white_noise = rng.normal(0.0, 1.0, size=120)

    clustered = morans_i_knn(coords, smooth_signal, k=6, n_permutations=99, seed=42)
    random_field = morans_i_knn(coords, white_noise, k=6, n_permutations=99, seed=42)

    assert clustered["morans_i"] > 0.6
    assert clustered["p_value"] <= 0.05
    assert abs(random_field["morans_i"]) < 0.2


def test_psi_drift_thresholds() -> None:
    rng = np.random.default_rng(9)
    ref = rng.normal(0.10, 0.03, size=2000)
    same = rng.normal(0.10, 0.03, size=2000)
    shifted = rng.normal(0.16, 0.05, size=2000)

    psi_same = compute_psi(ref, same)
    psi_shifted = compute_psi(ref, shifted)

    assert psi_same < 0.05
    assert psi_severity(psi_same) == "stable"
    assert psi_shifted > 0.25
    assert psi_severity(psi_shifted) == "significant_regime_shift"
