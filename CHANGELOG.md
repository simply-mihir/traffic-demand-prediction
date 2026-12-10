# Changelog

All notable iterations of this project.

## Unreleased

- **API protection:** per-client token-bucket rate limit (`src/ratelimit.py`, `429` with `Retry-After`, exempt health and docs) and a lower `/predict/batch` cap of 500 rows.
- **Console tests:** pure helpers moved to `web/lib.js` and covered by 17 zero-dependency `node:test` cases (colour ramp, tiers, quantiles, shareable-link parsing, impact maths) plus structure checks that every element id the script uses exists, ids are unique and house style holds. A pytest case keeps the console's congestion cut points in step with `classify_intensity()`.
- **Load testing:** `src/loadtest.py`, a concurrent HTTP load test (p50/p95/p99, throughput, error rate, optional p95 budget), also run as a small gate in CI.
- **Drift monitoring:** `src/monitoring.py` and `GET /monitoring/drift` compare recent serving requests with the training distribution using PSI; reference built by `src/build_reference.py`.

## v5.0 — Production ML, Conformal Uncertainty, FastAPI & Live Telemetry Console (current)

### Live Dashboard & UI Overhaul (`app/streamlit_app.py`)
- Replaced static CSV profile lookup with **live LightGBM point + Conformal Quantile inference** across all 9 sidebar controls (location, hour, 15m bucket, roadway override, lanes, large vehicles, landmarks, weather, temperature).
- Added **What-If infrastructure & weather simulator** computing real-time demand deltas against each cell's empirical baseline.
- Added **96-slot (15-min) interactive Plotly forecast curves** with calibrated 80% CQR uncertainty bands, reference-day overlays, and **local TreeSHAP driver charts**.
- Built a **1,249-cell 3D PyDeck city-wide demand surface** scoring the entire urban grid simultaneously, plus corridor bottleneck rankings.
- Redesigned visual system with `Outfit` + `JetBrains Mono` (`tabular-nums`) typography, dark slate-obsidian surfaces, single signal-teal accent, and native bordered containers (fixing broken raw HTML wrapper `<div>`s).

### Data Science & Statistical Rigor (`src/feature_engineering.py`, `src/diagnostics.py`)
- Refactored feature pipeline into stateful, scikit-learn compatible `SpatioTemporalFeatureBuilder` (`42` features including deterministic `KMeans(k=30)` geo-clusters, `day_of_week`, and `k=6` spatial neighbour spillover) with **zero out-of-fold target leakage** and **zero train-serve skew**.
- Implemented **Conformalized Quantile Regression (CQR)** (`ConformalQuantileCalibrator`), lifting temporal forward-holdout coverage from `70.1%` (uncalibrated quantiles) to **`83.8%`** (80% target) while improving forward-holdout $R^2$ to **`0.8009`**.
- Added **Global Moran's $I$** spatial autocorrelation verification (`-69.3%` drop in spatial residual clustering: `0.4302 -> 0.1320`) and **PSI / Kolmogorov-Smirnov** Day 48 → Day 49 regime-shift drift diagnostics.

### ML Engineering & Software Architecture (`src/api.py`, `src/inference.py`, `tests/`)
- Built typed **FastAPI** microservice (`/health`, `/diagnostics`, `/predict`, `/predict/batch`, `/locations/{geohash}/trajectory`) with Pydantic v2 base-32 geohash validation.
- Optimized feature lookup path to achieve **`24.95 ms` p50 single-query latency**, **`0.383 ms/row` amortized HTTP batch latency**, and **`~11,262 predictions/sec`** vectorized city throughput (`src/benchmark.py`).
- Added `pyproject.toml`, multi-service `docker-compose.yml` (FastAPI + Streamlit), safe `Makefile` / isolated temp-dir smoke test (protecting local `data/*.csv`), and a **12-test `pytest` suite** (zero-leakage property tests, CQR/Moran/PSI tests, FastAPI `TestClient` tests, and headless Streamlit `AppTest` UI tests) enforced in GitHub Actions CI alongside `ruff` and `mypy`.

## v4.0 — Full Portfolio Release
- Initial Streamlit demo serving precomputed aggregated CSV profiles on HuggingFace Spaces and Streamlit Cloud.
- Added error analysis, ablation study, geospatial visualization, and model comparison notebooks.
- Added GitHub Actions smoke test, Dockerfile, Makefile, pre-commit config, and `docs/APPROACH.md`.

## v3.0 — Stacked Ensemble
- **5-model stacked ensemble** (LightGBM + XGBoost + CatBoost + HGBR + ExtraTrees) with a Ridge meta-learner over out-of-fold predictions.
- Competition leaderboard accuracy: **97.85**.

## v2.0 — Single GBM + Feature Engineering
- Geohash×time target encodings, denoised Day 48 profile, cyclical time encodings, LightGBM 3-seed × 5-fold ensemble in `log1p` space (~90 accuracy).

## v1.0 — Baseline
- Persistence baseline copying reference-day same-slot demand (~80 accuracy).
