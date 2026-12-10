<div align="center">

# Traffic Demand Prediction

### Spatio-temporal forecasting, conformal uncertainty & real-time ML serving on a 15-minute geohash grid

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-CQR%20%2B%20TreeSHAP-9ACD32)](https://lightgbm.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20microservice-009688?logo=fastapi&logoColor=white)](src/api.py)
[![Pytest](https://img.shields.io/badge/pytest-35%20passing-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Console tests](https://img.shields.io/badge/node%3Atest-17%20passing-5FA04E?logo=nodedotjs&logoColor=white)](tests/js/)
[![CI](https://github.com/simply-mihir/traffic-demand-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/simply-mihir/traffic-demand-prediction/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/Docker-Compose%20ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://traffic-demand-prediction-simply-mihir.streamlit.app/)
[![Console](https://img.shields.io/badge/Live_Console-GitHub_Pages-181717?logo=github&logoColor=white)](https://simply-mihir.github.io/traffic-demand-prediction/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*End-to-end urban travel-demand forecasting combining a 5-model stacked GBDT ensemble, finite-sample Conformalized Quantile Regression (80% CQR intervals), exact TreeSHAP attributions, Moran's I spatial diagnostics, a FastAPI microservice, and a 3D geospatial telemetry console.*

**[Live web console](https://simply-mihir.github.io/traffic-demand-prediction/)** · **[Streamlit dashboard](https://traffic-demand-prediction-simply-mihir.streamlit.app/)** · **[API docs](https://traffic-demand-api-15py.onrender.com/docs)** · **[Demo videos](#demo-videos)**

</div>

---

## Contents

- [At a Glance](#at-a-glance)
  - [What this project demonstrates](#what-this-project-demonstrates)
- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [Quickstart and Commands](#quickstart-and-commands)
- [Live Demos and Consoles](#live-demos-and-consoles)
  - [Demo Videos](#demo-videos)
  - [Corridor web console](#corridor-web-console)
  - [FastAPI Service and Benchmarks](#fastapi-service-and-benchmarks)
- [Geospatial Analysis](#geospatial-analysis)
- [Dataset](#dataset)
- [Methodology and Statistical Rigor](#methodology-and-statistical-rigor)
  - [Feature Engineering](#feature-engineering)
  - [Models, Uncertainty and Spatial Diagnostics](#models-uncertainty-and-spatial-diagnostics)
- [Results](#results)
  - [Feature ablation](#feature-ablation)
  - [Model comparison and stacking gain](#model-comparison-and-stacking-gain)
  - [Error analysis](#error-analysis)
- [Testing and CI](#testing-and-ci)
- [Deployment](#deployment)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Repository Structure](#repository-structure)
- [License](#license)

---

## At a Glance

| | |
|---|---|
| **Problem** | Forecast normalized traffic demand for 1,249 geohash cells on a 15-minute grid, with honest uncertainty and an explanation for every prediction |
| **Result** | `97.85` competition accuracy from a 5-model stacked ensemble; the production LightGBM scores `R² 0.965` in 5-fold CV and `R² 0.80` on a strict forward holdout (see [Limitations](#limitations-and-next-steps)) |
| **Uncertainty** | Conformal 80% intervals with `83.8%` measured forward coverage (raw quantiles gave `70.1%`) |
| **Explainability** | Exact TreeSHAP drivers for every prediction, shown in both front ends |
| **Serving** | Typed FastAPI service, about `36 ms` per scored cell with SHAP in process (`47 ms` over HTTP), `0.363 ms/row` in batch, live drift monitor |
| **Front ends** | A static JavaScript console on GitHub Pages and a Streamlit dashboard with a 3D city map |
| **Quality** | 52 automated tests (35 `pytest`, 17 `node:test`), `ruff`, `mypy`, CI on every push, an HTTP load test in CI |
| **Delivery** | GitHub Actions to GitHub Pages and Render, Docker, `make` targets for every workflow |

### What this project demonstrates

| Area | Evidence in this repo |
|---|---|
| Machine learning | Leak-free out-of-fold feature engineering, gradient boosting and stacking, conformal prediction, SHAP, ablations, honest validation |
| Statistics | Moran's $I$ spatial autocorrelation, PSI and Kolmogorov-Smirnov drift tests, calibration and coverage analysis |
| ML engineering | One feature code path for training and serving, versioned artifacts, typed REST API, latency and load benchmarks, serving-time monitoring |
| Software engineering | Typed Python, unit and contract tests, a dependency-free JavaScript test suite, pre-commit hooks, small focused modules |
| Product and UX | Two interfaces for different audiences, skeleton loaders, legends, a what-if simulator, light and dark themes, graceful handling of cold starts |
| DevOps | Docker, CI/CD with path-filtered deploys, free-tier cost control on Render, status light and retry logic in the client |

---

## Overview

This project solves an urban **spatio-temporal travel-demand forecasting** challenge: given historical traffic demand aggregated across **1,249 geohash6 road-network cells** over **15-minute buckets**, forecast normalized `demand` in `[0, 1]` for future periods and serve calibrated, explainable predictions in real time.

Key engineering and data-science pillars:

- **Zero-leakage stateful feature pipeline (`SpatioTemporalFeatureBuilder`)** — scikit-learn `BaseEstimator` / `TransformerMixin` computing strictly out-of-fold Bayesian target encodings, denoised reference-day profiles, night-window regime calibration, K-means geo-clusters (`k=30`), and `k=6` spatial neighbour spillover with zero train-serve skew between batch training and single-row API inference.
- **5-model stacked ensemble (`97.85` competition accuracy)** — LightGBM + XGBoost + CatBoost + HistGradientBoosting + ExtraTrees combined via a non-negative Ridge meta-learner.
- **Calibrated uncertainty & spatial statistics** — **Conformalized Quantile Regression (CQR)** lifts temporal holdout interval coverage from `70.1%` (raw quantiles) to **`83.8%`** (80% nominal target), while spatial features reduce **Global Moran's $I$** residual autocorrelation by **`69.3%`** (`0.4302` → `0.1320`).
- **Production serving & observability** — Typed **FastAPI** microservice (`~11,811 predictions/sec` vectorized CPU throughput, `0.363 ms/row` HTTP batch latency), **PSI / Kolmogorov-Smirnov** drift monitoring, and a live **Streamlit + PyDeck + Plotly** console.

> **Competition evaluation metric:** `accuracy = max(0, 100 × R²(actual, predicted))`

<div align="center">
<img src="assets/pipeline.svg" alt="Solution pipeline" width="100%"/>
</div>

---

## Project Architecture

Training runs offline and writes small, privacy-safe artifacts; everything the user sees is served from those artifacts by one FastAPI service.

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: train and export"]
        D[("data/train.csv<br/>77,299 rows")] --> FB["SpatioTemporalFeatureBuilder<br/>42 features, zero leakage"]
        FB --> M["LightGBM point + q10 / q90<br/>CQR calibration"]
        M --> X["TreeSHAP + diagnostics<br/>Moran's I, PSI / KS"]
        X --> A[("app/artifacts/<br/>boosters, encoders, JSON")]
        D --> R[("serving_reference.json<br/>drift baseline")]
    end
    subgraph SERVE["Serving"]
        A --> P["TrafficDemandPredictor<br/>src/inference.py"]
        R --> MON["RequestMonitor<br/>PSI on live traffic"]
        P --> API["FastAPI<br/>src/api.py"]
        MON --> API
    end
    API -->|"/predict, /city/snapshot,<br/>/diagnostics, /monitoring/drift"| WEB["Corridor web console<br/>GitHub Pages"]
    A --> ST["Streamlit dashboard<br/>PyDeck + Plotly"]
    API -.->|"cross links"| ST
```

| Layer | Where | Responsibility |
|---|---|---|
| Features | `src/feature_engineering.py` | Out-of-fold target encodings, geo clusters, neighbour spillover; identical code path for batch training and single-row serving |
| Models | `src/solution.py`, `src/export_artifacts.py` | Bagged GBDT, 5-model stack, LightGBM quantiles with conformal calibration |
| Diagnostics | `src/diagnostics.py`, `src/monitoring.py` | Moran's $I$, PSI / KS drift offline, and PSI on live requests |
| Inference | `src/inference.py`, `src/api.py` | Low-latency predictor, exact TreeSHAP, typed REST endpoints |
| Front ends | `web/`, `app/streamlit_app.py` | Corridor console (vanilla JS, static) and Streamlit dashboard |
| Delivery | `.github/workflows/`, `render.yaml` | CI, GitHub Pages for the console, Render for the API |

Request path for the console: the browser on GitHub Pages calls the Render-hosted API, which scores cells with the loaded boosters and returns the forecast, interval and SHAP drivers as JSON. The status light in the console shows whether that API is awake.

---

## Quickstart and Commands

```bash
# 1. Clone & install with ML, API, dashboard, and dev extras
git clone https://github.com/simply-mihir/traffic-demand-prediction.git
cd traffic-demand-prediction
pip install -e ".[boosting,app,api,dev]"

# 2. Launch the live Streamlit telemetry console (uses pre-built app/artifacts/)
make app

# 3. Launch the FastAPI inference microservice (:8000/docs for OpenAPI UI)
make api

# 4. Run lint, static type checking, the pytest suite and the console (node) tests
#    (needs Python 3.10+ and Node 18+; the console tests install no npm packages)
make lint && make test
```

| Command | What it does |
|---------|-------------|
| `make train` | Run bagged multi-seed GBDT pipeline on `data/*.csv` → `submission.csv` |
| `make artifacts` | Train point + quantile models, run CQR/Moran/PSI diagnostics → `app/artifacts/` |
| `make ensemble` | Execute the 5-model Ridge stacked-ensemble notebook |
| `make app` | Start the interactive Streamlit + PyDeck + TreeSHAP dashboard (`:8501`) |
| `make api` | Start the FastAPI real-time & batch inference server (`:8000`) |
| `make benchmark` | Run `p50 / p95 / p99` CPU latency & throughput benchmark |
| `make test` | Run `pytest` (features, diagnostics, FastAPI, drift monitor, headless UI), the synthetic smoke test and the console `node:test` suite |
| `make test-js` | Console tests only: pure-function unit tests and page wiring checks (needs Node 18+, no npm packages) |
| `make loadtest` | Concurrent HTTP load test against a running server (`URL=`, `USERS=`, `REQUESTS=`) |
| `make reference` | Rebuild the serving-time drift reference profile after retraining |
| `make lint` | Enforce `ruff check`, `ruff format --check`, and `mypy` |
| `docker compose up --build` | Run containerized FastAPI (`:8000`) + Streamlit (`:8501`) services |

---

## Live Demos and Consoles

| Interface | Link | Notes |
|---|---|---|
| Corridor web console | [https://simply-mihir.github.io/traffic-demand-prediction/](https://simply-mihir.github.io/traffic-demand-prediction/) | Static front end on GitHub Pages, calls the hosted API |
| Streamlit dashboard | [Streamlit Cloud](https://traffic-demand-prediction-simply-mihir.streamlit.app/) | Runs the models in process |
| REST API | [https://traffic-demand-api-15py.onrender.com/docs](https://traffic-demand-api-15py.onrender.com/docs) | Interactive OpenAPI docs; the free instance may need up to a minute to wake |

### Demo Videos

**Corridor web console** — pick a cell, scrub the day, change weather, then simulate a road upgrade and watch every cell, the flow and the forecast re-score.

<div align="center">
<img src="assets/demo-console.gif" alt="Corridor web console demo: map, search, time scrubbing, weather, road simulation, charts and theme toggle" width="100%"/>
</div>

[Watch the full-quality video](assets/demo-console.webm)

**Streamlit dashboard** — what-if simulator with SHAP drivers, the city-wide 3D demand surface, and the model reliability tab.

<div align="center">
<img src="assets/demo-dashboard.gif" alt="Streamlit dashboard demo: cell forecaster, what-if road and weather override, 3D city grid and reliability tab" width="100%"/>
</div>

[Watch the full-quality video](assets/demo-dashboard.webm)

Streamlit dashboard tabs:

1. **Cell Forecaster & What-If Simulator** — 96-slot (15-min) Plotly forecast trajectory with 80% CQR uncertainty ribbon, roadway upgrade/weather override delta comparison, and live local **TreeSHAP** attribution chart.
2. **City-Wide 3D Demand Grid** — Interactive **PyDeck** `ColumnLayer` scoring all **1,249 geohashes** simultaneously for any timestamp and weather scenario, paired with bottleneck corridor rankings.
3. **Model Reliability** — Forward-holdout vs 5-fold R², raw vs CQR-calibrated coverage, Moran's $I$ residual clustering reduction, and Day 48 → Day 49 PSI/KS regime-shift telemetry in one table.

### Corridor web console

A second front end, **Corridor**, runs on live model data from the FastAPI service: a demand-flow bento (toggle road types in and out of the city total), a clickable map of all cells, a 24 hour forecast with the 80% interval, a congestion gauge, TreeSHAP drivers, and model reliability. It has light and dark themes and links to the Streamlit dashboard, which links back.

```bash
make api                      # serves the console at http://127.0.0.1:8000/console/
make app                      # Streamlit dashboard at http://localhost:8501
```

The console is also published to GitHub Pages at <https://simply-mihir.github.io/traffic-demand-prediction/>. Pages is static, so it needs a hosted API: set `window.CORRIDOR_API` in `web/config.js` (or open the page with `?api=https://your-api-host`) and set `CORS_ORIGINS` on the API if you use a different origin.

The Pages site calls a hosted copy of the API. `render.yaml` deploys it to Render (see `deploy/render/README.md`); set its URL in `web/config.js`. The free instance sleeps after about 15 idle minutes, so the first request can take up to a minute; the console shows an API status light at the top (green online, amber connecting, red inactive) and retries on its own.

Cross-links pick sensible defaults: the Streamlit app links to the local console when it runs on `localhost` and to the public GitHub Pages console otherwise, and the console links to the hosted Streamlit dashboard. Override with `WEB_CONSOLE_URL` on the Streamlit app and `STREAMLIT_URL` on the API service.

*(Privacy-safe serving: `app/artifacts/` stores only fitted encoders, compressed trees, and aggregated location metadata — zero raw competition rows are exposed.)*

### FastAPI Service and Benchmarks

Launch locally via `make api` (`uvicorn src.api:app --port 8000`) or `docker compose up --build`. Interactive docs are at `/docs`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET, HEAD | Liveness check and model version |
| `/predict` | POST | One cell and time slot: demand, 80% interval, congestion tier, optional TreeSHAP drivers |
| `/predict/batch` | POST | Up to 500 rows in one call, vectorized |
| `/locations/{geohash}/trajectory` | GET | The full 96-slot day for one cell, with interval band |
| `/city/snapshot` | GET | All 1,249 cells for one slot and scenario, with optional `road_override` what-if |
| `/diagnostics` | GET | Validation, calibration, Moran's $I$ and drift figures from training |
| `/monitoring/drift` | GET | PSI of recent live requests against the training distribution |
| `/config` | GET | Cross-link settings for the front ends |

Example request:


```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"geohash":"qp02zt","hour":8,"minute":30,"road_type":"Highway","lanes":5,"weather":"Rainy","temperature":18.0}'
```

Measured warm CPU performance (`python src/benchmark.py`):

| Workload | p50 (ms) | p95 (ms) | p99 (ms) | Throughput / Notes |
|---|---:|---:|---:|---|
| Single query (point + 80% CQR interval) | `24.50` | `33.56` | `35.63` | Point + `q10`/`q90` + CQR calibration |
| Single query (+ exact TreeSHAP drivers) | `36.05` | `40.32` | `41.34` | Top-8 exact additive SHAP attributions |
| 24-hour trajectory (`96 × 15m` slots) | `49.91` | `54.79` | `58.41` | Full daily profile + uncertainty band |
| Full city grid (`1,249` geohash cells) | `105.75` | `130.50` | `134.29` | **`~11,811 predictions/sec`** |
| FastAPI `POST /predict/batch` (250 rows) | `90.81` | `100.28` | `116.56` | **`0.363 ms/row`** end-to-end HTTP |

#### Rate Limiting

The API has no login, so each client address gets a token bucket (`src/ratelimit.py`): a burst of 100 tokens refilled at 240 per minute. Calls cost 1 token, `/city/snapshot` costs 2 and `/predict/batch` costs 10, and batches are capped at 500 rows. Over the limit the API answers `429` with a `Retry-After` header and CORS headers, and the console backs off and retries on its own. `/health`, `/config`, `/docs` and the static console are exempt. Tune with `RATE_LIMIT_PER_MIN` and `RATE_LIMIT_BURST`; `RATE_LIMIT_PER_MIN=0` turns it off (use that for load tests). The state is in memory and keyed by a short hash of the address, so nothing identifying is stored.

#### Concurrent HTTP Load Test

`src/loadtest.py` drives a running server with several simulated users over real HTTP (60% `/predict` with TreeSHAP, 30% `/city/snapshot`, 10% `/health`; standard library only). Local run on a laptop, one Uvicorn worker, 0 errors in every run:

| Users | Requests | Throughput | `/predict` p50 / p95 (ms) | `/city/snapshot` p50 / p95 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 150 | `17.7` req/s | `47` / `55` | `119` / `154` |
| 10 | 400 | `24.2` req/s | `499` / `712` | `76` / `914` |
| 30 | 600 | `35.6` req/s | `1045` / `1501` | `416` / `933` |

These runs used `RATE_LIMIT_PER_MIN=0`, because a load test from one address would otherwise hit the rate limit below. Scoring is CPU bound, so latency grows with concurrency while throughput saturates on one core; a single idle request stays near 50 ms. The free Render instance has a fraction of a CPU, so expect slower numbers there. CI runs a small version of this test with a p95 budget.

#### Serving-Time Drift Monitoring

`diagnostics.json` already reports drift between two training days. `src/monitoring.py` adds the production side: a bounded in-memory window of the last 2,000 requests (hour, temperature, weather, road type and the predicted demand; no geohash, IP or user data, nothing written to disk) is compared with a reference profile built from the training data (`make reference`, `app/artifacts/serving_reference.json`, 1 KB) using the Population Stability Index. The endpoint returns a PSI and a `stable` / `moderate_shift` / `significant_regime_shift` status per feature once at least 50 requests are in the window. Shifted inputs, such as a heat wave or an all-snow day, are flagged in the unit tests. Because the window resets when the free instance sleeps, treat it as a live indicator, not a long-term record.

---

## Geospatial Analysis

<div align="center">
<img src="assets/demand_hotspot_map.png" alt="Demand hotspot map" width="60%"/>
</div>

<p align="center"><i>Demand hotspot map — brighter = higher average demand. Spatial clustering motivates geohash hierarchy and k-NN spillover features.</i></p>

<div align="center">
<img src="assets/demand_by_hour.png" alt="Demand by hour" width="90%"/>
</div>

<p align="center"><i>Spatial evolution of demand across the day — persistent corridors intensify from night into morning rush hour.</i></p>

---

## Dataset

| File | Rows × Cols | Description |
|------|-------------|-------------|
| `train.csv` | 77,299 × 11 | Historical demand (Day 48 full + Day 49 `00:00–02:00`) |
| `test.csv`  | 41,778 × 10 | Future daytime records to forecast (Day 49 continuation) |
| `sample_submission.csv` | 5 × 2 | Submission schema (`Index`, `demand`) |

| Column | Meaning |
|--------|---------|
| `Index` | Unique row identifier |
| `geohash` | 6-char base-32 geocoded cell (decodes to lat/lon; spatial adjacency preserved) |
| `day` | Sequential day index |
| `timestamp` | Time of day (`H:M`) on a 15-minute grid |
| `RoadType`, `NumberofLanes`, `LargeVehicles`, `Landmarks` | Roadway infrastructure context |
| `Temperature`, `Weather` | Environmental context |
| `demand` | **Target** — normalized traffic demand in `[0, 1]` |

---

## Methodology and Statistical Rigor

### Feature Engineering
`SpatioTemporalFeatureBuilder` (`src/feature_engineering.py`) constructs **42 features** across five groups with strict fold isolation during `fit_transform` (verified by property tests in `tests/test_features.py`):

- **Spatial** — Custom base-32 geohash decoder (`gh_lat`, `gh_lon`), hierarchical prefixes (`gh_pre4`, `gh_pre5`), fitted integer vocabularies, and **K-means geo-clusters (`k=30`)**.
- **Temporal** — Minutes-of-day (`mod`), `hour`, `minute`, **cyclical sin/cos** encodings (`mod_sin/cos`, `hour_sin/cos`), `day`, and `day_of_week`.
- **Demand profiles & encodings** — Out-of-fold **Bayesian-smoothed target encodings** across 11 composite keys (`geohash`, `geohash×hour`, `geohash×mod`, `gh4×hour`, `gh5×hour`, `geohash×RoadType`, `RoadType×hour`, `Weather×hour`, …), denoised reference-day profile (`d48_smooth`) + `±15m / ±30m` lags & local slope (`d48_trend`), recent geohash level (`recent_gh`), and night-window **day regime calibration** (`cal_factor`, `cal_profile`).
- **Spatial spillover** — Mean same-slot demand across each cell's **`k=6` nearest geohash neighbours** (`nb_demand`).
- **Roadway & weather context** — `RoadType`, `NumberofLanes`, `LargeVehicles`, `Landmarks`, `Weather`, `Temperature`.

<div align="center">
<img src="assets/feature_importance.svg" alt="Feature importances" width="80%"/>
</div>

<p align="center"><i>Generated from the production model's global TreeSHAP values (python src/make_importance_figure.py), the same numbers the dashboard shows.</i></p>

### Models, Uncertainty and Spatial Diagnostics
- **Single-command GBDT pipeline** (`src/solution.py`) — Bagged 3-seed × 5-fold ensemble in `log1p` space with validation early stopping and automatic backend cascade (`LightGBM → XGBoost → CatBoost → HistGradientBoosting`).
- **5-model stacked ensemble (`notebooks/02_stacked_ensemble.ipynb`)** — Out-of-fold predictions from LightGBM, XGBoost, CatBoost, HistGradientBoosting, and ExtraTrees blended by a non-negative Ridge meta-learner (**`97.85`** competition accuracy).
- **Conformalized Quantile Regression (`ConformalQuantileCalibrator`)** — Calibrates LightGBM `α=0.10` and `α=0.90` quantile regressors on a temporal forward calibration split (`Day 49 00:00–01:00`), achieving **`83.8%` empirical holdout coverage** (`Day 49 01:15–02:00`) vs `70.1%` uncalibrated.
- **Spatial residual & drift verification** — Global **Moran's $I$** over the `k=6` spatial graph drops from `0.4302` (`z=28.3`) on a non-spatial temporal baseline to `0.1320` (**`-69.3%`** spatial error clustering). Matched night-window **PSI** and **two-sample KS** tests monitor Day 48 → Day 49 regime shifts.

---

## Results

> **How to read these numbers.** The forward-holdout, 5-fold, coverage, Moran's $I$ and drift figures come from `app/artifacts/diagnostics.json`; re-running `make artifacts` from scratch reproduced every one of them exactly, and the persistence baseline is reproduced by `src/baseline.py`. The stacked-ensemble block in that file is a recorded constant from notebook 02, whose saved output shows the same per-model and stack out-of-fold scores. The charts further down (ablation, model comparison, correlation and error analysis) are saved outputs of the notebooks in `notebooks/`, not regenerated on every commit; the ablation and model-comparison charts match the outputs saved in those notebooks value for value. The feature-importance chart is generated from `diagnostics.json` by `src/make_importance_figure.py`. The `97.85` leaderboard score uses hidden labels and cannot be reproduced from this repository.

<div align="center">
<img src="assets/results.svg" alt="Results by approach" width="90%"/>
</div>

| Approach | Validation / Metric | Score |
|----------|---------------------|:-----:|
| Persistence baseline (`src/baseline.py`) | Copy the same slot from Day 48, forward holdout (`Day 49 01:15–02:00`) | `R² = 0.6326` (`63.26`) |
| Production LightGBM + CQR (`src/export_artifacts.py`) | Temporal forward holdout (`Day 48 → Day 49`) | `R² = 0.8009` (`MAE = 0.0347`) |
| Production LightGBM (`src/solution.py`) | 5-fold out-of-fold (random folds) | `R² = 0.9654` (`96.54`) |
| **5-Model Ridge Stacked Ensemble** (`02_stacked_ensemble.ipynb`) | **Competition Leaderboard (`100 × R²`)** | **97.85** |

### Feature ablation

<div align="center">
<img src="assets/ablation.png" alt="Ablation study" width="80%"/>
</div>

<p align="center"><i>Notebook 05: HistGradientBoosting on cumulative feature groups with random 5-fold CV. It uses 15 of the 42 features, so its final 94.7 sits below the production 96.5 by design. The geohash code and context attributes give the largest gains; target encodings add a further 0.09 R² in total (0.853 to 0.947) and cyclical time adds nothing on its own.</i></p>

### Model comparison and stacking gain

<div align="center">
<img src="assets/model_comparison.png" alt="Model comparison" width="80%"/>
</div>

<div align="center">
<img src="assets/model_correlation.png" alt="Prediction correlation" width="55%"/>
</div>

<p align="center"><i>Notebook 07, random 5-fold out-of-fold scores (100 × R²). The five model families are 0.997 to 1.000 correlated, so they make nearly the same errors and stacking adds little: 97.08 for the stack against 97.04 for the best single model (CatBoost), a gain of 0.04 points.</i></p>

### Error analysis

<div align="center">
<img src="assets/error_by_hour.png" alt="Error by hour" width="80%"/>
</div>

<p align="center"><i>Notebook 04 deliberately uses a simple baseline (HistGradientBoosting on 9 basic features, out-of-fold R² 0.752, MAE 0.0468) to show where error concentrates by hour. It is not the production model, whose out-of-fold MAE is 0.0178.</i></p>

See [docs/APPROACH.md](docs/APPROACH.md) for the complete mathematical write-up, conformal calibration details, Moran's $I$ formulation, and MLOps drift analysis.

---

## Testing and CI

| Suite | Count | What it checks |
|---|---:|---|
| `pytest` | 35 | Zero-leakage features and train-serve parity, CQR coverage, Moran's $I$ and PSI maths, API contract and validation, serving drift monitor, rate limiting and batch cap, headless Streamlit what-if |
| `node:test` (`tests/js/`) | 17 | Console logic (colour scale, congestion tiers, quantiles, shareable links, impact maths) and page wiring (ids exist and are unique, scripts load in order) |
| Synthetic smoke test | 1 | Trains end to end on generated data and validates the submission file |
| HTTP load test | CI gate | Starts the API and checks error rate and a p95 budget |

GitHub Actions runs `ruff`, `ruff format --check`, `mypy` and all of the above on every push. A separate workflow deploys the console to GitHub Pages when `web/` changes, and another redeploys the Render API only when backend paths change.

---

## Deployment

| Piece | Host | Notes |
|---|---|---|
| Corridor console | GitHub Pages | Static; set `window.CORRIDOR_API` in `web/config.js` |
| FastAPI service | Render free plan (Docker) | `render.yaml`, health check on `/health`; sleeps after about 15 idle minutes, the console shows a status light and retries |
| Streamlit dashboard | Streamlit Cloud | Reads the same `app/artifacts/` |
| Local | `make api`, `make app`, `docker compose up` | Console served by the API at `/console/` |

See [deploy/render/README.md](deploy/render/README.md) for the Render steps.

| Setting | Where | Purpose |
|---|---|---|
| `CORS_ORIGINS` | API | Extra origins allowed to call the API |
| `RATE_LIMIT_PER_MIN`, `RATE_LIMIT_BURST` | API | Per-client rate limit (default 240 per minute, burst 100; `0` disables) |
| `STREAMLIT_URL` | API | Where the console links the Streamlit dashboard |
| `WEB_CONSOLE_URL` | Streamlit app | Where the dashboard links the console |
| `window.CORRIDOR_API` | `web/config.js` | API the static console calls (or open with `?api=`) |

---

## Limitations and Next Steps

- **Three different scores, three different tests.** The `97.85` is the competition leaderboard score on the hidden Day 49 `02:15–13:45` labels, so it cannot be reproduced from this repo. The reproducible numbers are the 5-fold out-of-fold R² of `0.965`, which uses random folds and so lets the model see neighbouring time slots (optimistic), and the forward-holdout R² of `0.80` on a 45 minute window (`Day 49 01:15–02:00`, 3,061 rows), which is time-honest but narrow and noisy. Read `0.80` as a conservative check, not as a forecast of the leaderboard, and do not compare the three directly.
- **Two days of history.** The data covers Day 48 and the first hours of Day 49, so weekly seasonality and holidays are not learned.
- **Regime shift.** Night demand rose `1.56×` from Day 48 to Day 49 (PSI `0.105`, moderate). The night-window calibration helps but is estimated from about two hours.
- **Interval coverage.** CQR reaches `83.8%` against an 80% target on one forward window; it is a finite-sample check, not a guarantee for every cell.
- **Free-tier serving.** One slow CPU and cold starts; the load test shows latency growing under concurrency.
- **Ideas.** Add more days of history, weekly features, per-cluster conformal calibration, and persistent drift logging.

---

## Repository Structure

```text
traffic-demand-prediction/
├── README.md
├── LICENSE
├── pyproject.toml                  # Installable package + ruff / mypy / pytest config
├── requirements.txt                # Cloud deployment dependencies
├── Makefile                        # Developer workflow automation
├── Dockerfile                      # Production Python 3.11 + OpenMP container
├── docker-compose.yml              # Multi-service FastAPI (:8000) + Streamlit (:8501)
├── CHANGELOG.md                    # Release history (v0.1 → v5.0)
├── CONTRIBUTING.md                 # Contribution & testing guide
├── .pre-commit-config.yaml         # Automated formatting & large-file guard
├── .github/
│   ├── workflows/ci.yml            # ruff + mypy + pytest + node tests + smoke + load test
│   ├── workflows/pages.yml         # Publishes web/ to GitHub Pages
│   ├── workflows/render-deploy.yml # Redeploys the Render API on backend changes
│   └── ISSUE_TEMPLATE/
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py      # Stateful leak-free SpatioTemporalFeatureBuilder (42 features)
│   ├── solution.py                 # Multi-backend bagged GBDT training pipeline
│   ├── diagnostics.py              # Conformal Quantile Regression, Moran's I, PSI/KS drift
│   ├── inference.py                # Low-latency TrafficDemandPredictor + TreeSHAP engine
│   ├── export_artifacts.py         # Artifact trainer & diagnostics exporter
│   ├── api.py                      # Typed FastAPI REST microservice
│   ├── benchmark.py                # p50/p95/p99 latency & throughput benchmark
│   ├── baseline.py                 # Persistence baseline for the forward holdout
│   ├── make_importance_figure.py   # Draws assets/feature_importance.svg from TreeSHAP values
│   ├── loadtest.py                 # Concurrent HTTP load test (stdlib only)
│   ├── monitoring.py               # Serving-time PSI drift monitor
│   ├── ratelimit.py                # Per-client token-bucket rate limiter
│   └── build_reference.py          # Builds app/artifacts/serving_reference.json
├── web/                            # Corridor console: index.html, app.js, lib.js, styles.css, config.js
├── deploy/render/                  # Render Dockerfile and deployment notes
├── render.yaml                     # Render blueprint for the API
├── app/
│   ├── streamlit_app.py            # Live ML + 3D PyDeck + Plotly + TreeSHAP telemetry console
│   ├── artifacts/                  # Privacy-safe compressed boosters, encoders & diagnostics
│   └── .streamlit/config.toml
├── tests/
│   ├── test_features.py            # Zero-leakage, vocabulary stability & single-row parity tests
│   ├── test_diagnostics.py         # Conformal CQR coverage, Moran's I & PSI tests
│   ├── test_api.py                 # FastAPI TestClient contract & 422 validation tests
│   ├── test_streamlit_app.py       # Headless Streamlit AppTest What-If interaction test
│   ├── test_monitoring.py          # PSI maths, bounded window, drift flags, API endpoint
│   ├── conftest.py                 # Resets the rate limiter between tests
│   ├── test_baseline.py            # Persistence baseline maths
│   ├── test_importance_figure.py   # Importance chart matches diagnostics.json
│   ├── test_ratelimit.py           # Token bucket, 429 + Retry-After, batch cap
│   ├── js/                         # Console tests (node:test): lib.test.js, structure.test.js
│   ├── make_synth_and_check.py     # Isolated end-to-end synthetic training smoke test
│   └── validate_data.py            # Input CSV schema validator
├── notebooks/                      # 01_eda through 07_model_comparison Jupyter notebooks
├── docs/
│   └── APPROACH.md                 # Deep-dive methodology & engineering architecture
└── assets/                         # Diagrams, analysis figures and demo GIFs / videos
```

---

## License

Released under the [MIT License](LICENSE).
