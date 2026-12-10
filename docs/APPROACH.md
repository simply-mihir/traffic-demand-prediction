# Traffic Demand Prediction — Methodology & Engineering Architecture

## 1. Problem Formulation

Urban travel demand is observed across **1,249 geohash6 road-network cells** in **15-minute intervals** (`H:M`). Given historical observations spanning a full reference day (**Day 48**, `00:00–23:45`, 69,427 rows) plus the early morning of the next day (**Day 49**, `00:00–02:00`, 7,872 rows), the objective is to forecast normalized `demand` $\in [0, 1]$ across 41,778 held-out daytime location-time pairs on Day 49.

Competition evaluation metric:

$$\text{Accuracy} = \max\!\left(0,\; 100 \times R^2(y, \hat{y})\right)$$

Crucially, rows are **not independent i.i.d. tabular samples**: they form a coupled **spatio-temporal panel** where each cell exhibits a recurring diurnal rhythm modulated by roadway capacity (`RoadType`, `NumberofLanes`), local spatial diffusion from adjacent road segments, and day-over-day macro volume shifts.

---

## 2. Stateful, Zero-Leakage Feature Engineering (`src/feature_engineering.py`)

A common pitfall in tabular competition code is computing target encodings, group means, or pandas `.astype("category").cat.codes` separately on `train` and `test` scripts—causing silent integer-code shifts at inference time and subtle out-of-fold target leakage during training.

`SpatioTemporalFeatureBuilder(BaseEstimator, TransformerMixin)` eliminates both failure modes by separating **structural state** from **fold-isolated target state** across **42 features**:

1. **Spatial Hierarchy & Clustering**
   - Custom zero-dependency base-32 geocoder (`gh_decode`) maps each 6-character geohash to `(gh_lat, gh_lon)`.
   - Fitted deterministic vocabularies encode `gh_code`, `gh_pre4`, and `gh_pre5` consistently across batch and single-row inputs (mapping unseen cells safely to `-1`).
   - `KMeans(k=30)` fitted on unique cell coordinates assigns each cell (or any unseen coordinate pair via nearest centroid lookup) to `geo_cluster`.
2. **Cyclical Temporal Representation**
   - Extracts `mod` (minutes of day), `hour`, `minute`, `day`, `day_of_week = day % 7`, and dual-frequency Fourier terms (`mod_sin`, `mod_cos`, `hour_sin`, `hour_cos`) so `23:45` and `00:00` remain continuous.
3. **Out-of-Fold Multi-Granularity Target Encodings (`te_*`)**
   - Computes Bayesian-smoothed target expectations across 11 keys (`geohash`, `geohash|hour`, `geohash|mod`, `gh4`, `gh4|hour`, `gh5|hour`, `RoadType`, `Weather`, `geohash|RoadType`, `RoadType|hour`, `Weather|hour`):
     $$\hat{\mu}_k = \frac{n_k \bar{y}_k + m \bar{y}_{\text{global}}}{n_k + m}, \quad m = 10$$
   - During `fit_transform(X, y, folds)`, every target-derived feature (`te_*`, `recent_gh`, `d48_*`, `cal_factor`, `nb_demand`) on validation fold $v$ is estimated **exclusively** from `(X[tr], y[tr])`. A property test (`tests/test_features.py::test_strict_out_of_fold_zero_target_leakage`) verifies that perturbing `y[val]` by `+500.0` alters `X_oof[val]` by `0.0`.
4. **Denoised Reference Curve, Lags & Regime Calibration**
   - Rolling 5-slot centered smoothing of Day 48 cell profiles (`d48_smooth`) plus `±15m` / `±30m` temporal neighbours (`d48_prev`, `d48_next`, `d48_prev2`, `d48_next2`) and local slope (`d48_trend`).
   - Matched night-window (`00:00–02:00`) Bayesian shrinkage ratio (`cal_factor`, `cal_profile`) adjusts Day 48 curves for Day 49 macro volume shifts per `gh5` neighborhood.
5. **k-NN Spatial Spillover (`nb_demand`)**
   - Averages same-slot reference demand across each cell's `k=6` nearest Euclidean geohash neighbours, capturing traffic diffusion along connected arterial corridors.

---

## 3. Modeling, Uncertainty Quantification & Explainability

### 3.1 Bagged GBDTs & 5-Model Ridge Stacking
- **Single-model pipeline (`src/solution.py`):** Trains gradient-boosted trees in `log1p` target space (handling right-skewed demand near zero) with validation early stopping across `3 seeds × 5 folds` and an automatic backend fallback cascade (`LightGBM → XGBoost → CatBoost → HistGradientBoostingRegressor`). Achieves **`0.9654` 5-fold leak-free OOF $R^2$** and **`0.8009` temporal forward-holdout $R^2$**.
- **Headline stacked ensemble (`notebooks/02_stacked_ensemble.ipynb`):** Combines out-of-fold predictions from five structurally diverse model families (**CatBoost**, **ExtraTrees**, **HistGradientBoosting**, **LightGBM**, **XGBoost**) via a non-negative `Ridge(alpha=1.0, positive=True)` meta-learner, reaching **`97.85`** on the competition leaderboard.

### 3.2 Conformalized Quantile Regression (CQR)
Point forecasts alone are insufficient for traffic capacity planning. Following Romano et al. (2019), `src/diagnostics.py` trains lower and upper LightGBM quantile regressors ($\hat{q}_{0.10}, \hat{q}_{0.90}$) on Day 48 and calibrates them on a strictly future calibration window (`Day 49 00:00–01:00`) via nonconformity scores:

$$E_i = \max\!\left(\hat{q}_{0.10}(x_i) - y_i,\; y_i - \hat{q}_{0.90}(x_i)\right), \qquad \hat{Q}_{1-\alpha} = \text{Quantile}_{\lceil(n+1)(1-\alpha)\rceil / n}(E)$$

yielding finite-sample calibrated intervals $[\max(0, \hat{q}_{0.10}(x) - \hat{Q}_{1-\alpha}),\; \min(1, \hat{q}_{0.90}(x) + \hat{Q}_{1-\alpha})]$ guaranteed to bracket the point prediction. On the held-out future window (`Day 49 01:15–02:00`), CQR improves empirical coverage (PICP) from **`70.1%` (uncalibrated)** to **`83.8%`** (exceeding the `80.0%` nominal target).

### 3.3 Exact TreeSHAP Feature Attributions
`TrafficDemandPredictor` (`src/inference.py`) computes exact additive TreeSHAP contributions natively via LightGBM's C++ `pred_contrib=True` path in `~10 ms` overhead per query, surfacing both global feature drivers and per-request local explanations in the API and dashboard.

---

## 4. Spatial Statistics & Temporal Drift Diagnostics (`src/diagnostics.py`)

- **Global Moran's $I$ Spatial Autocorrelation:** Over the row-standardized `k=6` spatial weight matrix $W$, residuals from a temporal-only baseline exhibit severe geographic clustering ($I = 0.4302, z = 24.3, p = 0.005$). Incorporating geohash encodings, K-means clusters, and `nb_demand` spillover reduces residual Moran's $I$ to **$0.1320$ (`-69.3%` spatial clustering)**.
- **Temporal Regime-Shift Monitor (PSI & KS):** Compares matched `00:00–02:00` distributions between Day 48 and Day 49 using **Population Stability Index (PSI)** and two-sample **Kolmogorov-Smirnov** statistics (`ks_statistic`, `ks_pvalue`), surfacing distribution shifts alongside `/health` and `/diagnostics`.

---

## 5. Production Serving Architecture & Engineering Quality

- **Low-Latency Inference Engine (`src/inference.py`):** Replaces `pandas.Series.map(large_dict)` overhead with $O(1)$ Python dictionary lookups and adaptive single-thread LightGBM execution for small batches, delivering **`24.95 ms` p50 single-query latency**, **`0.383 ms/row` HTTP batch latency**, and **`~11,262 predictions/sec`** across the 1,249-cell city grid.
- **Typed FastAPI Microservice (`src/api.py`):** Pydantic v2 request/response schemas with base-32 geohash validation, `/health`, `/diagnostics`, `/predict`, `/predict/batch`, and `/locations/{geohash}/trajectory`.
- **Interactive Telemetry Console (`app/streamlit_app.py`):** Three-tab dark-slate spatial interface featuring 96-slot Plotly CQR ribbons, What-If roadway/weather scenario simulation, live local TreeSHAP bar charts, and a 1,249-cell 3D PyDeck `ColumnLayer` city surface.
- **Automated Verification (`tests/`, `.github/workflows/ci.yml`):** GitHub Actions runs `ruff check`, `ruff format --check`, `mypy`, 33 `pytest` tests (zero-leakage property tests, FastAPI `TestClient` contract, rate-limit and drift-monitor tests, and headless Streamlit `AppTest` UI interaction tests), 17 `node:test` console tests, an isolated synthetic end-to-end training check, and a small HTTP load test on every push.
