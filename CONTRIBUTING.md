# Contributing

Thanks for your interest in contributing!

## Quick start

```bash
git clone https://github.com/simply-mihir/traffic-demand-prediction.git
cd traffic-demand-prediction
pip install -e ".[boosting,app,api,dev]"
pre-commit install
make lint && make test
```

## Development workflow

1. **Fork** the repo and create a feature branch: `git checkout -b feat/my-improvement`
2. Place `train.csv`, `test.csv`, `sample_submission.csv` in `data/` (git-ignored and never modified by `make test` or `make clean`).
3. Make your changes in `src/`, `app/`, or `tests/`.
4. Run `make lint` (`ruff check`, `ruff format --check`, `mypy`).
5. Run `make test` (`pytest` unit/property/API/UI suite + isolated synthetic smoke test).
6. Commit, push, and open a **Pull Request**.

## Project modules

- `src/feature_engineering.py` — Stateful `SpatioTemporalFeatureBuilder` (`fit` / `transform` / `fit_transform`).
- `src/solution.py` — End-to-end bagged GBDT competition pipeline (`LightGBM -> XGBoost -> CatBoost -> HGBR`).
- `src/diagnostics.py` — Conformalized Quantile Regression (CQR), Moran's $I$, and PSI/KS drift checks.
- `src/inference.py` — Low-latency `TrafficDemandPredictor` + native TreeSHAP engine.
- `src/export_artifacts.py` — Trains production boosters and exports compact serving artifacts to `app/artifacts/`.
- `src/api.py` — FastAPI real-time & batch inference microservice.
- `app/streamlit_app.py` — Interactive Streamlit + PyDeck + Plotly telemetry dashboard.
- `tests/` — Modular `pytest` suite and CSV schema validator.
