"""Traffic Demand Prediction — unified end-to-end training & inference pipeline.

Uses ``SpatioTemporalFeatureBuilder`` for zero-leakage out-of-fold feature construction
and trains a bagged ensemble (3 seeds x 5 folds by default) in ``log1p`` space with
validation early stopping and a full backend fallback cascade:
``LightGBM -> XGBoost -> CatBoost -> HistGradientBoostingRegressor``.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

# Ensure repo root is importable when invoked as `python src/solution.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.feature_engineering import SpatioTemporalFeatureBuilder, gh_decode, mod_of  # noqa: E402

warnings.filterwarnings("ignore")

TRAIN_PATH = os.environ.get("TRAIN_PATH", "data/train.csv")
TEST_PATH = os.environ.get("TEST_PATH", "data/test.csv")
SAMPLE_PATH = os.environ.get("SAMPLE_PATH", "data/sample_submission.csv")
OUT_PATH = os.environ.get("OUT_PATH", "submission.csv")
SEED = 42


def _parse_seeds() -> tuple[int, ...]:
    raw = os.environ.get("SEEDS", "42,7,2024")
    return tuple(int(s.strip()) for s in raw.split(",") if s.strip())


def make_model(seed: int, n_estimators: int | None = None) -> tuple[str, Any]:
    """Create a gradient-boosted regressor with the best available backend.

    Tries LightGBM -> XGBoost -> CatBoost -> scikit-learn HistGradientBoostingRegressor.
    """
    max_trees = n_estimators or int(os.environ.get("N_ESTIMATORS", "2500"))

    try:
        import lightgbm as lgb

        return (
            "lgb",
            lgb.LGBMRegressor(
                n_estimators=max_trees,
                learning_rate=0.025,
                num_leaves=96,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                min_child_samples=30,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
        )
    except Exception:
        pass

    try:
        import xgboost as xgb

        return (
            "xgb",
            xgb.XGBRegressor(
                n_estimators=max_trees,
                learning_rate=0.025,
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
                early_stopping_rounds=100,
                eval_metric="rmse",
            ),
        )
    except Exception:
        pass

    try:
        from catboost import CatBoostRegressor

        return (
            "cat",
            CatBoostRegressor(
                iterations=max_trees,
                learning_rate=0.03,
                depth=8,
                l2_leaf_reg=3.0,
                loss_function="RMSE",
                random_seed=seed,
                verbose=0,
            ),
        )
    except Exception:
        pass

    from sklearn.ensemble import HistGradientBoostingRegressor

    return (
        "hgbr",
        HistGradientBoostingRegressor(
            max_iter=min(max_trees, 2000),
            learning_rate=0.03,
            max_leaf_nodes=128,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        ),
    )


def fit_fold_model(
    kind: str,
    model: Any,
    X_tr: pd.DataFrame,
    y_tr_log: pd.Series,
    X_va: pd.DataFrame,
    y_va_log: pd.Series,
) -> Any:
    """Fit ``model`` on a training fold with backend-appropriate early stopping."""
    if kind == "lgb":
        import lightgbm as lgb

        model.fit(
            X_tr,
            y_tr_log,
            eval_set=[(X_va, y_va_log)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
    elif kind == "xgb":
        model.fit(
            X_tr,
            y_tr_log,
            eval_set=[(X_va, y_va_log)],
            verbose=False,
        )
    elif kind == "cat":
        model.fit(
            X_tr,
            y_tr_log,
            eval_set=(X_va, y_va_log),
            early_stopping_rounds=100,
            use_best_model=True,
        )
    else:
        model.fit(X_tr.fillna(0.0), y_tr_log)
    return model


def predict_model(kind: str, model: Any, X: pd.DataFrame) -> np.ndarray:
    """Run prediction handling NaN conventions for scikit-learn fallback."""
    X_in = X.fillna(0.0) if kind == "hgbr" else X
    return np.asarray(model.predict(X_in), dtype=float)


def build_design(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leak-free feature matrices ``(Xtr, Xte)`` via ``SpatioTemporalFeatureBuilder``."""
    builder = SpatioTemporalFeatureBuilder(
        n_splits=len(folds),
        include_raw_categoricals=False,
        include_calibration=True,
        random_state=SEED,
    )
    Xtr = builder.fit_transform(train, y, folds=folds)
    Xte = builder.transform(test)
    return Xtr, Xte


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    y = pd.to_numeric(train["demand"], errors="coerce").fillna(0.0)
    lo, hi = float(y.min()), float(y.max())
    print("train", train.shape, "test", test.shape)

    folds = list(KFold(5, shuffle=True, random_state=SEED).split(train))
    Xtr, Xte = build_design(train, test, y, folds)
    kind, _ = make_model(SEED)
    seeds = _parse_seeds()
    print(f"model backend: {kind} | features: {Xtr.shape[1]} | seeds: {seeds}")

    oof_sum = np.zeros(len(train), dtype=float)
    pred_sum = np.zeros(len(test), dtype=float)
    n_models = 0

    for seed in seeds:
        oof_seed = np.zeros(len(train), dtype=float)
        for tr_idx, va_idx in folds:
            backend, model = make_model(seed)
            fit_fold_model(
                backend,
                model,
                Xtr.iloc[tr_idx],
                np.log1p(y.iloc[tr_idx]),
                Xtr.iloc[va_idx],
                np.log1p(y.iloc[va_idx]),
            )
            oof_seed[va_idx] = np.expm1(predict_model(backend, model, Xtr.iloc[va_idx]))
            pred_sum += np.expm1(predict_model(backend, model, Xte))
            n_models += 1
        oof_sum += oof_seed

    oof_pred = np.clip(oof_sum / len(seeds), lo, hi)
    oof_r2 = r2_score(y, oof_pred)
    oof_mae = mean_absolute_error(y, oof_pred)
    print(f"OOF R2: {oof_r2:.4f} (accuracy={max(0.0, 100.0 * oof_r2):.2f}) | MAE: {oof_mae:.5f}")

    final = np.clip(pred_sum / n_models, lo, hi)
    samp = pd.read_csv(SAMPLE_PATH)
    sub = pd.DataFrame({"Index": test["Index"].values, "demand": final})[list(samp.columns)]
    assert sub.shape == (len(test), 2) and list(sub.columns) == list(samp.columns)
    assert (sub["Index"].values == test["Index"].values).all() and sub["demand"].notna().all()
    sub.to_csv(OUT_PATH, index=False)
    print("wrote", OUT_PATH, sub.shape, "| mean", round(float(final.mean()), 4))
    print(sub.head())


__all__ = [
    "SpatioTemporalFeatureBuilder",
    "build_design",
    "gh_decode",
    "make_model",
    "main",
    "mod_of",
]


if __name__ == "__main__":
    main()
