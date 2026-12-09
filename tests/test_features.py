"""Unit and property tests for SpatioTemporalFeatureBuilder and geohash utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.feature_engineering import SpatioTemporalFeatureBuilder, gh_decode, mod_of


def _make_toy_dataset(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    geos = ["qp02zt", "qp02zv", "qp02zw", "qp08bj", "qp08gt", "qp08gy"]
    rows = []
    for i in range(n):
        day = 48 if i < int(n * 0.8) else 49
        slot = int(rng.integers(0, 96 if day == 48 else 9))
        road = str(rng.choice(["Highway", "Residential", "Street"]))
        base = 0.55 if road == "Highway" else 0.22 if road == "Street" else 0.06
        rows.append(
            {
                "Index": i,
                "geohash": str(rng.choice(geos)),
                "day": day,
                "timestamp": f"{slot // 4}:{(slot % 4) * 15}",
                "RoadType": road,
                "NumberofLanes": int(rng.integers(1, 6)),
                "LargeVehicles": str(rng.choice(["Allowed", "Not Allowed"])),
                "Landmarks": str(rng.choice(["Yes", "No"])),
                "Temperature": float(rng.normal(24.0, 4.0)),
                "Weather": str(rng.choice(["Sunny", "Rainy", "Foggy", "Snowy"])),
                "demand": float(np.clip(base + rng.normal(0.0, 0.03), 0.0, 1.0)),
            }
        )
    return pd.DataFrame(rows)


def test_geohash_decoder_and_mod_of() -> None:
    lat1, lon1 = gh_decode("qp02zt")
    lat2, lon2 = gh_decode("qp02zv")
    assert -90.0 <= lat1 <= 90.0 and -180.0 <= lon1 <= 180.0
    # Adjacent 6-char geohashes share prefix qp02z and lie within ~0.03 deg
    assert abs(lat1 - lat2) < 0.05 and abs(lon1 - lon2) < 0.05

    bad_lat, bad_lon = gh_decode("")
    assert np.isnan(bad_lat) and np.isnan(bad_lon)
    assert mod_of("0:0") == 0
    assert mod_of("8:45") == 525
    assert mod_of("23:15") == 1395


def test_categorical_vocabulary_consistency_across_subsets() -> None:
    df = _make_toy_dataset()
    y = df["demand"]
    fb = SpatioTemporalFeatureBuilder(n_clusters=4, n_neighbors=3)
    X_train = fb.fit_transform(df, y)

    # Subset containing ONLY "Street" rows: old `.astype('category').cat.codes`
    # shifted "Street" to code 0; stateful builder must preserve exact training code.
    street_row = df[df["RoadType"] == "Street"].iloc[[0]].drop(columns=["demand"])
    train_street_code = int(X_train.loc[df["RoadType"] == "Street", "RoadType"].iloc[0])
    infer_street_code = int(fb.transform(street_row)["RoadType"].iloc[0])
    assert infer_street_code == train_street_code
    assert infer_street_code > 0

    # Unseen category maps cleanly to -1 without crashing
    unseen_row = street_row.copy()
    unseen_row["RoadType"] = "UnpavedTrack"
    unseen_row["geohash"] = "qp09zz"
    X_unseen = fb.transform(unseen_row)
    assert int(X_unseen["RoadType"].iloc[0]) == -1
    assert int(X_unseen["gh_code"].iloc[0]) == -1
    assert not X_unseen.isna().any().any()


def test_strict_out_of_fold_zero_target_leakage() -> None:
    df = _make_toy_dataset(n=200)
    y = df["demand"].copy()
    folds = list(KFold(5, shuffle=True, random_state=42).split(df))

    fb_clean = SpatioTemporalFeatureBuilder(n_clusters=4, n_neighbors=3)
    X_clean = fb_clean.fit_transform(df, y, folds=folds)

    # Massively corrupt fold-0 validation targets; fold-0 validation features MUST NOT change
    _, va0 = folds[0]
    y_corrupted = y.copy()
    y_corrupted.iloc[va0] = y_corrupted.iloc[va0] + 500.0

    fb_corrupted = SpatioTemporalFeatureBuilder(n_clusters=4, n_neighbors=3)
    X_corrupted = fb_corrupted.fit_transform(df, y_corrupted, folds=folds)

    np.testing.assert_allclose(
        X_clean.iloc[va0].to_numpy(),
        X_corrupted.iloc[va0].to_numpy(),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    )


def test_single_row_vs_batch_transform_parity() -> None:
    df = _make_toy_dataset(n=180)
    train_df = df.iloc[:150].reset_index(drop=True)
    test_df = df.iloc[150:].drop(columns=["demand"]).reset_index(drop=True)

    fb = SpatioTemporalFeatureBuilder(n_clusters=4, n_neighbors=3)
    fb.fit(train_df, train_df["demand"])

    batch_X = fb.transform(test_df)
    for idx in [0, 5, 17, len(test_df) - 1]:
        single_X = fb.transform(test_df.iloc[[idx]])
        np.testing.assert_allclose(
            batch_X.iloc[[idx]].to_numpy(),
            single_X.to_numpy(),
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )
