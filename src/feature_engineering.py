"""Stateful, leak-free spatio-temporal feature engineering pipeline.

Provides ``SpatioTemporalFeatureBuilder`` (scikit-learn compatible ``fit`` / ``transform`` /
``fit_transform``) so training, batch evaluation, FastAPI serving, and the Streamlit
dashboard execute the exact same feature transformations with zero train-serve skew
and zero out-of-fold target leakage.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

SEED = 42

_B32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_DEC = {c: i for i, c in enumerate(_B32)}

TE_SPECS: list[list[str]] = [
    ["geohash"],
    ["geohash", "hour"],
    ["geohash", "mod"],
    ["gh4"],
    ["gh4", "hour"],
    ["RoadType"],
    ["Weather"],
    ["geohash", "RoadType"],
    ["gh5", "hour"],
    ["RoadType", "hour"],
    ["Weather", "hour"],
]

RAW_CAT_SOURCE_COLS: list[str] = [
    "geohash",
    "gh4",
    "gh5",
    "RoadType",
    "Weather",
    "LargeVehicles",
    "Landmarks",
]


def gh_decode(gh: str) -> tuple[float, float]:
    """Decode a geohash string into ``(latitude, longitude)``."""
    if not isinstance(gh, str) or not gh:
        return (float("nan"), float("nan"))
    lat, lon, is_lon = [-90.0, 90.0], [-180.0, 180.0], True
    for ch in gh.lower():
        cd = _DEC.get(ch)
        if cd is None:
            continue
        for mask in (16, 8, 4, 2, 1):
            if is_lon:
                mid = (lon[0] + lon[1]) / 2.0
                lon[0 if (cd & mask) else 1] = mid
            else:
                mid = (lat[0] + lat[1]) / 2.0
                lat[0 if (cd & mask) else 1] = mid
            is_lon = not is_lon
    return ((lat[0] + lat[1]) / 2.0, (lon[0] + lon[1]) / 2.0)


def mod_of(ts: Any) -> int:
    """Convert an ``H:M`` timestamp string into integer minutes-of-day ``[0, 1439]``."""
    parts = str(ts).strip().split(":")
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    return h * 60 + m


def mkkey(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Concatenate columns with ``|`` separator for composite target encoding keys."""
    s = df[cols[0]].fillna("__MISSING__").astype(str)
    for col in cols[1:]:
        s = s + "|" + df[col].fillna("__MISSING__").astype(str)
    return s


def _fit_smoothed_te_map(
    keys: pd.Series, y: pd.Series, gm: float, smoothing: float
) -> dict[str, float]:
    stats = pd.DataFrame({"k": keys.values, "y": y.values}).groupby("k")["y"].agg(["mean", "count"])
    smoothed = (stats["mean"] * stats["count"] + gm * smoothing) / (stats["count"] + smoothing)
    return {str(k): float(v) for k, v in smoothed.items()}


def kfold_te(
    ktr: pd.Series,
    kte: pd.Series,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    sm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free K-fold target encoding with Bayesian shrinkage toward fold mean."""
    oof = np.full(len(ktr), np.nan, dtype=float)
    ktr_reset = ktr.reset_index(drop=True)
    kte_reset = kte.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)

    for tr_idx, va_idx in folds:
        fold_gm = float(y_reset.iloc[tr_idx].mean())
        mapping = _fit_smoothed_te_map(ktr_reset.iloc[tr_idx], y_reset.iloc[tr_idx], fold_gm, sm)
        oof[va_idx] = ktr_reset.iloc[va_idx].map(mapping).fillna(fold_gm).to_numpy(dtype=float)

    full_gm = float(y_reset.mean())
    oof = np.where(np.isnan(oof), full_gm, oof)
    full_map = _fit_smoothed_te_map(ktr_reset, y_reset, full_gm, sm)
    test_enc = kte_reset.map(full_map).fillna(full_gm).to_numpy(dtype=float)
    return oof, test_enc


def _prepare_enriched_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Create normalized intermediate columns needed by encoders and lookups."""
    out = pd.DataFrame(index=range(len(df)))
    out["geohash"] = df["geohash"].fillna("").astype(str).to_numpy()
    out["gh4"] = pd.Series(out["geohash"]).str.slice(0, 4).to_numpy()
    out["gh5"] = pd.Series(out["geohash"]).str.slice(0, 5).to_numpy()
    mod = df["timestamp"].map(mod_of).to_numpy(dtype=int)
    out["mod"] = mod
    out["hour"] = mod // 60
    out["minute"] = mod % 60
    out["slot"] = mod // 15
    day = pd.to_numeric(df["day"], errors="coerce").fillna(49).to_numpy(dtype=int)
    out["day"] = day
    out["RoadType"] = df["RoadType"].fillna("Unknown").astype(str).replace("", "Unknown").to_numpy()
    out["Weather"] = df["Weather"].fillna("Unknown").astype(str).replace("", "Unknown").to_numpy()
    out["LargeVehicles"] = (
        df["LargeVehicles"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
        .to_numpy()
    )
    out["Landmarks"] = (
        df["Landmarks"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown").to_numpy()
    )
    out["NumberofLanes"] = pd.to_numeric(df["NumberofLanes"], errors="coerce").to_numpy(dtype=float)
    out["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce").to_numpy(dtype=float)
    return out


class SpatioTemporalFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateful, zero-leakage spatio-temporal feature transformer.

    Learns consistent categorical vocabularies, K-means spatial clusters (``k=30``),
    Bayesian-smoothed multi-granularity target encodings, denoised reference-day
    demand profiles + temporal lags, night-window day calibration factors, and
    ``k``-nearest geohash neighbour spillover features.

    During ``fit_transform(train_df, y)``, every target-dependent feature on fold
    validation rows is computed strictly from that fold's training split (preventing
    target leakage). During ``transform(new_df)``, full-training fitted statistics
    are applied identically to batch DataFrames or single-row real-time requests.
    """

    def __init__(
        self,
        n_splits: int = 5,
        smoothing: float = 10.0,
        n_clusters: int = 30,
        n_neighbors: int = 6,
        include_raw_categoricals: bool = False,
        include_calibration: bool = True,
        random_state: int = SEED,
    ) -> None:
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.include_raw_categoricals = include_raw_categoricals
        self.include_calibration = include_calibration
        self.random_state = random_state

    def _fit_target_state(
        self,
        raw: pd.DataFrame,
        y: pd.Series,
        neigh_map: dict[str, list[str]],
    ) -> dict[str, Any]:
        """Fit all target-dependent lookup dictionaries on a given subset ``(raw, y)``."""
        gm = float(y.mean()) if len(y) > 0 else 0.0
        te_maps: dict[str, dict[str, float]] = {}
        for cols in TE_SPECS:
            name = "te_" + "_".join(cols)
            te_maps[name] = _fit_smoothed_te_map(mkkey(raw, cols), y, gm, self.smoothing)

        days = sorted(raw["day"].unique())
        ref_day = int(days[0]) if len(days) > 0 else 48
        rec_day = int(days[-1]) if len(days) > 1 else ref_day

        df_y = raw.assign(_y=y.to_numpy(dtype=float))
        gh_mean = {str(k): float(v) for k, v in df_y.groupby("geohash")["_y"].mean().items()}
        d_rec = df_y[df_y["day"] == rec_day]
        rec_mean = {str(k): float(v) for k, v in d_rec.groupby("geohash")["_y"].mean().items()}

        # Reference-day denoised profile and raw slot map
        d_ref = df_y[df_y["day"] == ref_day]
        if len(d_ref) == 0:
            d_ref = df_y
        prof_series = d_ref.groupby(["geohash", "mod"])["_y"].mean()
        prof_raw = {(str(g), int(m)): float(v) for (g, m), v in prof_series.items()}

        if len(prof_series) > 0:
            piv = prof_series.unstack("mod").sort_index(axis=1)
            p_t = piv.T.sort_index()
            sm_incl_df = p_t.rolling(5, center=True, min_periods=1).mean().T
            prof_smooth = {(str(g), int(m)): float(v) for (g, m), v in sm_incl_df.stack().items()}
        else:
            prof_smooth = {}

        # Night-window day-level calibration factor per (day, gh5)
        night = df_y[df_y["mod"] <= 120]
        night_ref = night[night["day"] == ref_day]
        g_ref = float(night_ref["_y"].mean()) if len(night_ref) > 0 else gm
        if not np.isfinite(g_ref) or g_ref <= 1e-9:
            g_ref = max(gm, 1e-4)

        reg_ref = {str(k): float(v) for k, v in night_ref.groupby("gh5")["_y"].mean().items()}
        d_glob = {int(k): float(v) for k, v in night.groupby("day")["_y"].mean().items()}
        reg_day_stats = night.groupby(["day", "gh5"])["_y"].agg(["mean", "count"])
        reg_day = {
            (int(d), str(g5)): (float(row["mean"]), int(row["count"]))
            for (d, g5), row in reg_day_stats.iterrows()
        }

        # Spatial neighbour slot demand from reference observations
        slot_demand = {
            (str(g), int(s)): float(v)
            for (g, s), v in df_ref_for_slots(d_ref, df_y)
            .groupby(["geohash", "slot"])["_y"]
            .mean()
            .items()
        }

        return {
            "global_mean": gm,
            "ref_day": ref_day,
            "rec_day": rec_day,
            "te_maps": te_maps,
            "gh_mean": gh_mean,
            "rec_mean": rec_mean,
            "prof_raw": prof_raw,
            "prof_smooth": prof_smooth,
            "g_ref": g_ref,
            "reg_ref": reg_ref,
            "d_glob": d_glob,
            "reg_day": reg_day,
            "slot_demand": slot_demand,
            "neigh_map": neigh_map,
        }

    def _fit_structural_state(self, raw: pd.DataFrame) -> None:
        """Fit target-independent vocabularies, coordinates, clusters, and k-NN graph."""
        self.cat_vocabs_: dict[str, dict[str, int]] = {}
        for col, feat_name in [
            ("geohash", "gh_code"),
            ("gh4", "gh_pre4"),
            ("gh5", "gh_pre5"),
            ("RoadType", "RoadType"),
            ("Weather", "Weather"),
        ]:
            uniq = sorted(set(raw[col].astype(str).tolist()))
            self.cat_vocabs_[feat_name] = {val: idx for idx, val in enumerate(uniq)}

        self.lanes_median_ = (
            float(np.nanmedian(raw["NumberofLanes"]))
            if not np.all(np.isnan(raw["NumberofLanes"]))
            else 2.0
        )
        self.temp_median_ = (
            float(np.nanmedian(raw["Temperature"]))
            if not np.all(np.isnan(raw["Temperature"]))
            else 22.0
        )

        unique_gh = sorted(g for g in set(raw["geohash"].tolist()) if g)
        self.coord_cache_: dict[str, tuple[float, float]] = {g: gh_decode(g) for g in unique_gh}
        coords = np.array([self.coord_cache_[g] for g in unique_gh], dtype=float)

        valid_mask = np.isfinite(coords).all(axis=1)
        valid_gh = [g for g, ok in zip(unique_gh, valid_mask) if ok]
        valid_coords = coords[valid_mask]

        if len(valid_coords) >= 2:
            k_clusters = min(self.n_clusters, len(valid_coords))
            km = KMeans(n_clusters=k_clusters, random_state=self.random_state, n_init=10)
            km.fit(valid_coords)
            self.cluster_centers_ = km.cluster_centers_.astype(float)

            k_nb = min(self.n_neighbors, len(valid_coords) - 1)
            nn = NearestNeighbors(n_neighbors=k_nb + 1)
            nn.fit(valid_coords)
            _, indices = nn.kneighbors(valid_coords)
            self.neigh_map_: dict[str, list[str]] = {
                valid_gh[i]: [valid_gh[j] for j in indices[i][1:]] for i in range(len(valid_gh))
            }
            self.known_gh_ = valid_gh
            self.known_coords_ = valid_coords
        else:
            self.cluster_centers_ = np.zeros((1, 2), dtype=float)
            self.neigh_map_ = {g: [] for g in valid_gh}
            self.known_gh_ = valid_gh
            self.known_coords_ = valid_coords

    def _build_base_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Build target-independent spatial, temporal, and context features."""
        out = pd.DataFrame(index=range(len(raw)))
        mod = raw["mod"].to_numpy(dtype=int)
        hour = raw["hour"].to_numpy(dtype=int)
        day = raw["day"].to_numpy(dtype=int)

        out["mod"] = mod
        out["hour"] = hour
        out["minute"] = raw["minute"].to_numpy(dtype=int)
        ang = 2.0 * np.pi * mod / 1440.0
        out["mod_sin"] = np.sin(ang)
        out["mod_cos"] = np.cos(ang)
        hang = 2.0 * np.pi * hour / 24.0
        out["hour_sin"] = np.sin(hang)
        out["hour_cos"] = np.cos(hang)
        out["day"] = day
        out["day_of_week"] = day % 7

        gh_list = raw["geohash"].tolist()
        lats = np.empty(len(gh_list), dtype=float)
        lons = np.empty(len(gh_list), dtype=float)
        for i, g in enumerate(gh_list):
            if g in self.coord_cache_:
                lat, lon = self.coord_cache_[g]
            else:
                lat, lon = gh_decode(g)
            lats[i] = lat
            lons[i] = lon

        out["gh_lat"] = lats
        out["gh_lon"] = lons

        # Assign nearest fitted K-means spatial cluster centroid
        pts = np.column_stack([np.nan_to_num(lats, nan=0.0), np.nan_to_num(lons, nan=0.0)])
        dists = ((pts[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        out["geo_cluster"] = dists.argmin(axis=1).astype(int)

        gh4_list = raw["gh4"].tolist()
        gh5_list = raw["gh5"].tolist()
        road_list = raw["RoadType"].tolist()
        weath_list = raw["Weather"].tolist()
        v_p4 = self.cat_vocabs_["gh_pre4"]
        v_p5 = self.cat_vocabs_["gh_pre5"]
        v_gh = self.cat_vocabs_["gh_code"]
        v_rd = self.cat_vocabs_["RoadType"]
        v_wt = self.cat_vocabs_["Weather"]

        out["gh_pre4"] = np.array([v_p4.get(x, -1) for x in gh4_list], dtype=int)
        out["gh_pre5"] = np.array([v_p5.get(x, -1) for x in gh5_list], dtype=int)
        out["gh_code"] = np.array([v_gh.get(x, -1) for x in gh_list], dtype=int)

        out["NumberofLanes"] = (
            pd.Series(raw["NumberofLanes"]).fillna(self.lanes_median_).to_numpy(dtype=float)
        )
        out["Temperature"] = (
            pd.Series(raw["Temperature"]).fillna(self.temp_median_).to_numpy(dtype=float)
        )
        lv_map = {"allowed": 1, "not allowed": 0}
        lm_map = {"yes": 1, "no": 0}
        out["LargeVehicles"] = np.array(
            [lv_map.get(str(x).lower(), -1) for x in raw["LargeVehicles"].tolist()],
            dtype=int,
        )
        out["Landmarks"] = np.array(
            [lm_map.get(str(x).lower(), -1) for x in raw["Landmarks"].tolist()],
            dtype=int,
        )
        out["RoadType"] = np.array([v_rd.get(x, -1) for x in road_list], dtype=int)
        out["Weather"] = np.array([v_wt.get(x, -1) for x in weath_list], dtype=int)
        return out

    def _apply_target_state(self, raw: pd.DataFrame, state: dict[str, Any]) -> pd.DataFrame:
        """Compute all target-derived features on ``raw`` using a fitted ``state`` dict."""
        gm: float = state["global_mean"]
        out = pd.DataFrame(index=range(len(raw)))

        for cols in TE_SPECS:
            name = "te_" + "_".join(cols)
            mapping: dict[str, float] = state["te_maps"][name]
            keys = mkkey(raw, cols).tolist()
            out[name] = np.array([mapping.get(k, gm) for k in keys], dtype=float)

        rec_mean: dict[str, float] = state["rec_mean"]
        gh_mean: dict[str, float] = state["gh_mean"]
        gs = raw["geohash"].tolist()
        out["recent_gh"] = np.array(
            [rec_mean.get(g, gh_mean.get(g, gm)) for g in gs],
            dtype=float,
        )

        prof_smooth: dict[tuple[str, int], float] = state["prof_smooth"]
        prof_raw: dict[tuple[str, int], float] = state["prof_raw"]
        ms = raw["mod"].tolist()

        d48_smooth = np.array(
            [prof_smooth.get((g, m), gh_mean.get(g, gm)) for g, m in zip(gs, ms)],
            dtype=float,
        )
        out["d48_smooth"] = d48_smooth
        for off, nm in [(-15, "prev"), (15, "next"), (-30, "prev2"), (30, "next2")]:
            out[f"d48_{nm}"] = np.array(
                [
                    prof_raw.get((g, (m + off) % 1440), d48_smooth[i])
                    for i, (g, m) in enumerate(zip(gs, ms))
                ],
                dtype=float,
            )
        out["d48_trend"] = out["d48_next"] - out["d48_prev"]

        # Spatial spillover: k-nearest geohash neighbours at same 15-min slot
        slot_demand: dict[tuple[str, int], float] = state["slot_demand"]
        neigh_map: dict[str, list[str]] = state["neigh_map"]
        slots = raw["slot"].tolist()
        nb_vals = np.empty(len(raw), dtype=float)
        for i, (g, s) in enumerate(zip(gs, slots)):
            nbs = neigh_map.get(g)
            if not nbs and len(self.known_coords_) > 0:
                lat, lon = gh_decode(g)
                if np.isfinite(lat) and np.isfinite(lon):
                    d2 = ((self.known_coords_ - np.array([lat, lon])) ** 2).sum(axis=1)
                    top_idx = np.argsort(d2)[: max(1, min(self.n_neighbors, len(self.known_gh_)))]
                    nbs = [self.known_gh_[j] for j in top_idx]
            if nbs:
                nb_vals[i] = float(
                    np.mean([slot_demand.get((nb, s), gh_mean.get(nb, gm)) for nb in nbs])
                )
            else:
                nb_vals[i] = gm
        out["nb_demand"] = nb_vals

        if self.include_calibration:
            g_ref: float = state["g_ref"]
            reg_ref: dict[str, float] = state["reg_ref"]
            d_glob: dict[int, float] = state["d_glob"]
            reg_day: dict[tuple[int, str], tuple[float, int]] = state["reg_day"]
            rec_day: int = state["rec_day"]
            k_shrink = 30.0

            cal_factors = np.empty(len(raw), dtype=float)
            for i, (d, g5) in enumerate(zip(raw["day"].tolist(), raw["gh5"].tolist())):
                lookup_day = d if d in d_glob else rec_day
                den = reg_ref.get(g5, g_ref)
                den = den if den > 1e-9 else g_ref
                day_mean = d_glob.get(lookup_day, g_ref)
                if (lookup_day, g5) in reg_day:
                    mn, cnt = reg_day[(lookup_day, g5)]
                else:
                    mn, cnt = day_mean, 0
                gr = day_mean / g_ref
                fac = (mn * cnt + (gr * den) * k_shrink) / ((cnt + k_shrink) * den)
                cal_factors[i] = float(np.clip(fac, 0.4, 3.5))

            out["cal_factor"] = cal_factors
            out["cal_profile"] = np.nan_to_num(d48_smooth, nan=0.0) * cal_factors

        return out

    def _append_raw_cats(self, base_df: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
        if not self.include_raw_categoricals:
            return base_df
        out = base_df.copy()
        for c in RAW_CAT_SOURCE_COLS:
            out["cat_" + c] = raw[c].astype(str).to_numpy()
        return out

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> SpatioTemporalFeatureBuilder:
        """Fit structural encoders and full-training target lookup tables."""
        raw = _prepare_enriched_raw(X)
        y_ser = pd.Series(y).reset_index(drop=True).astype(float)
        self._fit_structural_state(raw)
        self.target_state_ = self._fit_target_state(raw, y_ser, self.neigh_map_)

        sample_df = pd.concat(
            [
                self._build_base_frame(raw.iloc[:1]),
                self._apply_target_state(raw.iloc[:1], self.target_state_),
            ],
            axis=1,
        )
        sample_df = self._append_raw_cats(sample_df, raw.iloc[:1])
        self.cat_cols_ = (
            [f"cat_{c}" for c in RAW_CAT_SOURCE_COLS] if self.include_raw_categoricals else []
        )
        self.feature_names_out_ = sorted(sample_df.columns.tolist())
        return self

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> pd.DataFrame:
        """Fit on ``(X, y)`` and return strictly out-of-fold features for ``X``."""
        raw = _prepare_enriched_raw(X)
        y_ser = pd.Series(y).reset_index(drop=True).astype(float)
        self._fit_structural_state(raw)
        self.target_state_ = self._fit_target_state(raw, y_ser, self.neigh_map_)

        if folds is None:
            folds = list(
                KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state).split(
                    raw
                )
            )

        base_df = self._build_base_frame(raw)
        oof_parts: list[pd.DataFrame] = []
        for tr_idx, va_idx in folds:
            fold_state = self._fit_target_state(
                raw.iloc[tr_idx].reset_index(drop=True),
                y_ser.iloc[tr_idx].reset_index(drop=True),
                self.neigh_map_,
            )
            va_feats = self._apply_target_state(
                raw.iloc[va_idx].reset_index(drop=True),
                fold_state,
            )
            va_feats.index = va_idx
            oof_parts.append(va_feats)

        oof_target_df = pd.concat(oof_parts, axis=0).sort_index()
        combined = pd.concat([base_df, oof_target_df], axis=1)
        combined = self._append_raw_cats(combined, raw)

        self.cat_cols_ = (
            [f"cat_{c}" for c in RAW_CAT_SOURCE_COLS] if self.include_raw_categoricals else []
        )
        self.feature_names_out_ = sorted(combined.columns.tolist())
        return combined[self.feature_names_out_].replace([np.inf, -np.inf], np.nan)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform batch or single-row DataFrames using fitted state."""
        raw = _prepare_enriched_raw(X)
        base_df = self._build_base_frame(raw)
        target_df = self._apply_target_state(raw, self.target_state_)
        combined = pd.concat([base_df, target_df], axis=1)
        combined = self._append_raw_cats(combined, raw)
        return combined[self.feature_names_out_].replace([np.inf, -np.inf], np.nan)

    def save_json_gz(self, path: Path | str) -> None:
        """Serialize fitted state to version-agnostic gzipped JSON (zero pickle risk)."""
        ts = self.target_state_
        payload = {
            "params": {
                "n_splits": self.n_splits,
                "smoothing": self.smoothing,
                "n_clusters": self.n_clusters,
                "n_neighbors": self.n_neighbors,
                "include_raw_categoricals": self.include_raw_categoricals,
                "include_calibration": self.include_calibration,
                "random_state": self.random_state,
            },
            "cat_vocabs": self.cat_vocabs_,
            "lanes_median": self.lanes_median_,
            "temp_median": self.temp_median_,
            "coord_cache": {k: [v[0], v[1]] for k, v in self.coord_cache_.items()},
            "cluster_centers": self.cluster_centers_.tolist(),
            "neigh_map": self.neigh_map_,
            "known_gh": self.known_gh_,
            "known_coords": self.known_coords_.tolist(),
            "cat_cols": self.cat_cols_,
            "feature_names_out": self.feature_names_out_,
            "target_state": {
                "global_mean": ts["global_mean"],
                "ref_day": ts["ref_day"],
                "rec_day": ts["rec_day"],
                "te_maps": ts["te_maps"],
                "gh_mean": ts["gh_mean"],
                "rec_mean": ts["rec_mean"],
                "prof_raw": [[g, m, val] for (g, m), val in ts["prof_raw"].items()],
                "prof_smooth": [[g, m, val] for (g, m), val in ts["prof_smooth"].items()],
                "g_ref": ts["g_ref"],
                "reg_ref": ts["reg_ref"],
                "d_glob": {str(k): v for k, v in ts["d_glob"].items()},
                "reg_day": [[d, g5, mn, cnt] for (d, g5), (mn, cnt) in ts["reg_day"].items()],
                "slot_demand": [[g, s, val] for (g, s), val in ts["slot_demand"].items()],
            },
        }
        with gzip.open(Path(path), "wt", encoding="utf-8", compresslevel=9) as fh:
            json.dump(payload, fh, separators=(",", ":"))

    @classmethod
    def load_json_gz(cls, path: Path | str) -> SpatioTemporalFeatureBuilder:
        """Reconstruct a fitted ``SpatioTemporalFeatureBuilder`` from gzipped JSON."""
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        obj = cls(**payload["params"])
        obj.cat_vocabs_ = payload["cat_vocabs"]
        obj.lanes_median_ = float(payload["lanes_median"])
        obj.temp_median_ = float(payload["temp_median"])
        obj.coord_cache_ = {
            k: (float(v[0]), float(v[1])) for k, v in payload["coord_cache"].items()
        }
        obj.cluster_centers_ = np.asarray(payload["cluster_centers"], dtype=float)
        obj.neigh_map_ = payload["neigh_map"]
        obj.known_gh_ = payload["known_gh"]
        obj.known_coords_ = np.asarray(payload["known_coords"], dtype=float)
        obj.cat_cols_ = payload["cat_cols"]
        obj.feature_names_out_ = payload["feature_names_out"]
        ts = payload["target_state"]
        obj.target_state_ = {
            "global_mean": float(ts["global_mean"]),
            "ref_day": int(ts["ref_day"]),
            "rec_day": int(ts["rec_day"]),
            "te_maps": ts["te_maps"],
            "gh_mean": ts["gh_mean"],
            "rec_mean": ts["rec_mean"],
            "prof_raw": {(str(g), int(m)): float(val) for g, m, val in ts["prof_raw"]},
            "prof_smooth": {(str(g), int(m)): float(val) for g, m, val in ts["prof_smooth"]},
            "g_ref": float(ts["g_ref"]),
            "reg_ref": ts["reg_ref"],
            "d_glob": {int(k): float(v) for k, v in ts["d_glob"].items()},
            "reg_day": {
                (int(d), str(g5)): (float(mn), int(cnt)) for d, g5, mn, cnt in ts["reg_day"]
            },
            "slot_demand": {(str(g), int(s)): float(val) for g, s, val in ts["slot_demand"]},
            "neigh_map": obj.neigh_map_,
        }
        return obj


def df_ref_for_slots(d_ref: pd.DataFrame, df_all: pd.DataFrame) -> pd.DataFrame:
    return d_ref if len(d_ref) > 0 else df_all


def build(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Backward-compatible wrapper returning ``(Xtr, Xte, cat_cols)``."""
    builder = SpatioTemporalFeatureBuilder(
        include_raw_categoricals=True,
        include_calibration=True,
        random_state=SEED,
    )
    Xtr = builder.fit_transform(train, y, folds=folds)
    Xte = builder.transform(test)
    return Xtr, Xte, builder.cat_cols_


def add_spatial_neighbour(
    Xtr: pd.DataFrame,
    Xte: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: pd.Series,
    k: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible helper ensuring ``nb_demand`` exists on ``(Xtr, Xte)``."""
    if "nb_demand" in Xtr.columns and "nb_demand" in Xte.columns:
        return Xtr, Xte
    builder = SpatioTemporalFeatureBuilder(n_neighbors=k, random_state=SEED)
    Xtr_full = builder.fit_transform(train, y)
    Xte_full = builder.transform(test)
    out_tr, out_te = Xtr.copy(), Xte.copy()
    out_tr["nb_demand"] = Xtr_full["nb_demand"].to_numpy()
    out_te["nb_demand"] = Xte_full["nb_demand"].to_numpy()
    return out_tr, out_te
