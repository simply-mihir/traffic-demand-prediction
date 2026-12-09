"""Traffic Demand Prediction — Live Spatio-Temporal ML & Geospatial Telemetry Console.

Runs real-time LightGBM point + Conformalized Quantile Regression (80% CQR interval)
inference with exact TreeSHAP explanations across 1,249 urban geohash cells.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.inference import TrafficDemandPredictor  # noqa: E402

REPO_URL = "https://github.com/simply-mihir/traffic-demand-prediction"
# The sibling web console is served by the FastAPI service (make api, then /console/).
WEB_CONSOLE_URL = os.environ.get("WEB_CONSOLE_URL", "http://localhost:8000/console/")

st.set_page_config(
    page_title="Urban Traffic Demand Telemetry",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Architectural Dark Slate + Single Signal-Teal Accent CSS
# ---------------------------------------------------------------------------
CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-base: #0a0e14;
        --bg-panel: #111722;
        --bg-elevated: #161e2e;
        --border-subtle: rgba(148, 163, 184, 0.13);
        --border-accent: rgba(20, 184, 166, 0.38);
        --text-primary: #e5e7eb;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --accent: #14b8a6;
        --accent-bright: #2dd4bf;
    }

    .stApp {
        background-color: var(--bg-base);
        background-image:
            radial-gradient(ellipse 75% 45% at 15% 0%, rgba(20, 184, 166, 0.08) 0%, transparent 65%),
            radial-gradient(ellipse 55% 40% at 90% 10%, rgba(30, 41, 59, 0.45) 0%, transparent 60%);
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    #MainMenu, footer { visibility: hidden; }

    /* Remove the platform strip (Fork / GitHub / Deploy) that overlaps the page header.
       The header stays in the DOM, transparent, so the sidebar toggle keeps working. */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
    }
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    .stAppDeployButton {
        display: none !important;
    }
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        position: fixed;
        top: 0.6rem;
        left: 0.6rem;
        z-index: 100;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2.4rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #0d121b !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    section[data-testid="stSidebar"] label {
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
        font-size: 0.82rem !important;
    }

    /* Native bordered container upgrade (replaces broken raw HTML wrapper divs) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--bg-panel) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        box-shadow: 0 10px 28px rgba(3, 7, 18, 0.45) !important;
    }

    .sb-brand {
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--text-primary);
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
    }
    .sb-dot {
        width: 8px;
        height: 8px;
        border-radius: 2px;
        background: var(--accent-bright);
        box-shadow: 0 0 10px rgba(45, 212, 191, 0.6);
        display: inline-block;
    }
    .sb-caption {
        color: var(--text-muted);
        font-size: 0.78rem;
        line-height: 1.45;
        padding-bottom: 14px;
        margin-bottom: 12px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .sb-group {
        color: var(--text-muted);
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        margin: 16px 0 6px 0;
    }

    .top-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 16px;
        margin-bottom: 20px;
        padding-bottom: 18px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 500;
        color: var(--accent-bright);
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .page-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.12;
        color: #f8fafc;
        margin: 0;
        text-wrap: balance;
    }
    .page-lead {
        color: var(--text-secondary);
        font-size: 0.94rem;
        line-height: 1.55;
        max-width: 66ch;
        margin: 6px 0 0 0;
    }
    .telemetry-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: var(--text-secondary);
        background: var(--bg-panel);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 8px 12px;
        font-variant-numeric: tabular-nums;
    }
    .telemetry-badge strong {
        color: var(--accent-bright);
        font-weight: 600;
    }

    /* Asymmetric 3-card KPI telemetry strip */
    .kpi-strip {
        display: grid;
        grid-template-columns: 1.3fr 1.2fr 1fr;
        gap: 14px;
        margin-bottom: 22px;
    }
    @media (max-width: 960px) {
        .kpi-strip { grid-template-columns: 1fr; }
    }
    .kpi-card {
        background: var(--bg-panel);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 18px 20px;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .kpi-card:hover {
        border-color: var(--border-accent);
        transform: translateY(-1px);
    }
    .kpi-card-primary {
        border-left: 3px solid var(--accent-bright);
        background: linear-gradient(180deg, rgba(20, 184, 166, 0.06) 0%, var(--bg-panel) 100%);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 8px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .kpi-value-accent {
        color: var(--accent-bright);
    }
    .kpi-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-top: 8px;
        font-variant-numeric: tabular-nums;
    }
    .tier-tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: lowercase;
    }
    .tier-low { background: rgba(45, 212, 191, 0.14); color: #2dd4bf; }
    .tier-moderate { background: rgba(234, 179, 8, 0.15); color: #facc15; }
    .tier-high { background: rgba(249, 115, 22, 0.16); color: #fb923c; }
    .tier-severe { background: rgba(239, 68, 68, 0.18); color: #f87171; }

    .panel-heading {
        font-size: 0.98rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 0 0 4px 0;
        letter-spacing: -0.01em;
    }
    .panel-sub {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin: 0 0 12px 0;
        line-height: 1.45;
    }

    .kv-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.83rem;
    }
    .kv-table td {
        padding: 8px 2px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }
    .kv-table td:first-child {
        color: var(--text-secondary);
    }
    .kv-table td:last-child {
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 500;
        color: var(--text-primary);
        font-variant-numeric: tabular-nums;
    }

    button[data-baseweb="tab"] {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }

    .sb-link {
        display: inline-block;
        margin-top: 18px;
        font-size: 0.8rem;
        color: var(--accent-bright) !important;
        text-decoration: none;
    }
    .sb-link:hover { text-decoration: underline; }
    .repo-link {
        position: fixed;
        top: 0.9rem;
        right: 1.4rem;
        z-index: 100;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 7px 14px;
        border-radius: 8px;
        border: 1px solid var(--border-subtle);
        background: var(--bg-panel);
        color: var(--text-primary) !important;
        font-size: 0.8rem;
        font-weight: 600;
        text-decoration: none;
        transition: border-color 0.2s ease;
    }
    .repo-link:hover { border-color: var(--border-accent); }
    .console-link {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-top: 10px;
        padding: 8px 14px;
        border-radius: 8px;
        border: 1px solid var(--border-accent);
        color: var(--accent-bright) !important;
        font-size: 0.8rem;
        font-weight: 600;
        text-decoration: none;
        background: rgba(20, 184, 166, 0.08);
    }
    .console-link:hover { background: rgba(20, 184, 166, 0.16); }

    .footer-note {
        margin-top: 36px;
        padding-top: 16px;
        border-top: 1px solid var(--border-subtle);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 0.76rem;
        color: var(--text-muted);
        font-family: 'JetBrains Mono', monospace;
    }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f'<a class="repo-link" href="{REPO_URL}" target="_blank" rel="noopener">GitHub repository ↗</a>',
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> TrafficDemandPredictor:
    return TrafficDemandPredictor()


@st.cache_data(ttl=300)
def cached_city_snapshot(
    hour: int,
    minute: int,
    weather: str,
    temperature: float,
    road_override: str | None,
) -> pd.DataFrame:
    pred = get_predictor()
    return pred.predict_city_snapshot(
        hour=hour,
        minute=minute,
        weather=weather,
        temperature=temperature,
        road_override=road_override,
    )


try:
    predictor = get_predictor()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

meta = predictor.metadata
catalog = predictor.location_catalog
all_gh = predictor.geohashes
road_types: list[str] = meta["road_types"]
weather_types: list[str] = meta["weather_types"]


def _pick_representative_presets() -> dict[str, str]:
    """Choose deterministic real geohashes spanning highway, arterial street, and residential."""
    hwy = [
        (g, info["demand_mean"])
        for g, info in catalog.items()
        if info["default_road_type"] == "Highway"
    ]
    street = [
        (g, info["demand_mean"])
        for g, info in catalog.items()
        if info["default_road_type"] == "Street"
    ]
    res = [
        (g, info["demand_mean"])
        for g, info in catalog.items()
        if info["default_road_type"] == "Residential"
    ]
    hwy.sort(key=lambda x: x[1], reverse=True)
    street.sort(key=lambda x: x[1], reverse=True)
    res.sort(key=lambda x: abs(x[1] - 0.08))
    presets: dict[str, str] = {}
    if hwy:
        presets[f"Highway corridor ({hwy[0][0]})"] = hwy[0][0]
    if street:
        presets[f"Urban arterial street ({street[0][0]})"] = street[0][0]
    if res:
        presets[f"Residential neighborhood ({res[0][0]})"] = res[0][0]
    presets["Custom geohash search"] = all_gh[0]
    return presets


PRESETS = _pick_representative_presets()


def format_gh_option(gh: str) -> str:
    info = catalog.get(gh)
    if not info:
        return gh
    return (
        f"{gh} · {info['default_road_type']} · "
        f"C{info['cluster']:02d} · avg {info['demand_mean']:.3f}"
    )


# ---------------------------------------------------------------------------
# Sidebar — Live Inference & What-If Scenario Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><span class="sb-dot"></span>Traffic Demand Engine</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-caption">Every control executes live LightGBM + Conformal Quantile '
        "inference and updates TreeSHAP attributions.</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-group">Location & time slot</div>', unsafe_allow_html=True)
    preset_choice = st.selectbox("Quick corridor preset", list(PRESETS.keys()), index=0)
    default_gh = PRESETS[preset_choice]
    default_idx = all_gh.index(default_gh) if default_gh in all_gh else 0

    gh = st.selectbox(
        "Geohash cell",
        all_gh,
        index=default_idx,
        format_func=format_gh_option,
    )
    loc_info = predictor.location_defaults(gh)

    col_h, col_m = st.columns(2)
    with col_h:
        hour = st.slider("Hour (24h)", 0, 23, 8)
    with col_m:
        minute = st.selectbox("15m bucket", [0, 15, 30, 45], index=2)

    st.markdown('<div class="sb-group">Roadway & what-if context</div>', unsafe_allow_html=True)
    use_custom_context = st.toggle(
        "Override cell's default infrastructure",
        value=False,
        help="When off, uses this geohash's empirical road type & lane count. Toggle on to simulate roadway upgrades or closures.",
    )

    def_road_idx = (
        road_types.index(loc_info["default_road_type"])
        if loc_info["default_road_type"] in road_types
        else 0
    )
    if use_custom_context:
        road = st.selectbox("Road type", road_types, index=def_road_idx)
        lanes = st.slider("Number of lanes", 1, 6, int(np.clip(loc_info["default_lanes"], 1, 6)))
        large_v = st.selectbox(
            "Large vehicles",
            ["Allowed", "Not Allowed"],
            index=0 if loc_info["default_large_vehicles"] == "Allowed" else 1,
        )
        landmarks = st.selectbox(
            "Nearby landmarks",
            ["Yes", "No"],
            index=0 if loc_info["default_landmarks"] == "Yes" else 1,
        )
    else:
        road = str(loc_info["default_road_type"])
        lanes = int(loc_info["default_lanes"])
        large_v = str(loc_info["default_large_vehicles"])
        landmarks = str(loc_info["default_landmarks"])
        st.caption(
            f"Cell default: **{road}** · **{lanes} lanes** · "
            f"Trucks **{large_v.lower()}** · Landmarks **{landmarks.lower()}**"
        )

    st.markdown('<div class="sb-group">Weather & environment</div>', unsafe_allow_html=True)
    def_weather_idx = (
        weather_types.index(loc_info["default_weather"])
        if loc_info["default_weather"] in weather_types
        else weather_types.index("Sunny")
    )
    weather = st.selectbox("Weather condition", weather_types, index=def_weather_idx)
    temp = st.slider(
        "Ambient temperature (°C)",
        -5.0,
        45.0,
        float(loc_info["default_temperature"]),
        0.5,
    )

    st.markdown(
        f'<a class="sb-link" href="{WEB_CONSOLE_URL}" target="_blank" rel="noopener">Open web console ↗</a>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Execute Live Point + CQR Interval + TreeSHAP Inference
# ---------------------------------------------------------------------------
live = predictor.predict_one(
    geohash=gh,
    hour=hour,
    minute=minute,
    road_type=road,
    lanes=lanes,
    large_vehicles=large_v,
    landmarks=landmarks,
    weather=weather,
    temperature=temp,
    explain=True,
    top_k_shap=8,
)

# Compute baseline prediction under cell's empirical default context for What-If delta
baseline_live = predictor.predict_one(
    geohash=gh,
    hour=hour,
    minute=minute,
    road_type=str(loc_info["default_road_type"]),
    lanes=int(loc_info["default_lanes"]),
    large_vehicles=str(loc_info["default_large_vehicles"]),
    landmarks=str(loc_info["default_landmarks"]),
    weather=str(loc_info["default_weather"]),
    temperature=float(loc_info["default_temperature"]),
    explain=False,
)

pred_val = live["predicted_demand"]
lo_80 = live["lower_80"]
hi_80 = live["upper_80"]
tier = live["intensity"]
delta_vs_base = pred_val - baseline_live["predicted_demand"]
is_whatif_modified = abs(delta_vs_base) > 1e-5

# ---------------------------------------------------------------------------
# Header & 3-Card Telemetry Strip
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="top-header">
        <div>
            <div class="eyebrow">SPATIO-TEMPORAL FORECASTING · 15-MINUTE GEOHASH GRID</div>
            <h1 class="page-title">Urban traffic demand console</h1>
            <p class="page-lead">
                Live gradient-boosted inference across {meta["n_geohashes"]:,} road-network cells
                with Conformalized Quantile Regression (80% CQR) intervals and exact TreeSHAP explanations.
            </p>
        </div>
        <div class="telemetry-badge">
            engine <strong>LightGBM v{meta["model_version"]}</strong> ·
            features <strong>{meta["n_features"]}</strong> ·
            latency <strong>{live["latency_ms"]:.1f} ms</strong>
            <br />
            <a class="console-link" href="{WEB_CONSOLE_URL}" target="_blank" rel="noopener">Open web console ↗</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

delta_str = (
    f"{delta_vs_base:+.4f} vs cell default"
    if is_whatif_modified
    else f"hist cell mean: {loc_info['demand_mean']:.4f}"
)
cqr_picp = meta["conformal"]["calibrated_picp"] * 100.0

curve_df = predictor.predict_24h_curve(
    geohash=gh,
    road_type=road,
    lanes=lanes,
    large_vehicles=large_v,
    landmarks=landmarks,
    weather=weather,
    temperature=temp,
)
peak_row = curve_df.loc[curve_df["predicted"].idxmax()]
low_row = curve_df.loc[curve_df["predicted"].idxmin()]

st.markdown(
    f"""
    <div class="kpi-strip">
        <div class="kpi-card kpi-card-primary">
            <div class="kpi-label">Predicted normalized demand</div>
            <div class="kpi-value kpi-value-accent">{pred_val:.4f}</div>
            <div class="kpi-meta">
                <span class="tier-tag tier-{tier}">{tier} congestion</span> · {delta_str}
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">80% conformal interval (CQR)</div>
            <div class="kpi-value">[{lo_80:.3f}, {hi_80:.3f}]</div>
            <div class="kpi-meta">width ±{(hi_80 - lo_80) / 2:.3f} · holdout coverage {cqr_picp:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">24h forecast peak</div>
            <div class="kpi-value">{peak_row["predicted"]:.4f}</div>
            <div class="kpi-meta">at {peak_row["time_label"]} · trough {low_row["predicted"]:.4f} at {low_row["time_label"]}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    f"Cell **{gh}** (cluster C{loc_info['cluster']:02d}, {live['lat']:.4f}, {live['lon']:.4f}) · "
    f"**{hour:02d}:{minute:02d}** · {road} ({lanes}L) · {weather}, {temp:.1f}°C"
)


# ---------------------------------------------------------------------------
# Main Analytical Views
# ---------------------------------------------------------------------------
tab_forecast, tab_city, tab_diag = st.tabs(
    [
        "Cell Forecaster & What-If Simulator",
        "City-Wide 3D Demand Grid",
        "Validation, Spatial & Drift Diagnostics",
    ]
)

# ===========================================================================
# TAB 1: 96-Slot Forecast Curve + Live Local TreeSHAP Waterfall/Bar
# ===========================================================================
with tab_forecast:
    col_curve, col_shap = st.columns([7, 5], gap="medium")

    with col_curve:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-heading">24-hour demand trajectory ({gh}, 96 × 15-min slots)</div>'
                '<div class="panel-sub">Shaded band shows the finite-sample calibrated 80% CQR interval; '
                "dotted curves show the denoised Day-48 reference profile and k-NN neighbour spillover.</div>",
                unsafe_allow_html=True,
            )

            fig = go.Figure()

            # 80% CQR uncertainty ribbon
            fig.add_trace(
                go.Scatter(
                    x=curve_df["time_label"],
                    y=curve_df["upper_80"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=curve_df["time_label"],
                    y=curve_df["lower_80"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(20, 184, 166, 0.16)",
                    name="80% CQR interval",
                    hovertemplate="80% lower: %{y:.4f}<extra></extra>",
                )
            )

            # Optional baseline overlay when What-If scenario differs from location defaults
            if is_whatif_modified:
                base_curve = predictor.predict_24h_curve(
                    geohash=gh,
                    road_type=str(loc_info["default_road_type"]),
                    lanes=int(loc_info["default_lanes"]),
                    large_vehicles=str(loc_info["default_large_vehicles"]),
                    landmarks=str(loc_info["default_landmarks"]),
                    weather=str(loc_info["default_weather"]),
                    temperature=float(loc_info["default_temperature"]),
                )
                fig.add_trace(
                    go.Scatter(
                        x=base_curve["time_label"],
                        y=base_curve["predicted"],
                        mode="lines",
                        line=dict(color="#94a3b8", width=1.8, dash="dash"),
                        name=f"Cell default ({loc_info['default_road_type']})",
                        hovertemplate="Default context: %{y:.4f}<extra></extra>",
                    )
                )

            # Spatial neighbour spillover reference
            fig.add_trace(
                go.Scatter(
                    x=curve_df["time_label"],
                    y=curve_df["spatial_spillover"],
                    mode="lines",
                    line=dict(color="#64748b", width=1.3, dash="dot"),
                    name="k-NN neighbour spillover",
                    hovertemplate="Neighbour mean: %{y:.4f}<extra></extra>",
                )
            )

            # Live ML prediction curve
            fig.add_trace(
                go.Scatter(
                    x=curve_df["time_label"],
                    y=curve_df["predicted"],
                    mode="lines",
                    line=dict(color="#2dd4bf", width=2.6),
                    name="Live ML forecast",
                    hovertemplate="<b>%{x}</b> · Forecast: %{y:.4f}<extra></extra>",
                )
            )

            # Selected timestamp marker
            selected_lbl = f"{hour:02d}:{minute:02d}"
            fig.add_trace(
                go.Scatter(
                    x=[selected_lbl],
                    y=[pred_val],
                    mode="markers",
                    marker=dict(
                        size=11,
                        color="#f8fafc",
                        line=dict(color="#14b8a6", width=3),
                    ),
                    name=f"Selected ({selected_lbl})",
                    hovertemplate=f"<b>{selected_lbl}</b>: {pred_val:.4f} [{lo_80:.3f}, {hi_80:.3f}]<extra></extra>",
                )
            )

            fig.update_layout(
                height=395,
                margin=dict(l=8, r=8, t=10, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Outfit, sans-serif", color="#94a3b8", size=12),
                hovermode="x unified",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                    font=dict(size=11),
                ),
                xaxis=dict(
                    tickmode="array",
                    tickvals=[f"{h:02d}:00" for h in range(0, 24, 2)],
                    gridcolor="rgba(148,163,184,0.07)",
                    zeroline=False,
                ),
                yaxis=dict(
                    title="Normalized demand",
                    gridcolor="rgba(148,163,184,0.08)",
                    zeroline=False,
                    rangemode="tozero",
                ),
            )
            st.plotly_chart(fig, width="stretch")

    with col_shap:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-heading">Local TreeSHAP drivers at {hour:02d}:{minute:02d}</div>'
                f'<div class="panel-sub">Exact additive feature attributions shifting this prediction from '
                f"city base ({live['base_demand']:.3f}) to {pred_val:.4f}.</div>",
                unsafe_allow_html=True,
            )

            drivers = list(reversed(live["top_drivers"]))
            labels = [d["label"] for d in drivers]
            impacts = [d["impact"] for d in drivers]
            raw_vals = [d["value"] for d in drivers]
            bar_colors = ["#2dd4bf" if v >= 0 else "#f59e0b" for v in impacts]

            shap_fig = go.Figure(
                go.Bar(
                    x=impacts,
                    y=labels,
                    orientation="h",
                    marker_color=bar_colors,
                    customdata=raw_vals,
                    hovertemplate="<b>%{y}</b><br>SHAP impact: %{x:+.4f}<br>Feature value: %{customdata:.4f}<extra></extra>",
                )
            )
            shap_fig.update_layout(
                height=280,
                margin=dict(l=4, r=12, t=4, b=4),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Outfit, sans-serif", color="#cbd5e1", size=11.5),
                xaxis=dict(
                    title="Demand contribution (SHAP)",
                    gridcolor="rgba(148,163,184,0.08)",
                    zeroline=True,
                    zerolinecolor="rgba(148,163,184,0.35)",
                ),
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(shap_fig, width="stretch")

        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">Historical cell statistics</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <table class="kv-table">
                    <tr><td>Historical observations</td><td>{loc_info["count"]:,}</td></tr>
                    <tr><td>Observed demand range</td><td>{loc_info["demand_min"]:.4f} – {loc_info["demand_max"]:.4f}</td></tr>
                    <tr><td>Historical mean ± std</td><td>{loc_info["demand_mean"]:.4f} ± {loc_info.get("demand_std", 0.0):.4f}</td></tr>
                    <tr><td>Distinct 15m timestamps</td><td>{loc_info["n_timestamps"]} / 96</td></tr>
                </table>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 2: City-Wide 3D Geospatial Demand Grid (1,249 Geohashes Scored Live)
# ===========================================================================
with tab_city:
    ctrl_col1, ctrl_col2 = st.columns([3, 2])
    with ctrl_col1:
        st.caption(
            f"Scoring all **{meta['n_geohashes']:,} geohashes** simultaneously at "
            f"**{hour:02d}:{minute:02d}** under **{weather} ({temp:.1f}°C)**."
        )
    with ctrl_col2:
        city_road_mode = st.selectbox(
            "City roadway simulation filter",
            [
                "Actual per-cell infrastructure",
                "Simulate all cells as Highway",
                "Simulate all cells as Residential",
            ],
            index=0,
            label_visibility="collapsed",
        )

    override_arg = (
        "Highway"
        if "Highway" in city_road_mode
        else "Residential"
        if "Residential" in city_road_mode
        else None
    )
    snap_df = cached_city_snapshot(hour, minute, weather, temp, override_arg).copy()

    # Color scale mapped cleanly from teal (low) -> amber (moderate) -> coral/crimson (high/severe)
    p_norm = np.clip(snap_df["predicted"].to_numpy() / 0.55, 0.0, 1.0)
    snap_df["r"] = (20 + 225 * np.power(p_norm, 0.75)).astype(int)
    snap_df["g"] = (184 - 110 * p_norm).astype(int)
    snap_df["b"] = (166 - 125 * p_norm).astype(int)
    snap_df["elevation"] = (snap_df["predicted"] * 4500.0 + 60.0).round(1)
    snap_df["pred_fmt"] = snap_df["predicted"].map(lambda v: f"{v:.4f}")
    snap_df["ci_fmt"] = [
        f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(snap_df["lower_80"], snap_df["upper_80"])
    ]

    selected_cell_df = snap_df[snap_df["geohash"] == gh]

    map_col, rank_col = st.columns([7, 5], gap="medium")
    with map_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-heading">3D urban demand surface ({hour:02d}:{minute:02d})</div>'
                '<div class="panel-sub">Column height and color encode live predicted demand across all '
                f"{meta['n_geohashes']:,} cells; bright ring marks selected cell {gh}.</div>",
                unsafe_allow_html=True,
            )

            col_layer = pdk.Layer(
                "ColumnLayer",
                data=snap_df,
                get_position=["lon", "lat"],
                get_elevation="elevation",
                elevation_scale=1,
                radius=210,
                get_fill_color=["r", "g", "b", 205],
                pickable=True,
                auto_highlight=True,
            )
            ring_layer = pdk.Layer(
                "ScatterplotLayer",
                data=selected_cell_df,
                get_position=["lon", "lat"],
                get_radius=650,
                stroked=True,
                filled=False,
                get_line_color=[248, 250, 252, 255],
                line_width_min_pixels=3,
                pickable=False,
            )

            view_state = pdk.ViewState(
                latitude=float(snap_df["lat"].median()),
                longitude=float(snap_df["lon"].median()),
                zoom=10.6,
                pitch=44,
                bearing=-14,
            )
            deck = pdk.Deck(
                layers=[col_layer, ring_layer],
                initial_view_state=view_state,
                map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
                tooltip={
                    "html": (
                        "<b>Cell {geohash}</b> (Cluster C{cluster})<br/>"
                        "Forecast: <b>{pred_fmt}</b> · 80% CQR: {ci_fmt}<br/>"
                        "Road: {RoadType} ({NumberofLanes} lanes)"
                    ),
                    "style": {
                        "backgroundColor": "#111722",
                        "color": "#e5e7eb",
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontSize": "12px",
                        "border": "1px solid rgba(45,212,191,0.35)",
                    },
                },
            )
            st.pydeck_chart(deck, width="stretch", height=440)

    with rank_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-heading">Network congestion summary ({hour:02d}:{minute:02d})</div>'
                '<div class="panel-sub">City-wide demand distribution and top bottleneck cells at this slot.</div>',
                unsafe_allow_html=True,
            )
            s1, s2, s3 = st.columns(3)
            s1.metric("City Mean", f"{snap_df['predicted'].mean():.4f}")
            s2.metric("95th Percentile", f"{np.quantile(snap_df['predicted'], 0.95):.4f}")
            s3.metric(
                "High/Severe Cells",
                f"{int((snap_df['predicted'] >= 0.15).sum()):,}",
            )

            top_hotspots = (
                snap_df.sort_values("predicted", ascending=False)
                .head(10)[["geohash", "RoadType", "NumberofLanes", "predicted", "ci_fmt"]]
                .rename(
                    columns={
                        "geohash": "Geohash",
                        "RoadType": "Road",
                        "NumberofLanes": "Lanes",
                        "predicted": "Forecast",
                        "ci_fmt": "80% CQR",
                    }
                )
            )
            st.dataframe(
                top_hotspots.style.format({"Forecast": "{:.4f}"}),
                width="stretch",
                hide_index=True,
                height=315,
            )


# ===========================================================================
# TAB 3: Validation, Spatial Autocorrelation (Moran's I), & MLOps Drift
# ===========================================================================
with tab_diag:
    val_info = meta["validation"]
    cqr_info = meta["conformal"]
    spatial_info = meta["spatial_autocorrelation"]
    drift_info = meta["drift_report"]

    d_col1, d_col2 = st.columns([6, 6], gap="medium")

    with d_col1:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">Validation integrity &amp; stacked ensemble weights</div>'
                '<div class="panel-sub">Random CV overstates time-series generalization; model selection uses '
                "temporal forward-holdout (Day 48 → Day 49).</div>",
                unsafe_allow_html=True,
            )
            bench_models = pd.DataFrame(val_info["stacked_ensemble_benchmark"]["models"])
            ens_fig = go.Figure()
            ens_fig.add_trace(
                go.Bar(
                    x=bench_models["name"],
                    y=bench_models["oof_r2"],
                    marker_color=[
                        "#2dd4bf" if n == "5-Model Ridge Stack" else "#334155"
                        for n in bench_models["name"]
                    ],
                    text=[f"{v:.4f}" for v in bench_models["oof_r2"]],
                    textposition="outside",
                    name="5-Fold OOF R²",
                )
            )
            ens_fig.update_layout(
                height=265,
                margin=dict(l=8, r=8, t=18, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Outfit, sans-serif", color="#94a3b8", size=11.5),
                yaxis=dict(
                    range=[0.955, 0.976], title="OOF R²", gridcolor="rgba(148,163,184,0.08)"
                ),
                xaxis=dict(title=None),
                showlegend=False,
            )
            st.plotly_chart(ens_fig, width="stretch")

            st.markdown(
                f"""
                <table class="kv-table">
                    <tr><td>Temporal forward-holdout R² (Day 48 → Day 49)</td><td>{val_info["temporal_forward_holdout"]["r2"]:.4f} (MAE {val_info["temporal_forward_holdout"]["mae"]:.4f})</td></tr>
                    <tr><td>5-fold leak-free OOF R² (production LightGBM)</td><td>{val_info["oof_5fold"]["r2"]:.4f} (MAE {val_info["oof_5fold"]["mae"]:.4f})</td></tr>
                    <tr><td>5-model Ridge stacked ensemble (competition test)</td><td>{val_info["stacked_ensemble_benchmark"]["leaderboard_accuracy"]:.2f} / 100</td></tr>
                </table>
                """,
                unsafe_allow_html=True,
            )

    with d_col2:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">Global TreeSHAP feature importance (top 12)</div>'
                '<div class="panel-sub">Mean |SHAP| contribution in log1p demand space across 3,000 stratified samples.</div>',
                unsafe_allow_html=True,
            )
            g_shap = list(reversed(meta["global_shap_top20"][:12]))
            g_fig = go.Figure(
                go.Bar(
                    x=[x["mean_abs_shap_log"] for x in g_shap],
                    y=[x["label"] for x in g_shap],
                    orientation="h",
                    marker_color="#14b8a6",
                    hovertemplate="<b>%{y}</b>: %{x:.4f}<extra></extra>",
                )
            )
            g_fig.update_layout(
                height=310,
                margin=dict(l=4, r=12, t=6, b=6),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Outfit, sans-serif", color="#cbd5e1", size=11.5),
                xaxis=dict(title="Mean |SHAP| (log1p scale)", gridcolor="rgba(148,163,184,0.08)"),
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(g_fig, width="stretch")

    with st.container(border=True):
        st.markdown(
            '<div class="panel-heading">Reliability checks: calibration, spatial residuals &amp; drift</div>'
            '<div class="panel-sub">CQR coverage on held-out future slots, Moran\'s I on prediction residuals, '
            f"and Day 48 → Day 49 shift over the matched night window ({drift_info['matched_window']}).</div>",
            unsafe_allow_html=True,
        )
        t1, t2 = st.columns(2, gap="large")
        m_naive = spatial_info["temporal_baseline_morans_i"]
        m_gbdt = spatial_info["spatiotemporal_gbdt_morans_i"]
        t1.markdown(
            f"""
            <table class="kv-table">
                <tr><td>Uncalibrated coverage (q10–q90)</td><td>{cqr_info["uncalibrated_picp"] * 100:.1f}%</td></tr>
                <tr><td>CQR calibrated coverage (target 80%)</td><td>{cqr_info["calibrated_picp"] * 100:.1f}%</td></tr>
                <tr><td>Moran's I, temporal-only baseline</td><td>{m_naive["morans_i"]:.4f}</td></tr>
                <tr><td>Moran's I, spatio-temporal GBDT</td><td>{m_gbdt["morans_i"]:.4f} (-{spatial_info["reduction_pct"]:.1f}%)</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )
        t2.markdown(
            f"""
            <table class="kv-table">
                <tr><td>Night mean demand</td><td>{drift_info["ref_mean_demand"]:.4f} → {drift_info["cur_mean_demand"]:.4f} ({drift_info["demand_surge_ratio"]:.2f}×)</td></tr>
                <tr><td>Demand PSI</td><td>{drift_info["demand_psi"]:.4f} ({drift_info["demand_drift_status"]})</td></tr>
                <tr><td>Kolmogorov-Smirnov D</td><td>{drift_info["ks_statistic"]:.4f} (p={drift_info["ks_pvalue"]:.2e})</td></tr>
                <tr><td>Temperature PSI</td><td>{drift_info["temperature_psi"]:.4f} ({drift_info["temperature_drift_status"]})</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    f"""
    <div class="footer-note">
        <span>Traffic Demand Prediction v{meta["model_version"]} · Spatio-Temporal GBDT + Conformal CQR + TreeSHAP</span>
        <span>Privacy-safe serving: fitted encoders &amp; compressed trees only (zero raw competition rows exposed)</span>
    </div>
    """,
    unsafe_allow_html=True,
)
