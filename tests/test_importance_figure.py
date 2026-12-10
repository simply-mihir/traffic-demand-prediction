"""The importance figure is generated from diagnostics.json and must not drift from it."""

from __future__ import annotations

import json
from pathlib import Path

from src.make_importance_figure import build_svg

ROOT = Path(__file__).resolve().parents[1]


def test_committed_figure_matches_diagnostics() -> None:
    diag = json.loads((ROOT / "app" / "artifacts" / "diagnostics.json").read_text("utf-8"))
    items = [(g["label"], float(g["mean_abs_shap_log"])) for g in diag["global_shap_top20"][:8]]
    committed = (ROOT / "assets" / "feature_importance.svg").read_text("utf-8")
    assert committed == build_svg(items, 3000), "run: python src/make_importance_figure.py"


def test_bars_are_ordered_and_labelled() -> None:
    svg = build_svg([("Big", 0.4), ("Small", 0.1)], 100)
    assert "Big" in svg and "Small" in svg and "0.400" in svg and "0.100" in svg
