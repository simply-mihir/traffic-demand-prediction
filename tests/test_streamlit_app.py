"""Headless UI integration tests for the Streamlit telemetry dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_streamlit_dashboard_renders_and_reacts_to_whatif_controls() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"

    initial_html = " ".join(m.value for m in at.markdown)
    assert "Predicted normalized demand" in initial_html
    assert "24h forecast peak" in initial_html
    assert "github.com/simply-mihir/traffic-demand-prediction" in initial_html
    assert "Open web console" in initial_html

    # Enable custom roadway infrastructure override and flip Road type + Weather
    at.toggle[0].set_value(True).run()
    assert not at.exception

    for sb in at.selectbox:
        if sb.label == "Road type":
            sb.set_value("Residential").run()
        elif sb.label == "Weather condition":
            sb.set_value("Snowy").run()
    assert not at.exception

    updated_html = " ".join(m.value for m in at.markdown)
    assert updated_html != initial_html
    assert "vs cell default" in updated_html
