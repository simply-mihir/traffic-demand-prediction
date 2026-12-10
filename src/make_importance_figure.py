"""Draw assets/feature_importance.svg from the global TreeSHAP values in diagnostics.json.

The figure is generated, not hand drawn, so it always matches the numbers shown in the
dashboard's reliability and SHAP views:

    python src/make_importance_figure.py
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#a371f7", "#8250df", "#1f6feb", "#388bfd", "#2da44e", "#3fb950", "#1f6feb", "#388bfd"]


def build_svg(items: list[tuple[str, float]], n_rows: int) -> str:
    top = max(v for _, v in items)
    rows = []
    for i, (label, value) in enumerate(items):
        y = 78 + i * 34
        width = max(3.0, 360.0 * value / top)
        color = COLORS[i % len(COLORS)]
        rows.append(
            f'  <rect x="300" y="{y}" width="{width:.0f}" height="22" rx="4" fill="{color}"/>'
            f'<text x="292" y="{y + 16}" fill="#c9d1d9" font-size="11.5" text-anchor="end">{escape(label)}</text>'
            f'<text x="{300 + width + 8:.0f}" y="{y + 16}" fill="#8b949e" font-size="11">{value:.3f}</text>'
        )
    height = 78 + len(items) * 34 + 46
    return "\n".join(
        [
            f'<svg viewBox="0 0 720 {height}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,Segoe UI,Roboto,sans-serif">',
            f'  <rect width="720" height="{height}" fill="#0d1117"/>',
            '  <text x="360" y="34" fill="#e6edf3" font-size="18" font-weight="700" text-anchor="middle">Top Feature Importances</text>',
            f'  <text x="360" y="54" fill="#8b949e" font-size="11" text-anchor="middle">mean |TreeSHAP| in log1p demand space · production LightGBM · {n_rows:,} sampled rows</text>',
            *rows,
            f'  <text x="360" y="{height - 14}" fill="#6e7681" font-size="10" text-anchor="middle">Road-type encodings and the calibrated Day-48 profile carry most of the signal.</text>',
            "</svg>",
            "",
        ]
    )


def main() -> None:
    diag = json.loads((_ROOT / "app" / "artifacts" / "diagnostics.json").read_text("utf-8"))
    items = [(g["label"], float(g["mean_abs_shap_log"])) for g in diag["global_shap_top20"][:8]]
    out = _ROOT / "assets" / "feature_importance.svg"
    out.write_text(build_svg(items, 3000), encoding="utf-8")
    print(f"wrote {out.relative_to(_ROOT)} from {len(items)} features")


if __name__ == "__main__":
    main()
