"""Build app/artifacts/serving_reference.json from the training data.

Run once after retraining:  python src/build_reference.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.monitoring import REFERENCE_PATH, build_reference  # noqa: E402


def main() -> None:
    train = pd.read_csv(_ROOT / "data" / "train.csv")
    ref = build_reference(train)
    REFERENCE_PATH.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {REFERENCE_PATH.relative_to(_ROOT)} from {ref['n_rows']:,} training rows")


if __name__ == "__main__":
    main()
