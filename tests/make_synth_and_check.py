"""CI helper: generate a tiny synthetic dataset in an isolated temp dir, run the pipeline, validate output.

Kept dependency-light (pandas, numpy, scikit-learn) and isolated from ./data/
so running smoke tests locally never overwrites real training/test CSVs.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_frame(
    rng: np.random.Generator, geos: list[str], n: int, day: int, slots: range
) -> pd.DataFrame:
    rows = []
    slot_list = list(slots)
    for _ in range(n):
        s = int(rng.choice(slot_list))
        rows.append(
            {
                "geohash": str(rng.choice(geos)),
                "day": day,
                "timestamp": f"{s // 4}:{(s % 4) * 15}",
                "RoadType": str(rng.choice(["Highway", "Residential", "Street"])),
                "NumberofLanes": int(rng.integers(1, 6)),
                "LargeVehicles": str(rng.choice(["Allowed", "Not Allowed"])),
                "Landmarks": str(rng.choice(["Yes", "No"])),
                "Temperature": round(float(rng.normal(22, 5)), 1),
                "Weather": str(rng.choice(["Sunny", "Rainy", "Foggy", "Snowy"])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(0)
    b32 = "0123456789bcdefghjkmnpqrstuvwxyz"
    geos = ["qp02" + "".join(rng.choice(list(b32), 2)) for _ in range(20)]

    with tempfile.TemporaryDirectory(prefix="traffic_smoke_") as tmp:
        tmp_dir = Path(tmp)
        train_path = tmp_dir / "train.csv"
        test_path = tmp_dir / "test.csv"
        sample_path = tmp_dir / "sample_submission.csv"
        out_path = tmp_dir / "submission.csv"

        tr = pd.concat(
            [
                make_synthetic_frame(rng, geos, 800, 48, range(96)),
                make_synthetic_frame(rng, geos, 80, 49, range(9)),
            ],
            ignore_index=True,
        )
        tr["demand"] = rng.uniform(0, 1, len(tr)).round(4)
        tr.insert(0, "Index", range(len(tr)))

        te = make_synthetic_frame(rng, geos, 200, 49, range(9, 56))
        te.insert(0, "Index", range(len(te)))

        tr.to_csv(train_path, index=False)
        te.to_csv(test_path, index=False)
        pd.DataFrame({"Index": te["Index"][:5], "demand": [0.0] * 5}).to_csv(
            sample_path, index=False
        )
        print("synthetic data ready:", tr.shape, te.shape)

        env = os.environ.copy()
        env.update(
            {
                "TRAIN_PATH": str(train_path),
                "TEST_PATH": str(test_path),
                "SAMPLE_PATH": str(sample_path),
                "OUT_PATH": str(out_path),
                "N_ESTIMATORS": "300",
                "SEEDS": "42",
            }
        )
        subprocess.run([sys.executable, "src/solution.py"], check=True, env=env)

        sub = pd.read_csv(out_path)
        assert list(sub.columns) == ["Index", "demand"], sub.columns
        assert len(sub) == len(te), f"expected {len(te)} rows, got {len(sub)}"
        assert sub["demand"].notna().all(), "NaNs in predictions"
        assert sub["demand"].between(0, 1).all(), "predictions outside [0, 1]"
        print("submission OK:", sub.shape)


if __name__ == "__main__":
    main()
