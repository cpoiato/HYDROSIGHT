"""Verify development-only V4 inputs against the Notebook 14 panel and raw time windows."""
from hashlib import md5, sha256
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from hydrosight.features.feature_engineering import aggregate_weather_features
from hydrosight.features.feature_engineering_v4 import build_v4
from hydrosight.modeling import data_preparation as data, infrastructure_study as study
from hydrosight.preprocessing.weather import clean_weather


def check_events(panel, history, grid):
    """Directly count event months in half-open intervals, without rolling or cumulative sums."""
    sectors = sorted(grid)
    months = pd.date_range("2000-01-01", "2023-12-01", freq="MS")
    counts = history.pivot(index="cell_id", columns="month", values="break_count")
    matrix = counts.reindex(index=sectors, columns=months).fillna(0).to_numpy(dtype=int)
    xy = np.array([list(map(int, key.split("_")[1:])) for key in sectors])
    pairs = cKDTree(xy).query_pairs(500, p=np.inf, output_type="ndarray")
    neighbors = np.zeros_like(matrix)
    for source, dest in (pairs.T, pairs.T[::-1]):
        np.add.at(neighbors, source, matrix[dest])
    for date, rows in panel.groupby("reference_date"):
        t = months.get_loc(date)
        if t < 192 or t + 6 > len(months):
            raise ValueError("Incomplete history or outcome interval")
        ids = pd.Index(sectors).get_indexer(rows.cell_id)
        if min(ids) < 0:
            raise ValueError("Sector outside source grid")
        for width in (1, 3, 6, 12, 24, 36, 60):
            np.testing.assert_array_equal(rows[f"breaks_last_{width}m"], matrix[:, t-width:t].sum(1)[ids])
        for width in (12, 60):
            expected = neighbors[:, t-width:t].sum(1)[ids]
            np.testing.assert_array_equal(rows[f"neighbor_breaks_last_{width}m"], expected)
        for lo, hi in ((61, 120), (121, 192)):
            expected = matrix[:, t-hi:t-lo+1].sum(1)[ids]
            np.testing.assert_array_equal(rows[f"breaks_{lo}_{hi}m"], expected)
        np.testing.assert_array_equal(rows.target_6m, matrix[:, t:t+6].sum(1)[ids] > 0)


def check_weather(panel, raw):
    """Remove every observation on or after each forecast before interpolation."""
    raw["date"] = pd.to_datetime(raw.date)

    def aggregate(source, dates):
        prior, _ = clean_weather(source)
        # Reproduce the existing process_weather / load_processed_data interchange in memory.
        lines = prior.to_json(orient="records", lines=True, date_format="iso", force_ascii=False)
        weather = pd.read_json(StringIO(lines), lines=True)
        return aggregate_weather_features(weather, dates).set_index("reference_date")

    full = aggregate(raw[raw.date < "2024-01-01"], panel.reference_date.unique())
    differences = {}
    for date, rows in panel.groupby("reference_date"):
        expected = aggregate(raw[raw.date < date], [date])
        pd.testing.assert_frame_equal(expected, full.loc[[date]], check_exact=True, check_dtype=False)
        if len(expected.columns) != 12:
            raise ValueError("Unexpected weather schema")
        for col in expected:
            actual = rows[col].to_numpy()
            reference = expected.loc[date, col]
            if col in {"temp_mean_last_30d", "temp_min_last_30d", "precip_mm_last_30d"}:
                # Report original values at full precision. Never modify either input.
                # Limit this diagnostic to the previously observed representation differences.
                np.testing.assert_allclose(actual, reference, rtol=0, atol=1.7763568394002505e-15,
                                           equal_nan=False)
                error = np.max(np.abs(actual - reference))
                if error:
                    differences.setdefault(col, []).append(error)
            else:
                np.testing.assert_array_equal(actual, reference)
    for col, errors in differences.items():
        print(col, "different months", len(errors), "max absolute error", max(errors))
        if len(errors) > 1:
            raise ValueError("Additional weather differences require review")


def audit(root):
    for name, expected in {
        "features_canonical.parquet": "5b4a45923e9255f0da076dd48f6fef4e",
        "history.csv": "3cf05c85df65e1f48fc8df08fbe0d2e0",
        "pipes.jsonl": "0c079136a773c32730d1983a663f95ec",
        "grid.geojson": "3df43b2ddbce0dfad5d5789af0177752",
        "recent.csv": "92cf9bd8bd980a686fd7b980ed361966",
    }.items():
        if md5((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"DVC input mismatch for {name}")
    raw = (root / "nb14.json").read_bytes()
    if sha256(raw).hexdigest() != "7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723":
        raise ValueError("Unexpected Notebook 14 evidence")
    evidence = json.loads(raw)
    base = data.load_development_data(root / "features_canonical.parquet")
    history = pd.read_csv(root / "history.csv", parse_dates=["month"])
    history = data.validate_break_history(history[history.month.between("2000-01-01", "2023-12-31")])
    panel = build_v4(base, history)
    data.validate_dataset(panel, version="V4")
    grid = json.loads((root / "grid.geojson").read_text())["features"]
    check_events(panel, history, {f["properties"]["cell_id"] for f in grid})
    print("Local and adjacent counts, older blocks and targets verified", len(panel))
    check_weather(panel, pd.read_csv(root / "recent.csv"))
    print("Weather verified with truncated daily inputs", panel.reference_date.nunique())
    inventory, _ = study.inventory(root / "pipes.jsonl", root / "grid.geojson", base)
    reconstructed = base.join(inventory, on="cell_id", validate="many_to_one")
    for horizon, col in [(120, "breaks_61_120m"), (192, "breaks_121_192m")]:
        reconstructed[col] = study.remote_history(base, history, horizon=horizon)
        np.testing.assert_array_equal(reconstructed[col], panel[col])
    fingerprint = sha256(pd.util.hash_pandas_object(reconstructed, index=True).values.tobytes()).hexdigest()
    if fingerprint != evidence["dataset_fingerprint"]:
        raise ValueError("Notebook 14 panel mismatch")
    print("Verified Notebook 14 dataset fingerprint", fingerprint)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
