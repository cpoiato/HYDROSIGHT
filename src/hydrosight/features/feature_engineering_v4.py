"""Extend the validated V3 panel with the disjoint history blocks from Notebook 14."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[3] / "data/pipeline"
CUTOFF = pd.Timestamp("2000-01-01")
BLOCKS = {"breaks_61_120m": (61, 120), "breaks_121_192m": (121, 192)}


def build_v4(panel, history):
    """Preserve sector-month order and exclude the forecast month and future events."""
    dates = panel["reference_date"]
    keys = ["cell_id", "reference_date"]
    if (panel.empty or panel[keys].isna().any().any() or panel.duplicated(keys).any()
            or not dates.dt.is_month_start.all() or set(BLOCKS).intersection(panel)):
        raise ValueError("Invalid V3 sector-month keys or repeated V4 enrichment.")
    first = dates.min() - pd.DateOffset(months=192)
    if first < CUTOFF:
        raise ValueError("Insufficient post-2000 history for a 192-month window.")
    history = history.loc[history.month.between(CUTOFF, dates.max(), inclusive="left")]
    if history.empty or history.month.min() > first:
        raise ValueError("The source does not cover the required history start.")
    counts = history.break_count
    if (not history.month.dt.is_month_start.all() or history.cell_id.isna().any()
            or not pd.api.types.is_integer_dtype(counts) or counts.isna().any() or counts.lt(0).any()):
        raise ValueError("Invalid monthly break history.")
    months = pd.date_range(first, dates.max(), freq="MS")
    sectors = pd.Index(panel.cell_id.unique())
    matrix = history.pivot(index="month", columns="cell_id", values="break_count")
    matrix = matrix.reindex(index=months, columns=sectors).fillna(0).astype("int64")
    totals = np.vstack([np.zeros(len(sectors), dtype="int64"), matrix.to_numpy().cumsum(axis=0)])
    t, s = months.get_indexer(dates), sectors.get_indexer(panel.cell_id)
    if (t < 192).any() or (s < 0).any():
        raise ValueError("Unaligned sector or forecast date.")
    if not np.array_equal(totals[t, s] - totals[t - 60, s], panel.breaks_last_60m):
        raise ValueError("Break history does not match the V3 five-year counts.")
    result = panel.drop(columns=["infra_diameter_weighted_mean"], errors="ignore").copy()
    for column, (start, end) in BLOCKS.items():
        result[column] = totals[t - start + 1, s] - totals[t - end, s]
    return result


def main(pipeline=PIPELINE):
    source = pipeline / "feature_engineering"
    report = json.loads((source / "validation_report.json").read_text())
    summary = report["features"]
    panel = pd.read_parquet(source / "features.parquet")
    if summary["status"] != "PASS" or summary["rows"] != len(panel):
        raise ValueError("V3 validation report is missing or inconsistent.")
    history = pd.read_csv(pipeline / "break_history/breaks_by_sector_month.csv", parse_dates=["month"])
    result = build_v4(panel, history)
    if len(result.columns) != 26 or any(c.startswith(("pipe_", "infra_")) for c in result):
        raise ValueError("Expected 23 inventory-free predictors and three key/target columns.")
    summary.update(version="V4", columns=26, predictor_columns=23, history_start="2000-01-01",
                   history_blocks=BLOCKS, inventory=False)
    output = pipeline / "feature_engineering_v4"
    output.mkdir(exist_ok=True)
    result.to_parquet(output / "features.parquet", index=False)
    (output / "validation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"V4 validated: {len(result):,} rows, 23 predictors")


if __name__ == "__main__":
    main()
