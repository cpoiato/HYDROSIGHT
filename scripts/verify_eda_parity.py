"""Validate the actual EDA notebooks against the reviewed, persisted DVC outputs.

Run after a strict DVC pull, in a clean checkout. No new source extraction,
production output writes, or simulated production records are permitted.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "src/hydrosight/eda/notebooks"
EXPORTS = ROOT / "reports/eda/exports"
DATASETS = {
    "01_eda_water_breaks.ipynb": ("water_breaks", "preprocessed/water_breaks.jsonl"),
    "02_eda_pipes.ipynb": ("pipes", "preprocessed/pipes.jsonl"),
    "03_eda_weather.ipynb": ("weather", "preprocessed/weather.jsonl"),
    "04_eda_hospitals.ipynb": ("hospitals", "preprocessed/hospitals.jsonl"),
    "5_eda_schools.ipynb": ("schools", "preprocessed/schools.jsonl"),
    "06_eda_spatial_relationships.ipynb": (
        "spatial_relationships", "spatial_relationships/sector_summary.jsonl"
    ),
}


def adapt_cell(source: str) -> ast.Module:
    """Remove only browser download and optional external basemap presentation."""
    tree = ast.parse(source)
    class PresentationOnly(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if (node.module == "google.colab" and len(node.names) == 1
                    and node.names[0].name == "files"
                    and node.names[0].asname == "colab_files"):
                return None
            return node

        def visit_Expr(self, node):
            call = node.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                owner = call.func.value
                if isinstance(owner, ast.Name) and (
                    (owner.id, call.func.attr) in {
                        ("colab_files", "download"), ("ctx", "add_basemap")
                    }
                ):
                    return None
            return self.generic_visit(node)

    return ast.fix_missing_locations(PresentationOnly().visit(tree))


def run_notebook(path: Path, approved, commit: str) -> dict:
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    from hydrosight.eda.notebook_runtime import assert_checkout

    dataset, canonical_path = DATASETS[path.name]
    directory = EXPORTS / dataset
    before = set(directory.glob("*.jsonl"))
    namespace = {
        "__name__": "__main__", "ROOT_DIR": ROOT, "repo_path": ROOT,
        "repo_commit": commit, "approved": approved,
        "assert_checkout": assert_checkout, "json": json,
        "datetime": datetime, "timezone": timezone, "display": display,
    }
    notebook = json.loads(path.read_text(encoding="utf-8"))
    bootstrap = preparation = executed = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("# Initialize the HYDROSIGHT checkout"):
            bootstrap += 1
            continue
        if source.startswith("# Retrieve and validate the selected DVC inputs"):
            preparation += 1
            continue
        print(f"{path.name}: executing cell {index}", flush=True)
        try:
            exec(compile(adapt_cell(source), f"{path.name}:cell-{index}", "exec"), namespace)
        finally:
            plt.close("all")
        executed += 1
    assert bootstrap == preparation == 1, "Unexpected notebook initialization contract"
    new = set(directory.glob("*.jsonl")) - before
    if len(new) != 1:
        raise AssertionError(f"{path.name}: expected exactly one new export, found {len(new)}")
    actual = pd.read_json(new.pop(), lines=True)
    canonical = pd.read_json(ROOT / "data/pipeline" / canonical_path, lines=True)
    # Both files are serialized JSONL; compare contents, not export timestamps.
    pd.testing.assert_frame_equal(actual, canonical, check_dtype=False, rtol=1e-9, atol=1e-7)
    result = {"notebook": path.name, "executed_cells": executed,
              "rows": len(actual), "columns": len(actual.columns), "status": "PASS"}
    print("PASS: notebook export matches locked DVC output", json.dumps(result), flush=True)
    return result


def compare_baseline() -> dict:
    import pandas as pd
    from hydrosight.features import feature_engineering as features
    from hydrosight.preprocessing.spatial_relationships import (
        assign_pipes_to_grid, aggregate_pipe_features,
    )

    grid = features.load_spatial_grid()
    # Independent reference calculation is confined to this explicit validation.
    pairs = assign_pipes_to_grid(features.load_processed_data("pipes"), grid)
    aggregated = aggregate_pipe_features(pairs, grid)
    baseline = set(aggregated["cell_id"].dropna())
    canonical = features.select_pipe_sectors(features.load_sector_summary(), grid)
    only_baseline, only_canonical = baseline - canonical, canonical - baseline
    result = {"baseline_sectors": len(baseline), "canonical_sectors": len(canonical),
              "baseline_only": len(only_baseline), "canonical_only": len(only_canonical)}
    print("Spatial baseline comparison:", json.dumps(result), flush=True)
    if only_baseline or only_canonical:
        raise AssertionError(
            f"Baseline sector mismatch: baseline only={sorted(only_baseline)[:20]}, "
            f"canonical only={sorted(only_canonical)[:20]}"
        )
    history = pd.read_csv(
        ROOT / "data/pipeline/break_history/breaks_by_sector_month.csv", parse_dates=["month"]
    )
    study = history.loc[history["month"].dt.year.between(2016, 2025)]
    features.print_historical_baseline(study, canonical)
    return result


def verify_weather_features() -> dict:
    """Check real reference coverage and the exclusion of unavailable temperatures."""
    import pandas as pd
    from hydrosight.features import feature_engineering as features

    history = pd.read_csv(
        ROOT / "data/pipeline/break_history/breaks_by_sector_month.csv", parse_dates=["month"]
    )
    grid = features.load_spatial_grid()
    targets = features.build_target_variable(grid, history)
    references = targets["reference_date"].unique()
    weather = features.load_processed_data("weather")
    result = features.aggregate_weather_features(weather, references)
    assert result["reference_date"].is_unique
    assert set(result["reference_date"]) == set(pd.to_datetime(references))
    missing_columns = [c for c in result if c.endswith("_missing_days_last_30d")]
    assert result[missing_columns].ge(0).all().all()
    assert result[missing_columns].le(30).all().all()

    # Change unavailable observations in each reference window. None may
    # change its features, including freeze-thaw counts. Test-only copies
    # are never saved or used as operational inputs.
    dates = pd.to_datetime(weather["date"])
    affected_references = 0
    excluded_measurements = 0
    for reference in result["reference_date"]:
        changed = weather.copy()
        affected = 0
        window = dates.ge(reference - pd.Timedelta(days=30)) & dates.lt(reference)
        for column in ("temp_mean_c", "temp_min_c", "temp_max_c"):
            available = pd.to_datetime(weather[f"{column}_available_date"])
            unavailable = window & available.ge(reference) & weather[column].notna()
            affected += int(unavailable.sum())
            changed.loc[unavailable, column] += 1000
        if affected:
            affected_references += 1
            excluded_measurements += affected
            actual = features.aggregate_weather_features(changed, [reference])
            expected = result.loc[result["reference_date"].eq(reference)].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, expected)

    features.print_weather_summary(result)
    report = {
        "reference_dates": len(result),
        "first_reference": str(result["reference_date"].min().date()),
        "last_reference": str(result["reference_date"].max().date()),
        "feature_columns": len(result.columns) - 1,
        "affected_reference_windows": affected_references,
        "excluded_temperature_measurements": excluded_measurements,
        "missing_aggregates": int(result.isna().sum().sum()),
    }
    print("PASS: real weather feature coverage and availability", json.dumps(report), flush=True)
    return report


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from hydrosight.eda.notebook_runtime import assert_checkout
    from hydrosight.source_snapshots import approved_sources

    os.chdir(ROOT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert_checkout(ROOT, commit)
    # A strict pull is performed by the workflow. Never regenerate stale outputs here.
    status = json.loads(subprocess.check_output(["dvc", "status", "--json"], text=True))
    if status:
        raise RuntimeError(f"DVC inputs or outputs are not current: {status}")
    approved = approved_sources(ROOT, verify_files=True)
    print("Git commit:", commit)
    print("Headless mode: skip Colab setup/browser download and external basemap tiles only.")
    results = []
    failures = []
    for name in DATASETS:
        try:
            results.append(run_notebook(NOTEBOOKS / name, approved, commit))
        except Exception as error:
            import traceback
            traceback.print_exc()
            failures.append({"notebook": name, "error": str(error)})
    baseline = None
    try:
        baseline = compare_baseline()
    except Exception as error:
        import traceback
        traceback.print_exc()
        failures.append({"notebook": "spatial baseline", "error": str(error)})
    weather = None
    try:
        weather = verify_weather_features()
    except Exception as error:
        import traceback
        traceback.print_exc()
        failures.append({"notebook": "weather features", "error": str(error)})
    assert_checkout(ROOT, commit)
    final_status = json.loads(subprocess.check_output(["dvc", "status", "--json"], text=True))
    if final_status:
        raise RuntimeError(f"Validation modified operational data: {final_status}")
    report = {"commit": commit, "notebooks": results, "baseline": baseline, "weather_features": weather, "failures": failures}
    print("REAL_DATA_PARITY_RESULT", json.dumps(report), flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("### Real-data notebook and baseline validation\n\n")
            stream.write("| Notebook | Executed cells | Rows | Columns | Result |\n")
            stream.write("|---|---:|---:|---:|---|\n")
            for row in results:
                stream.write(f"| {row['notebook']} | {row['executed_cells']} | {row['rows']} | {row['columns']} | PASS |\n")
            for failure in failures:
                stream.write(f"| {failure['notebook']} | — | — | — | FAIL |\n")
            stream.write("\nBaseline: " + json.dumps(baseline) + "\n")
            stream.write("\nWeather features: " + json.dumps(weather) + "\n")
    if failures:
        raise SystemExit(f"{len(failures)} real-data checks failed; inspect the cell-level tracebacks.")


if __name__ == "__main__":
    main()
