"""Validate implemented features and, when needed, EDA against reviewed DVC outputs.

Run after a strict DVC pull, in a clean checkout. No new source extraction,
production output writes, or simulated production records are permitted.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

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


def publication_pending(status: dict) -> bool:
    """Defer automatic audits only for known changed pipeline dependencies.

    Missing or changed outputs and unknown status categories must not be
    mistaken for a reviewed publication in progress.
    """
    stages = {"preprocess", "break_history", "spatial_relationships", "feature_engineering", "feature_engineering_v4"}
    return bool(status) and all(
        name in stages and isinstance(changes, list) and bool(changes)
        and all(
            change == "changed command"
            or (
                isinstance(change, dict)
                and set(change) == {"changed deps"}
                and bool(change["changed deps"])
                and all(value in {"modified", "new"} for value in change["changed deps"].values())
            )
            for change in changes
        )
        for name, changes in status.items()
    )


def select_scope(changed_paths: list[str]) -> str:
    """Only proven feature-only changes may skip the notebook audit."""
    def feature_only(path: str) -> bool:
        return (
            path.startswith("src/hydrosight/features/")
            or (path.startswith("tests/test_feature_") and path.endswith(".py"))
            or (path.startswith(("docs/", "document_confluence/")) and path.endswith(".md"))
            or path == "README.md"
        )

    return "features" if (
        any(path.startswith("src/hydrosight/features/") for path in changed_paths)
        and all(feature_only(path) for path in changed_paths)
    ) else "all"


def resolve_scope(commit: str, before: str, ref: str) -> str:
    """Compare the whole push, not just its last commit. Fail closed to a full audit."""
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", before or "") or before == "0" * 40:
            # A new branch can be compared with main only when it contains
            # the current main commit. Divergent or unavailable history is unsafe.
            if ref == "refs/heads/main" or not ref.startswith("refs/heads/"):
                return "all"
            main = subprocess.check_output(
                ["git", "rev-parse", "refs/remotes/origin/main"], text=True
            ).strip()
            ancestor = subprocess.check_output(
                ["git", "merge-base", commit, main], text=True
            ).strip()
            if ancestor != main:
                return "all"
            before = main
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", before, commit],
            text=True,
        ).split("\0")
        return select_scope([path for path in changed if path])
    except (subprocess.CalledProcessError, OSError):
        return "all"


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
        "__name__": "__main__", "candidate_root": ROOT, "ROOT_DIR": ROOT, "repo_path": ROOT,
        "repo_commit": commit, "approved": approved,
        "assert_checkout": assert_checkout, "json": json,
        "datetime": datetime, "timezone": timezone, "display": display,
    }
    notebook = json.loads(path.read_text(encoding="utf-8"))
    bootstrap = scientific_setup = preparation = executed = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("# Initialize the HYDROSIGHT checkout"):
            bootstrap += 1
            continue
        if source.startswith("from hydrosight.eda.candidate_notebook import"):
            # The worker setup is now separate from the standalone host bootstrap.
            scientific_setup += 1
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
    assert bootstrap == scientific_setup == preparation == 1, "Unexpected notebook initialization contract"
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
    return result


def verify_weather_features(weather, result, references) -> dict:
    """Check the actual feature results and exclusion of unavailable temperatures."""
    import pandas as pd
    from hydrosight.features import feature_engineering as features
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

    report = {
        "reference_dates": len(result),
        "first_reference": str(result["reference_date"].min().date()),
        "last_reference": str(result["reference_date"].max().date()),
        "feature_columns": len(result.columns) - 1,
        "affected_reference_windows": affected_references,
        "excluded_temperature_measurements": excluded_measurements,
        "missing_aggregates": int(result.isna().sum().sum()),
        "missing_days": {column: int(result[column].sum()) for column in missing_columns},
        "windows_with_missing_days": {
            column: int(result[column].gt(0).sum()) for column in missing_columns
        },
    }
    print("PASS: real weather feature coverage and availability", json.dumps(report), flush=True)
    return report


def verify_temporal_integrity(df_feature, df_break_history) -> dict:
    """Independent past-window audit extended by Notebook 10; never generate features."""
    import numpy as np
    import pandas as pd

    history = df_break_history.copy()
    history["month"] = pd.to_datetime(history["month"])
    references = pd.to_datetime(df_feature["reference_date"])
    assert not df_feature.empty, "Empty feature dataset"
    assert df_feature[["cell_id", "reference_date"]].notna().all().all()
    assert not df_feature.duplicated(["cell_id", "reference_date"]).any()
    assert references.dt.is_month_start.all() and references.eq(references.dt.normalize()).all()
    assert not history.empty, "Empty break history"
    assert history[["cell_id", "month", "break_count"]].notna().all().all()
    assert history["month"].dt.is_month_start.all() and history["month"].eq(history["month"].dt.normalize()).all()
    assert not history.duplicated(["cell_id", "month"]).any()
    assert np.isfinite(history["break_count"].to_numpy()).all()
    assert history["break_count"].ge(0).all() and (history["break_count"] % 1 == 0).all()
    from hydrosight.features.feature_engineering import HISTORICAL_WINDOWS

    lookup = history.set_index(["cell_id", "month"])["break_count"]
    monthly = {
        offset: lookup.reindex(pd.MultiIndex.from_arrays([
            df_feature["cell_id"], references + pd.DateOffset(months=offset)
        ]), fill_value=0).to_numpy()
        for offset in range(-max(HISTORICAL_WINDOWS), 6)
    }
    expected = {
        f"breaks_last_{window}m": sum(monthly[offset] for offset in range(-window, 0))
        for window in HISTORICAL_WINDOWS
    }
    expected["target_6m"] = (sum(monthly[offset] for offset in range(6)) > 0).astype(int)
    differences = {
        column: int(np.count_nonzero(df_feature[column].to_numpy() != values))
        for column, values in expected.items()
    }
    report = {
        "observations": len(df_feature),
        "validated_values": len(df_feature) * len(expected),
        "differences": differences,
        "status": "FAIL" if any(differences.values()) else "PASS",
    }
    print("INDEPENDENT_TEMPORAL_AUDIT", json.dumps(report), flush=True)
    assert report["status"] == "PASS", f"Independent history/target integrity failed: {differences}"
    return report


def verify_features() -> dict:
    """Validate the same results produced by the operational entry point."""
    import numpy as np
    import pandas as pd
    from hydrosight.features import feature_engineering as features

    with TemporaryDirectory(prefix="hydrosight-feature-validation-") as directory:
        temporary = Path(directory)
        run = features.main(output_dir=temporary)
        expected_report = {
            "features": run["feature_checks"],
            "geographic_context": run["geographic_checks"],
            "target_observation": run["target_observation"],
        }
        for folder in (temporary, features.FEATURE_OUTPUT_DIR):
            for key, filename in (
                ("features", "features.parquet"),
                ("geographic_context", "geographic_context.parquet"),
            ):
                actual = pd.read_parquet(folder / filename)
                expected = run[key].reset_index(drop=True)
                pd.testing.assert_index_equal(actual.columns, expected.columns)
                if key == "features" and folder != temporary:
                    # Weather decoding and reduction can change the final bits
                    # of floating point measurements. Keep counts, labels and fresh round trips exact.
                    aggregates = ["temp_mean_last_30d", "temp_min_last_30d", "temp_max_last_30d",
                                  "precip_mm_last_30d", "snow_cm_last_30d"]
                    pd.testing.assert_frame_equal(
                        actual[aggregates], expected[aggregates], check_exact=False,
                        rtol=0, atol=1e-12,
                    )
                    actual = actual.drop(columns=aggregates)
                    expected = expected.drop(columns=aggregates)
                if key == "geographic_context" and folder != temporary:
                    # Permit only floating point roundoff in historical lengths.
                    # The published lengths are in metres, separate from model inputs.
                    lengths = actual["pipe_length_m"]
                    reference = expected["pipe_length_m"]
                    assert lengths.dtype == reference.dtype
                    np.testing.assert_array_max_ulp(lengths.to_numpy(), reference.to_numpy(), maxulp=4)
                    actual = actual.drop(columns="pipe_length_m")
                    expected = expected.drop(columns="pipe_length_m")
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            actual_report = json.loads(
                (folder / "validation_report.json").read_text(encoding="utf-8")
            )
            assert actual_report == expected_report, f"Feature report differs: {folder}"
    print("PASS: persisted feature and geographic data match canonical calculations", flush=True)
    target, temporal, weather = run["target"], run["temporal"], run["weather"]
    keys = ["cell_id", "reference_date"]
    references = pd.DatetimeIndex(target["reference_date"].unique()).sort_values()
    eligible = run["pipe_sector_ids"]
    assert not target.empty, "Empty target"
    assert not target[keys].isna().any().any(), "Missing target keys"
    assert not target.duplicated(keys).any(), "Duplicate target keys"
    assert set(target["cell_id"]) == eligible, "Target sector population mismatch"
    assert target["target_6m"].isin([0, 1]).all(), "Invalid target labels"
    assert references.equals(pd.date_range(references.min(), references.max(), freq="MS")), "Missing reference months"
    assert len(target) == len(eligible) * len(references), "Incomplete sector-month target"
    assert not temporal[keys].isna().any().any(), "Missing temporal keys"
    assert pd.MultiIndex.from_frame(target[keys]).sort_values().equals(
        pd.MultiIndex.from_frame(temporal[keys]).sort_values()
    ), "Temporal keys do not match target keys"

    temporal_checks = run["temporal_checks"]
    assert all(temporal_checks[k] == 0 for k in (
        "duplicate_keys", "missing_values", "negative_values", "invalid_windows"
    )), temporal_checks
    columns = list(features.TEMPORAL_COLUMNS)
    assert set(temporal.columns) == set(keys + columns), "Unexpected temporal columns"
    assert np.isfinite(temporal[columns].to_numpy()).all(), "Non-finite temporal values"
    assert all(pd.api.types.is_integer_dtype(temporal[c]) for c in columns), "Non-integer break counts"
    # Compare the reviewed persisted feature dataset against independent sector-month
    # lookups, rather than calling the production rolling/shift calculation again.
    temporal_integrity = verify_temporal_integrity(
        pd.read_parquet(features.FEATURE_OUTPUT_DIR / "features.parquet"),
        pd.read_csv(ROOT / "data/pipeline/break_history/breaks_by_sector_month.csv"),
    )
    weather_report = verify_weather_features(run["weather_input"], weather, references)
    geographic = run["geographic_context"]
    geographic_columns = ["cell_id", "pipe_length_m", "hospital_count", "school_count"]
    assert list(geographic.columns) == geographic_columns, "Unexpected geographic context columns"
    assert len(geographic) == run["grid_sectors"], "Incomplete geographic context"
    assert geographic["cell_id"].is_unique and geographic["cell_id"].notna().all()
    assert set(geographic.loc[geographic["pipe_length_m"].gt(0), "cell_id"]) == eligible
    assert not geographic.isna().any().any(), "Missing geographic context values"
    assert np.isfinite(geographic[geographic_columns[1:]].to_numpy()).all()
    assert geographic[geographic_columns[1:]].ge(0).all().all()
    geographic_report = {
        "sector_rows": len(geographic),
        "current_pipe_length_m": float(geographic["pipe_length_m"].sum()),
        "services": run["geographic_checks"],
    }
    for name, details in geographic_report["services"].items():
        counts = geographic[f"{name}_count"]
        assert pd.api.types.is_integer_dtype(counts)
        assert int(counts.sum()) == details["sector_memberships"]
        assert int(counts.gt(0).sum()) == details["sectors_with_service"]
        assert details["assigned_records"] + details["unassigned_records"] == details["source_records"]
        assert details["assigned_records"] <= details["sector_memberships"]
        assert details["multi_sector_records"] <= details["assigned_records"]
    positives = int(target["target_6m"].sum())
    return {
        "grid_sectors": run["grid_sectors"],
        "eligible_sectors": len(eligible),
        "target_rows": len(target),
        "target_positive": positives,
        "target_negative": len(target) - positives,
        "target_positive_rate": positives / len(target),
        "target_duplicate_keys": int(target.duplicated(keys).sum()),
        "reference_dates": len(references),
        "first_reference": str(references.min().date()),
        "last_reference": str(references.max().date()),
        "baseline": run["baseline"],
        "temporal": {**temporal_checks, "feature_columns": len(columns)},
        "weather": weather_report,
        "independent_temporal_integrity": temporal_integrity,
        "geographic_context": geographic_report,
        "consolidated": run["feature_checks"],
        "persistence": "PASS",
    }


def render_summary(report: dict) -> str:
    """Render only measured results; skipped checks are never reported as passed."""
    scope = report["scope"]
    lines = [
        "## HYDROSIGHT real-data validation", "",
        f"- Commit: `{report['commit']}`",
        f"- Scope: **{scope}**",
        f"- Result: **{'FAIL' if report['failures'] else 'PASS'}**", "",
        "### EDA notebook equivalence", "",
    ]
    if scope == "features":
        lines.append("**SKIPPED** — feature-only validation; notebooks were not executed.")
    else:
        lines.extend([
            "| Notebook | Executed cells | Rows | Columns | Result |",
            "|---|---:|---:|---:|---|",
        ])
        for row in report["notebooks"]:
            lines.append(f"| {row['notebook']} | {row['executed_cells']} | {row['rows']} | {row['columns']} | PASS |")
        for failure in report["failures"]:
            if failure["check"] in DATASETS:
                lines.append(f"| {failure['check']} | — | — | — | FAIL |")
    lines.extend(["", "### Independent spatial equivalence", ""])
    spatial = report["spatial_equivalence"]
    if spatial is not None:
        lines.extend([
            "| Metric | Value |", "|---|---:|",
            f"| Independently calculated sectors | {spatial['baseline_sectors']:,} |",
            f"| Canonical sectors | {spatial['canonical_sectors']:,} |",
            f"| Independent only | {spatial['baseline_only']:,} |",
            f"| Canonical only | {spatial['canonical_only']:,} |",
        ])
    elif scope == "features":
        lines.append("**SKIPPED** — independent pipe geometry recalculation not requested.")
    else:
        lines.append("**FAIL** — see failure details below.")
    lines.extend(["", "### Feature Engineering — implemented calculations", ""])
    feature = report["features"]
    if feature is not None:
        temporal, weather = feature["temporal"], feature["weather"]
        metrics = [
            ("Grid sectors", f"{feature['grid_sectors']:,}"),
            ("Eligible sectors", f"{feature['eligible_sectors']:,}"),
            ("Reference dates", f"{feature['reference_dates']:,}"),
            ("First reference", feature["first_reference"]),
            ("Last reference", feature["last_reference"]),
            ("Target rows", f"{feature['target_rows']:,}"),
            ("Positive targets", f"{feature['target_positive']:,}"),
            ("Negative targets", f"{feature['target_negative']:,}"),
            ("Positive target rate", f"{feature['target_positive_rate']:.2%}"),
            ("Duplicate target keys", feature["target_duplicate_keys"]),
            ("Temporal feature rows", f"{temporal['rows']:,}"),
            ("Temporal feature columns", temporal["feature_columns"]),
            ("Duplicate temporal keys", temporal["duplicate_keys"]),
            ("Missing temporal values", temporal["missing_values"]),
            ("Negative temporal values", temporal["negative_values"]),
            ("Invalid temporal windows", temporal["invalid_windows"]),
            ("Weather feature rows", weather["reference_dates"]),
            ("Weather feature columns", weather["feature_columns"]),
            ("Unavailable temperatures excluded", weather["excluded_temperature_measurements"]),
            ("Affected reference windows", weather["affected_reference_windows"]),
            ("Missing weather aggregates", weather["missing_aggregates"]),
        ]
        lines.extend(["| Metric | Value |", "|---|---:|"])
        lines.extend(f"| {label} | {value} |" for label, value in metrics)
        temporal_integrity = feature.get("independent_temporal_integrity")
        if temporal_integrity is not None:
            lines.extend(["", "### Independent temporal audit — notebook 08 section 8.7", "",
                          f"- Observations: {temporal_integrity['observations']:,}",
                          f"- Validated values: {temporal_integrity['validated_values']:,}",
                          f"- Result: **{temporal_integrity['status']}**",
                          "", "| Variable | Differences |", "|---|---:|"])
            lines.extend(f"| {column} | {count} |" for column, count in temporal_integrity["differences"].items())
        baseline = feature["baseline"]
        lines.extend([
            "", "### Historical baseline", "",
            f"Priority sectors: {baseline['priority_sectors']:,} (ranked on 2016–2023).", "",
            "| Year | Captured breaks | Observed breaks | Capture rate |",
            "|---|---:|---:|---:|",
        ])
        for year in baseline["years"]:
            rate = year["capture_rate"]
            display = f"{rate:.1%}" if rate is not None else "N/A"
            lines.append(f"| {year['year']} | {year['captured_breaks']} | {year['observed_breaks']} | {display} |")
        lines.extend([
            "", "### Weather coverage — 30-day windows", "",
            "| Missing-day indicator | Total missing days across windows | Affected windows |",
            "|---|---:|---:|",
        ])
        for column, count in weather["missing_days"].items():
            lines.append(f"| {column} | {count} | {weather['windows_with_missing_days'][column]} |")
        context = feature["geographic_context"]
        lines.extend([
            "", "### Current geographic context — not historical ML predictors", "",
            f"- Sectors: {context['sector_rows']:,}",
            f"- Current pipe length: {context['current_pipe_length_m']:,.2f} m", "",
            "| Service | Source records | Assigned | Unassigned | Multi-sector records | Sector memberships | Sectors with service |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, details in context["services"].items():
            lines.append(
                f"| {name} | {details['source_records']} | {details['assigned_records']} | "
                f"{details['unassigned_records']} | {details['multi_sector_records']} | "
                f"{details['sector_memberships']} | {details['sectors_with_service']} |"
            )
        consolidated = feature["consolidated"]
        lines.extend([
            "", "### Consolidated feature artifacts", "",
            f"- Validation: **{consolidated['status']}**",
            f"- Dataset: {consolidated['rows']:,} rows × {consolidated['columns']} columns",
            f"- Predictors: {consolidated['predictor_columns']}",
            f"- Persisted Parquet and JSON equivalence: **{feature['persistence']}**",
        ])
    else:
        lines.append("**FAIL** — feature validation did not complete.")
    lines.extend(["", "### Input and workspace integrity", "",
                  f"**{report['integrity']}** — approved source bytes and DVC status checked before execution; checkout and DVC status checked afterwards."])
    if report["failures"]:
        lines.extend(["", "### Failed checks", ""])
        lines.extend(f"- {failure['check']}: {failure['error']}" for failure in report["failures"])
    return "\n".join(lines) + "\n"


def main(scope: str = "all") -> None:
    from hydrosight.eda.notebook_runtime import assert_checkout
    from hydrosight.source_snapshots import approved_sources

    os.chdir(ROOT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if scope == "auto":
        scope = resolve_scope(commit, os.environ.get("PUSH_BEFORE", ""), os.environ.get("GITHUB_REF", ""))
    if scope not in {"all", "features"}:
        raise ValueError(f"Unknown validation scope: {scope}")
    print(f"Git commit: {commit}\nValidation scope: {scope}", flush=True)
    report = {"commit": commit, "scope": scope, "notebooks": [],
              "spatial_equivalence": None, "features": None, "integrity": "FAIL", "failures": []}

    def check(name, action):
        try:
            return action()
        except Exception as error:
            import traceback
            traceback.print_exc()
            report["failures"].append({"check": name, "error": str(error)})
            return None

    def reviewed_data_status():
        """Check the same DVC targets retrieved by the data-only workflow."""
        command = 'source scripts/dvc_data_targets.sh; dvc status --json "${DATA_TARGETS[@]}"'
        return json.loads(subprocess.check_output(
            ["bash", "-euo", "pipefail", "-c", command], cwd=ROOT, text=True,
        ))

    def validate_inputs():
        assert_checkout(ROOT, commit)
        status = reviewed_data_status()
        if status:
            raise RuntimeError(f"DVC inputs or outputs are not current: {status}")
        return approved_sources(ROOT, verify_files=True)

    approved = check("Approved DVC inputs", validate_inputs)
    if approved is not None:
        if scope == "all":
            import matplotlib
            matplotlib.use("Agg")
            print("Headless mode: skip Colab setup/browser download and external basemap tiles only.")
            for name in DATASETS:
                result = check(name, lambda: run_notebook(NOTEBOOKS / name, approved, commit))
                if result is not None:
                    report["notebooks"].append(result)
            report["spatial_equivalence"] = check("Independent spatial equivalence", compare_baseline)
        else:
            print("SKIPPED: notebook execution and independent pipe geometry recalculation.", flush=True)
        report["features"] = check("Feature Engineering", verify_features)

        def validate_final_status():
            assert_checkout(ROOT, commit)
            final_status = reviewed_data_status()
            if final_status:
                raise RuntimeError(f"Validation modified operational data: {final_status}")
            return "PASS"

        report["integrity"] = check("Final workspace and DVC integrity", validate_final_status) or "FAIL"

    print("REAL_DATA_PARITY_RESULT", json.dumps(report), flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(render_summary(report))
    if report["failures"]:
        raise SystemExit(f"{len(report['failures'])} real-data checks failed; inspect the tracebacks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["all", "features", "auto"], default="all")
    main(parser.parse_args().scope)
