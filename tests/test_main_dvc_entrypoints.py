"""Regression contracts for the canonical HYDROSIGHT DVC command entry points.

Only automated tests use temporary or synthetic values. Production processing
continues to read the existing real-data DVC dependencies.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from hydrosight import main as app
from hydrosight.preprocessing import break_history, spatial_relationships


def test_break_history_command_forwards_existing_contract(capsys):
    args = argparse.Namespace(
        water_breaks=Path("breaks.jsonl"),
        grid=Path("grid.geojson"),
        grid_manifest=Path("manifest.json"),
        output_dir=Path("history"),
    )
    with patch.object(
        break_history, "build_and_save_break_history", return_value={"grid_cells": 2}
    ) as build:
        app.run_break_history(args)

    build.assert_called_once_with(
        args.water_breaks, args.grid, args.grid_manifest, args.output_dir
    )
    assert "grid_cells: 2" in capsys.readouterr().out


def test_spatial_relationships_command_forwards_existing_contract(capsys):
    args = argparse.Namespace(
        pipes=Path("pipes.jsonl"),
        breaks=Path("breaks.jsonl"),
        grid=Path("grid.geojson"),
        manifest=Path("manifest.json"),
        history_dir=Path("history"),
        output=Path("sector_summary.jsonl"),
    )
    with patch.object(
        spatial_relationships, "export_sector_summary", return_value=3615
    ) as export:
        app.run_spatial_relationships(args)

    export.assert_called_once_with(
        args.pipes,
        args.breaks,
        args.grid,
        args.manifest,
        args.history_dir,
        args.output,
    )
    assert "Saved 3,615 sectors" in capsys.readouterr().out


def test_break_history_cli_uses_existing_module_defaults():
    with patch.object(app, "run_break_history") as run, patch.object(
        sys, "argv", ["hydrosight", "break-history"]
    ):
        app.main()

    args = run.call_args.args[0]
    assert args.water_breaks == break_history.WATER_BREAKS_PATH
    assert args.grid == break_history.GRID_PATH
    assert args.grid_manifest == break_history.GRID_MANIFEST_PATH
    assert args.output_dir == break_history.OUTPUT_DIR


def test_spatial_relationships_cli_accepts_existing_required_arguments():
    argv = [
        "hydrosight",
        "spatial-relationships",
        "--pipes", "pipes.jsonl",
        "--breaks", "breaks.jsonl",
        "--grid", "grid.geojson",
        "--manifest", "manifest.json",
        "--history-dir", "history",
        "--output", "summary.jsonl",
    ]
    with patch.object(app, "run_spatial_relationships") as run, patch.object(
        sys, "argv", argv
    ):
        app.main()

    args = run.call_args.args[0]
    assert args.pipes == Path("pipes.jsonl")
    assert args.breaks == Path("breaks.jsonl")
    assert args.grid == Path("grid.geojson")
    assert args.manifest == Path("manifest.json")
    assert args.history_dir == Path("history")
    assert args.output == Path("summary.jsonl")


def test_dvc_commands_point_to_main_without_duplicate_stage_implementations():
    dvc = (Path(__file__).resolve().parents[1] / "dvc.yaml").read_text(
        encoding="utf-8"
    )
    assert "python -m hydrosight.main preprocess" in dvc
    assert "python -m hydrosight.main break-history" in dvc
    assert "python -m hydrosight.main spatial-relationships" in dvc
    assert "python -m hydrosight.preprocessing.break_history" not in dvc
    assert "python -m hydrosight.preprocessing.spatial_relationships" not in dvc
    import re

    for stage in ("break_history:", "spatial_relationships:"):
        match = re.search(
            rf"(?ms)^  {stage}\n(.*?)(?=^  [a-z_]+:|\Z)",
            dvc,
        )
        assert match is not None, f"Missing DVC stage: {stage}"
        assert "      - src/hydrosight/main.py" in match.group(1)


def test_feature_engineering_cli_delegates_to_canonical_module():
    from hydrosight.features import feature_engineering

    with patch.object(feature_engineering, "main") as build, patch.object(
        sys, "argv", ["hydrosight", "feature-engineering"]
    ):
        app.main()
    build.assert_called_once_with()


def test_feature_engineering_dvc_contract():
    import yaml

    root = Path(__file__).resolve().parents[1]
    stages = yaml.safe_load((root / "dvc.yaml").read_text())["stages"]
    assert {"preprocess", "break_history", "spatial_relationships", "feature_engineering"}.issubset(stages)
    stage = stages["feature_engineering"]
    assert stage["cmd"] == "PYTHONPATH=src python -m hydrosight.main feature-engineering"
    assert stage["outs"] == ["data/pipeline/feature_engineering"]
    assert {
        "src/hydrosight/main.py",
        "src/hydrosight/features/feature_engineering.py",
        "src/hydrosight/source_snapshots.py",
        "requirements-eda.txt",
        "data/processed/spatial_grid.geojson",
        "data/processed/spatial_grid_manifest.json",
        "data/pipeline/preprocessed/weather.jsonl",
        "data/pipeline/preprocessed/hospitals.jsonl",
        "data/pipeline/preprocessed/schools.jsonl",
        "data/pipeline/break_history/breaks_by_sector_month.csv",
        "data/pipeline/spatial_relationships/sector_summary.jsonl",
    }.issubset(stage["deps"])
    acquisition_reports = {
        path for path in stages["preprocess"]["deps"]
        if path.startswith(("reports/download_manifest_", "reports/download_weather_history_"))
    }
    assert acquisition_reports.issubset(stage["deps"])
    assert "dvc.lock" not in stage["deps"]
    assert "/feature_engineering" in (root / "data/pipeline/.gitignore").read_text().splitlines()


def test_feature_outputs_are_not_tracked_by_git():
    import subprocess

    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "data/pipeline/feature_engineering/"],
        cwd=root, text=True,
    )
    assert not tracked.strip(), "Feature artifacts belong to DVC, not Git"
