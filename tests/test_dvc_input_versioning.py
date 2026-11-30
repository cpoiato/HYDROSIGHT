"""Regression tests for DVC-only boundary reads and explicit acquisition versioning."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hydrosight.preprocessing import hospitals, pipes, schools


@pytest.mark.parametrize("module,processor", [
    (pipes, pipes.process_pipes),
    (hospitals, hospitals.process_hospitals),
    (schools, schools.process_schools),
])
def test_preprocessing_requires_saved_boundary(monkeypatch, tmp_path, module, processor):
    monkeypatch.setattr(module, "load_saved_boundary", lambda: None)
    with pytest.raises(FileNotFoundError, match="dvc pull data/processed/calgary_boundary.geojson.dvc"):
        processor(tmp_path / "source.jsonl", output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.fixture
def acquisition(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "download_calgary_data.py"
    spec = importlib.util.spec_from_file_location("calgary_acquisition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RAW", tmp_path / "data" / "raw")
    module.RAW.mkdir(parents=True)
    (tmp_path / "data" / "raw.dvc").touch()
    return module


def test_acquisition_requires_clean_raw_snapshot(acquisition, monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps({"data/raw.dvc": ["changed"]})))
    monkeypatch.setattr(acquisition.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="differ from the recorded DVC snapshot"):
        acquisition.require_clean_dvc_raw()
    assert run.call_args.args[0] == [sys.executable, "-m", "dvc", "status", "--json", "data/raw.dvc"]


def test_acquisition_versions_raw_without_publishing(acquisition, monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout="{}"))
    monkeypatch.setattr(acquisition.subprocess, "run", run)
    acquisition.require_clean_dvc_raw()
    acquisition.version_raw_data()
    assert run.call_count == 2
    assert run.call_args.args[0] == [sys.executable, "-m", "dvc", "add", "data/raw"]
    assert run.call_args.kwargs["check"] is True
