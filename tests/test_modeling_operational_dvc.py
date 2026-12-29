"""Step 4.8 contracts: deterministic local evidence and no automatic publication."""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from hydrosight import main as app
from hydrosight.modeling import config, operational, training
import test_modeling_operational_run as previous

ROOT = Path(__file__).resolve().parents[1]


def test_dvc_stage_contract():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    stage = stages["operational_training"]
    assert stage["cmd"] == "PYTHONPATH=src python -m hydrosight.main operational-training"
    assert set(stage["deps"]) == set(operational.INPUTS[:-1]) | set(operational.DVC_SOURCES)
    assert stage["outs"] == [{operational.DVC_OUTPUT: {"push": False}}]
    assert "dvc.lock" not in stage["deps"]
    for path in operational.DVC_SOURCES:
        assert (ROOT / path).is_file()
    assert "/operational_training.lock" in (ROOT / "data/pipeline/.gitignore").read_text().splitlines()


def test_application_dispatch_delegates_once():
    with patch.object(sys, "argv", ["hydrosight", "operational-training"]), \
         patch.object(operational, "prepare_operational_run",
                      return_value={"execution_id": "test"}) as prepare, \
         patch.object(operational, "publish_operational_run") as publish:
        app.main()
    prepare.assert_called_once_with(app.PROJECT_ROOT, app.PROJECT_ROOT / operational.DVC_OUTPUT,
                                   dvc_managed=True)
    publish.assert_not_called()


def test_data_automation_excludes_operational_stage():
    result = subprocess.check_output(
        ["bash", "-c", 'source scripts/dvc_data_targets.sh; printf "%s\\n" "$DATA_TERMINAL_STAGE" "${DATA_TARGETS[@]}"'],
        cwd=ROOT, text=True).splitlines()
    assert result[0] == "feature_engineering_v4"
    assert set(result[1:]) == {
        "preprocess", "break_history", "spatial_relationships", "feature_engineering", "feature_engineering_v4",
        "data/raw.dvc", "data/processed/calgary_boundary.geojson.dvc",
        "data/processed/spatial_grid.geojson.dvc", "data/processed/spatial_grid_versions.dvc",
    }
    for name in ("verify_dvc_pipeline.sh", "retrieve_reviewed_eda_data.sh", "run_dvc_ci.sh"):
        script = (ROOT / "scripts" / name).read_text()
        assert "source scripts/dvc_data_targets.sh" in script
        for line in script.splitlines():
            if "dvc pull " in line or "dvc push " in line or "dvc status " in line:
                assert '"${DATA_TARGETS[@]}"' in line
    assert 'dvc repro "${repro_args[@]}" "$DATA_TERMINAL_STAGE"' in (
        ROOT / "scripts/verify_dvc_pipeline.sh").read_text()


class TestDvcEvidence(unittest.TestCase):
    """Reuse the existing synthetic panel and mocked fit, not historical data."""

    setUpClass = classmethod(previous.TestOperationalRun.setUpClass.__func__)

    def setUp(self):
        previous.TestOperationalRun.setUp(self)
        self.bundle = self.root / operational.DVC_OUTPUT
        for name in operational.DVC_SOURCES:
            destination = self.root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)

    def prepare_dvc(self):
        return operational.prepare_operational_run(
            self.root, self.bundle, n_bootstrap=20, seed=42, dvc_managed=True)

    def test_dvc_rerun_identical_after_lock_change(self):
        with patch.object(operational, "_git", side_effect=AssertionError("Git is not an input")), \
             patch.object(operational, "_tracking") as tracker:
            first = self.prepare_dvc()
            before = {p.name: p.read_bytes() for p in self.bundle.iterdir()}
            provenance = json.loads(before["provenance.json"])
            self.assertNotIn("git_commit", provenance)
            self.assertNotIn("dvc.lock", provenance["input_sha256"])
            self.assertEqual(provenance["thread_limit"], 1)
            for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE):
                self.assertEqual(provenance["candidates"][name]["parameters"]["n_jobs"], 1)
            self.assertEqual(self.fit.call_args.kwargs["n_jobs"], 1)
            shutil.rmtree(self.bundle)  # DVC removes the old output before a forced reproduction.
            (self.root / "dvc.lock").write_text("updated by DVC")
            second = self.prepare_dvc()
            self.assertEqual(first, second)
            self.assertEqual(before, {p.name: p.read_bytes() for p in self.bundle.iterdir()})
            tracker.assert_not_called()
        self.assertEqual(self.fit.call_count, 2)

    def test_dvc_refuses_overwrite_and_other_paths(self):
        self.prepare_dvc()
        with self.assertRaises(FileExistsError):
            self.prepare_dvc()
        with self.assertRaisesRegex(ValueError, "canonical output"):
            operational.prepare_operational_run(
                self.root, self.root / "not-evidence", dvc_managed=True)
        with self.assertRaisesRegex(ValueError, "CPU"):
            operational.prepare_operational_run(
                self.root, self.bundle, device="cuda", dvc_managed=True)

    def test_input_change_aborts_dvc_evidence(self):
        def change(*args, **kwargs):
            (self.root / operational.INPUTS[1]).write_text("{}")
            return self.results
        self.fit.side_effect = change
        with self.assertRaisesRegex(RuntimeError, "Inputs or source changed"):
            self.prepare_dvc()
        self.assertFalse(self.bundle.exists())

    def test_source_change_aborts_dvc_evidence(self):
        def change(*args, **kwargs):
            (self.root / operational.DVC_SOURCES[-1]).write_text("changed")
            return self.results
        self.fit.side_effect = change
        with self.assertRaisesRegex(RuntimeError, "Inputs or source changed"):
            self.prepare_dvc()
        self.assertFalse(self.bundle.exists())

    def test_explicit_publication_accepts_content_lineage(self):
        manifest = self.prepare_dvc()
        tracker = MagicMock()
        tracker.find_import.return_value = None
        tracker.run.return_value.__enter__.return_value = "run-1"
        with patch.object(operational, "_tracking",
                          return_value=("import_id", lambda _: tracker)):
            self.assertEqual(operational.publish_operational_run(
                self.bundle, verified_execution_id=manifest["execution_id"]), ("run-1", True))
        tags = tracker.run.call_args.kwargs["tags"]
        self.assertEqual(tags["hydrosight.lineage_mode"], "dvc_content")
        self.assertNotIn("hydrosight.git_commit", tags)
        self.assertEqual(tags["hydrosight.production_approved"], "false")
        tracker.register_model.assert_not_called()
        self.fit.assert_called_once()

    def test_gate_failure_remains_a_valid_bundle(self):
        self.prepare_dvc()
        selection = json.loads((self.bundle / "selection.json").read_text())
        self.assertIsNone(selection["eligible_candidate"])
        self.assertFalse(selection["production_approved"])
        operational.verify_bundle(self.bundle)


def test_serial_parameters_do_not_change_frozen_hyperparameters():
    for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE):
        original = config.final_candidate_parameters(name)
        serial = config.final_candidate_parameters(name, n_jobs=1)
        assert serial == {**original, "n_jobs": 1}
        assert config.final_candidate_parameters(name) == original


def test_dvc_dag_and_dry_run_without_training(tmp_path):
    """Exercise DVC itself with disposable synthetic inputs and no remote."""
    import importlib.util
    import os

    import pytest

    if importlib.util.find_spec("dvc") is None:
        pytest.skip("DVC is not installed in the test environment.")
    home = tmp_path / "home"
    home.mkdir()
    env = {
        **os.environ,
        "DVC_NO_ANALYTICS": "1",
        "DVC_SITE_CACHE_DIR": str(tmp_path / "dvc-site-cache"),
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
    }

    def dvc(*args):
        result = subprocess.run(
            [sys.executable, "-m", "dvc", *args], cwd=tmp_path,
            env=env, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        assert result.returncode == 0, result.stdout
        return result.stdout

    dvc("init", "--no-scm")
    shutil.copyfile(ROOT / "dvc.yaml", tmp_path / "dvc.yaml")
    for name in operational.INPUTS[:-1] + operational.DVC_SOURCES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only the dry-run dependency files are required. Never invoke the command.
        path.write_text("synthetic dry-run dependency")
    dag = dvc("dag", "operational_training")
    assert "feature_engineering" in dag
    assert "operational_training" in dag
    dry_run = dvc("repro", "--dry", "--single-item", "operational_training")
    assert "hydrosight.main operational-training" in dry_run
    assert not (tmp_path / operational.DVC_OUTPUT).exists()
    assert not (tmp_path / "dvc.lock").exists()
