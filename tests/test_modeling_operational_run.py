"""Operational orchestration tests: temporary data, no real training or server."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from hydrosight.modeling import config, data_preparation, evaluation, operational, training
from test_modeling_operational_calendar import panel_and_report
from test_modeling_operational_baselines import fixture


class TestOperationalRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.report = panel_and_report()
        _, _, cls.history = fixture()
        calendar = data_preparation.build_operational_calendar(cls.panel, cls.report)
        validation = data_preparation.prepare_operational_folds(cls.panel, calendar)[5]
        scores = {
            name: {fold: np.linspace(0, 1, len(rows)) for fold, rows in validation.items()}
            for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE)
        }
        cls.results = evaluation.evaluate_operational_candidates(
            validation, cls.history, calendar, scores, n_bootstrap=20)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        self.bundle = Path(self.temp.name) / "bundle"
        paths = [self.root / name for name in operational.INPUTS]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.panel.to_parquet(paths[0])
        paths[1].write_text(json.dumps(self.report))
        self.history.to_csv(paths[2], index=False)
        paths[3].write_text("test lock")
        self.before = operational._input_hashes(self.root)
        source = patch.object(operational, "_source_metadata", return_value={
            "git_commit": "a" * 40, "git_dirty": False, "source_sha256": {},
        })
        source.start()
        self.addCleanup(source.stop)
        env = patch.object(operational, "_environment", return_value={"python": "test"})
        env.start()
        self.addCleanup(env.stop)
        comparison = patch.object(training, "compare_operational_candidates",
                                  return_value=self.results)
        self.fit = comparison.start()
        self.addCleanup(comparison.stop)

    def prepare(self):
        return operational.prepare_operational_run(self.root, self.bundle,
                                                   n_bootstrap=20, seed=42)

    def test_prepares_once_and_preserves_inputs(self):
        manifest = self.prepare()
        self.fit.assert_called_once()
        self.assertEqual(self.fit.call_args.kwargs,
                         {"device": "cpu", "n_bootstrap": 20, "seed": 42})
        self.assertEqual(operational.verify_bundle(self.bundle), manifest)
        self.assertEqual(operational._input_hashes(self.root), self.before)
        decision = json.loads((self.bundle / "selection.json").read_text())
        self.assertIsNone(decision["eligible_candidate"])
        self.assertFalse(decision["production_approved"])
        provenance = json.loads((self.bundle / "provenance.json").read_text())
        self.assertEqual(provenance["input_sha256"], self.before)
        self.assertEqual(len(provenance["candidates"][config.FINAL_PRIMARY]["features"]), 20)
        self.assertEqual(len(provenance["candidates"][config.FINAL_REFERENCE]["features"]), 21)
        self.assertEqual(len(json.loads((self.bundle / "folds.json").read_text())), 24)
        pd.testing.assert_frame_equal(
            pd.read_parquet(self.bundle / "ranked.parquet"), self.results[0].reset_index(drop=True))
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.fit.assert_called_once()

    def test_failure_is_not_a_completed_bundle(self):
        self.fit.side_effect = RuntimeError("fit failure")
        with self.assertRaisesRegex(RuntimeError, "fit failure"):
            self.prepare()
        self.assertFalse(self.bundle.exists())

    def test_changed_inputs_abort(self):
        def change(*args, **kwargs):
            (self.root / "dvc.lock").write_text("changed")
            return self.results
        self.fit.side_effect = change
        with self.assertRaisesRegex(RuntimeError, "Inputs or source changed"):
            self.prepare()
        self.assertFalse(self.bundle.exists())

    def test_publish_is_idempotent_and_never_registers(self):
        manifest = self.prepare()
        identity = manifest["execution_id"]
        tracker = MagicMock()
        tracker.find_import.return_value = None
        tracker.get_or_create_experiment.return_value = "3"
        tracker.run.return_value.__enter__.return_value = "run-1"
        with patch.object(operational, "_tracking", return_value=("hydrosight.import_id", lambda _: tracker)):
            result = operational.publish_operational_run(self.bundle, verified_execution_id=identity)
            self.assertEqual(result, ("run-1", True))
            tracker.get_or_create_experiment.assert_called_with(operational.EXPERIMENT)
            self.assertEqual(tracker.log_artifact.call_count, 7)
            self.assertEqual(tracker.log_metrics.call_count, 4)
            self.assertEqual(tracker.run.call_args.kwargs["tags"]["hydrosight.production_approved"], "false")
            self.assertIn("RF_E13.max_depth", tracker.log_parameters.call_args.args[1])
            tracker.register_model.assert_not_called()
            tracker.find_import.return_value = SimpleNamespace(
                info=SimpleNamespace(status="FINISHED", run_id="run-1"),
                data=SimpleNamespace(tags={"hydrosight.evidence_sha256": identity}),
            )
            self.assertEqual(operational.publish_operational_run(
                self.bundle, verified_execution_id=identity), ("run-1", False))
            tracker.run.assert_called_once()
        self.fit.assert_called_once()

    def test_failed_previous_publication_requires_review(self):
        identity = self.prepare()["execution_id"]
        tracker = MagicMock()
        tracker.find_import.return_value = SimpleNamespace(info=SimpleNamespace(status="FAILED"))
        with patch.object(operational, "_tracking", return_value=("tag", lambda _: tracker)):
            with self.assertRaisesRegex(RuntimeError, "manual review"):
                operational.publish_operational_run(self.bundle, verified_execution_id=identity)
        tracker.run.assert_not_called()

    def test_corrupt_evidence_or_wrong_review_id_does_not_connect(self):
        identity = self.prepare()["execution_id"]
        with patch.object(operational, "_tracking") as factory:
            with self.assertRaisesRegex(ValueError, "Execution ID"):
                operational.publish_operational_run(self.bundle, verified_execution_id="0" * 64)
            (self.bundle / "selection.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "integrity"):
                operational.publish_operational_run(self.bundle, verified_execution_id=identity)
            factory.assert_not_called()
        self.fit.assert_called_once()

    def test_unexpected_file_rejected(self):
        self.prepare()
        (self.bundle / "extra").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            operational.verify_bundle(self.bundle)
