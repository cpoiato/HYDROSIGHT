"""Unit tests for the centralized MLflow integration."""

import importlib.util
import os
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from mlflow.exceptions import MlflowException
except ModuleNotFoundError as error:
    if error.name != "mlflow":
        raise
    raise unittest.SkipTest(
        "MLflow tests require the MLOps environment."
    ) from error


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/hydrosight/modeling/tracking.py"
)

SPEC = importlib.util.spec_from_file_location(
    "hydrosight_tracking",
    MODULE_PATH,
)

tracking = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tracking)


class TestTracking(unittest.TestCase):

    def setUp(self):
        patcher = patch("mlflow.MlflowClient")
        self.factory = patcher.start()
        self.addCleanup(patcher.stop)

        self.tracker = tracking.Tracking(
            "http://127.0.0.1:5050"
        )

        self.client = self.factory.return_value

    def test_explicit_tracking_uri(self):
        self.factory.assert_called_once_with(
            tracking_uri="http://127.0.0.1:5050",
            registry_uri="http://127.0.0.1:5050",
        )

    def test_missing_tracking_uri(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                tracking.Tracking()

    def test_reject_local_file_store(self):
        with self.assertRaises(ValueError):
            tracking.Tracking("file:///tmp/mlruns")

    def test_existing_experiment(self):
        self.client.get_experiment_by_name.return_value = (
            SimpleNamespace(
                experiment_id="42",
                lifecycle_stage="active",
            )
        )

        self.assertEqual(
            self.tracker.get_or_create_experiment("HYDROSIGHT"),
            "42",
        )

        self.client.create_experiment.assert_not_called()

    def test_create_experiment(self):
        self.client.get_experiment_by_name.return_value = None
        self.client.create_experiment.return_value = "42"

        self.assertEqual(
            self.tracker.get_or_create_experiment("HYDROSIGHT"),
            "42",
        )

    def test_deleted_experiment_rejected(self):
        self.client.get_experiment_by_name.return_value = (
            SimpleNamespace(
                experiment_id="42",
                lifecycle_stage="deleted",
            )
        )

        with self.assertRaises(ValueError):
            self.tracker.get_or_create_experiment("HYDROSIGHT")

    def test_find_historical_import(self):
        previous = SimpleNamespace(
            info=SimpleNamespace(run_id="previous")
        )

        self.client.search_runs.return_value = [previous]

        self.assertIs(
            self.tracker.find_import("42", "a" * 64),
            previous,
        )

    def test_duplicate_import_rejected(self):
        self.client.search_runs.return_value = [
            object(),
            object(),
        ]

        with self.assertRaises(RuntimeError):
            self.tracker.find_import("42", "a" * 64)

    def test_invalid_import_identifier(self):
        with self.assertRaises(ValueError):
            self.tracker.find_import("42", "invalid")

        self.client.search_runs.assert_not_called()

    def test_successful_run(self):
        self.client.create_run.return_value.info.run_id = "run-1"

        with self.tracker.run("42", "test") as run_id:
            self.assertEqual(run_id, "run-1")

        self.client.set_terminated.assert_called_once_with(
            "run-1",
            status="FINISHED",
        )

    def test_failed_run(self):
        self.client.create_run.return_value.info.run_id = "run-1"

        with self.assertRaises(RuntimeError):
            with self.tracker.run("42", "test"):
                raise RuntimeError("Execution failed.")

        self.client.set_terminated.assert_called_once_with(
            "run-1",
            status="FAILED",
        )

    def test_log_parameters(self):
        self.tracker.log_parameters(
            "run-1",
            {"max_depth": 3},
        )

        entries = self.client.log_batch.call_args.kwargs["params"]

        self.assertEqual(entries[0].key, "max_depth")
        self.assertEqual(entries[0].value, "3")

    def test_log_metrics(self):
        self.tracker.log_metrics(
            "run-1",
            {"recall_top10": 0.4192},
        )

        entries = self.client.log_batch.call_args.kwargs["metrics"]

        self.assertEqual(entries[0].key, "recall_top10")
        self.assertAlmostEqual(entries[0].value, 0.4192)

    def test_invalid_metrics(self):
        for value in (float("nan"), float("inf"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.tracker.log_metrics(
                        "run-1",
                        {"recall": value},
                    )

        self.client.log_batch.assert_not_called()

    def test_log_tags(self):
        self.tracker.log_tags(
            "run-1",
            {"source": "historical"},
        )

        entries = self.client.log_batch.call_args.kwargs["tags"]

        self.assertEqual(entries[0].key, "source")
        self.assertEqual(entries[0].value, "historical")

    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                self.tracker.log_artifact(
                    "run-1",
                    Path(directory) / "missing.parquet",
                )

        self.client.log_artifact.assert_not_called()

    def test_log_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.txt"
            path.write_text("Unit test evidence.")

            self.tracker.log_artifact(
                "run-1",
                path,
                artifact_path="evidence",
            )

            self.client.log_artifact.assert_called_once_with(
                "run-1",
                str(path),
                artifact_path="evidence",
            )

    def test_register_model_without_promotion(self):
        self.tracker.register_model(
            "hydrosight-test",
            "runs:/run-1/model",
            "run-1",
        )

        self.client.create_model_version.assert_called_once()
        self.client.set_registered_model_alias.assert_not_called()
        self.client.transition_model_version_stage.assert_not_called()

    def test_registry_error_propagates(self):
        self.client.get_registered_model.side_effect = (
            MlflowException(
                "Permission denied",
                error_code="PERMISSION_DENIED",
            )
        )

        with self.assertRaises(MlflowException):
            self.tracker.register_model(
                "hydrosight-test",
                "runs:/run-1/model",
                "run-1",
            )

        self.client.create_registered_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
