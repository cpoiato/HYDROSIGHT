"""Tests use temporary synthetic fixtures only; no training or MLflow server."""
import copy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

MODULE = Path(__file__).resolve().parents[1] / "src/hydrosight/modeling/import_experiments.py"
spec = importlib.util.spec_from_file_location("hydrosight_import_experiments", MODULE)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


class TestHistoricalImport(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        panel = self.folder / "development.parquet"
        panel.write_bytes(b"test fixture")
        panel_hash = importer.sha256_file(panel)
        self.entries = []
        for family in ("RF", "XGB"):
            for study in (0, 13, 16, 21):
                name = f"{family} E{study:02}"
                filename = name.replace(" ", "_") + ".npz"
                source = self.folder / filename
                source.write_bytes(name.encode())
                self.entries.append({
                    "name": name, "filename": filename,
                    "source_sha256": importer.sha256_file(source),
                    "panel_sha256": panel_hash, "signature": "signature",
                    "features": ["feature"], "parameters": {"max_depth": 3},
                    "metrics": {"cv_recall_top10_mean": 0.4},
                    "source_metadata": {"device": "cpu"},
                })
        self.manifest = {"schema": importer.SCHEMA, "panel_sha256": panel_hash,
                         "signature": "signature", "runs": self.entries}
        self.tracker = MagicMock()
        self.tracker.find_import.return_value = None
        self.tracker.run.return_value.__enter__.return_value = "run-id"

    def test_publish_all_eight(self):
        self.assertEqual(importer.publish(self.tracker, self.folder, self.manifest), (8, 0))
        self.assertEqual(self.tracker.run.call_count, 8)
        self.assertEqual(self.tracker.log_parameters.call_count, 8)
        self.assertEqual(self.tracker.log_metrics.call_count, 8)
        self.assertEqual(self.tracker.log_artifact.call_count, 16)
        self.tracker.register_model.assert_not_called()

    def test_source_hash_mismatch_rejected_before_writes(self):
        (self.folder / self.entries[-1]["filename"]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Source identity"):
            importer.publish(self.tracker, self.folder, self.manifest)
        self.tracker.get_or_create_experiment.assert_not_called()

    def test_incomplete_manifest_rejected_before_writes(self):
        self.manifest["runs"] = self.entries[:-1]
        with self.assertRaisesRegex(ValueError, "eight"):
            importer.publish(self.tracker, self.folder, self.manifest)
        self.tracker.get_or_create_experiment.assert_not_called()

    def test_finished_runs_are_idempotent(self):
        self.tracker.find_import.side_effect = [
            SimpleNamespace(info=SimpleNamespace(status="FINISHED", run_id="existing"),
                            data=SimpleNamespace(tags={importer.EVIDENCE_TAG: importer.digest(entry)}))
            for entry in self.entries
        ]
        self.assertEqual(importer.publish(self.tracker, self.folder, self.manifest), (0, 8))
        self.tracker.run.assert_not_called()

    def test_interrupted_import_fails_closed(self):
        self.tracker.find_import.return_value = SimpleNamespace(
            info=SimpleNamespace(status="FAILED", run_id="existing")
        )
        with self.assertRaisesRegex(RuntimeError, "Incomplete import"):
            importer.publish(self.tracker, self.folder, self.manifest)
        self.tracker.run.assert_not_called()

    def test_conflicting_evidence_fails_closed(self):
        self.tracker.find_import.return_value = SimpleNamespace(
            info=SimpleNamespace(status="FINISHED", run_id="existing"),
            data=SimpleNamespace(tags={importer.EVIDENCE_TAG: "different"})
        )
        with self.assertRaisesRegex(ValueError, "Different evidence"):
            importer.publish(self.tracker, self.folder, self.manifest)
        self.tracker.run.assert_not_called()

    def test_search_table_and_saved_recall(self):
        info = {"name": "RF E00", "params": {"depth": 2}, "recall": 0.4, "search": {
            "params": [{"depth": 1}, {"depth": 2}],
            "mean_test_score": [0.2, 0.4], "std_test_score": [0.0, 0.0],
            "rank_test_score": [2, 1],
            **{f"split{i}_test_score": [0.2, 0.4] for i in range(3)},
        }}
        self.assertEqual(importer.verify_search(info, {1: 0.4, 2: 0.4, 3: 0.4}, 2), 1)
        with self.assertRaisesRegex(ValueError, "Mean recall"):
            importer.verify_search(info, {1: 0.5, 2: 0.4, 3: 0.4}, 2)
        wrong = copy.deepcopy(info)
        wrong["params"] = {"depth": 1}
        with self.assertRaisesRegex(ValueError, "winner"):
            importer.verify_search(wrong, {1: 0.4, 2: 0.4, 3: 0.4}, 2)


class TestScientificPreparation(unittest.TestCase):
    def test_original_helpers_verify_synthetic_fixture(self):
        try:
            import numpy as np
            import pandas as pd
            from hydrosight.modeling import config, data_preparation, shared_search
        except ImportError as error:
            self.skipTest(f"Scientific dependencies unavailable: {error}")
        with TemporaryDirectory() as temporary, patch.object(config, "EXPECTED_SECTORS", config.SELECTION_BUDGET):
            folder = Path(temporary)
            dates = pd.date_range(config.DEVELOPMENT_START, config.DEVELOPMENT_END, freq="MS")
            panel = pd.DataFrame([(sector, date, 1) for sector in (f"S{i:04}" for i in range(config.SELECTION_BUDGET)) for date in dates],
                                 columns=list(config.EXCLUDED_COLUMNS))
            base = ([f"breaks_last_{m}m" for m in config.HISTORICAL_WINDOWS["V2"]]
                    + list(config.WEATHER_GROUP))
            for feature in [*base, *shared_search.SPATIAL, shared_search.DIAMETER]:
                panel[feature] = 0
            _, panel_hash = shared_search.share_panel(folder, panel)
            iterations = config.N_ITER_BY_VERSION["V3"]
            signature = shared_search.protocol(panel_hash, iterations)
            validation = data_preparation.prepare_temporal_folds(
                panel[[*config.EXCLUDED_COLUMNS, *base]], version="V2"
            )[5]
            for name in shared_search.JOBS:
                params = {"max_depth": 3}
                info = dict(name=name, signature=signature, params=params, recall=1.0,
                            device="cpu", search={
                                "params": [params] * iterations,
                                "mean_test_score": [1.0] * iterations,
                                "std_test_score": [0.0] * iterations,
                                "rank_test_score": [1] * iterations,
                                **{f"split{i}_test_score": [1.0] * iterations
                                   for i in range(config.N_SPLITS)},
                            })
                arrays = {}
                for fold, frame in validation.items():
                    arrays[f"rows_{fold}"] = shared_search._row_id(frame)
                    arrays[f"labels_{fold}"] = np.ones(len(frame))
                    arrays[f"scores_{fold}"] = np.ones(len(frame))
                np.savez_compressed(folder / (name.replace(" ", "_") + ".npz"),
                                    info=json.dumps(info), **arrays)
            manifest = importer.prepare(folder)
            self.assertEqual(len(manifest["runs"]), 8)
            counts = {entry["name"]: len(entry["features"]) for entry in manifest["runs"]}
            self.assertEqual(counts["XGB E16"], 20)
            self.assertEqual(counts["RF E13"], 21)
            importer.verify_manifest(folder, manifest)


if __name__ == "__main__":
    unittest.main()
