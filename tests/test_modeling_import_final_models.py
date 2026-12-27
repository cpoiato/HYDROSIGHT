"""Synthetic unit fixtures only; no live tracking server or production training."""
import copy
import importlib.util
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

MODEL_DIR = Path(__file__).resolve().parents[1] / "src/hydrosight/modeling"
sys.path.insert(0, str(MODEL_DIR))
try:
    spec = importlib.util.spec_from_file_location("hydrosight_import_final", MODEL_DIR / "import_final_models.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
finally:
    sys.path.pop(0)


class FakeTracking:
    """Small in-memory tracking test double with on-disk artifact copies."""

    def __init__(self, root, entries):
        self.root = root
        self.client = self
        self.runs = {}
        self.versions = {}
        self.created = 0
        self.fail_registry_once = False
        for name, entry in entries.items():
            identity = importer.digest([importer.development.SCHEMA, entry["signature"],
                                        name, entry["source_sha256"]])
            self.runs[("dev", identity)] = NS(
                info=NS(run_id=f"dev-{name}", status="FINISHED"),
                data=NS(tags={importer.EVIDENCE_TAG: importer.digest(entry)}),
            )

    def get_experiment_by_name(self, name):
        return NS(experiment_id="dev", lifecycle_stage="active")

    def get_or_create_experiment(self, name):
        return "holdout"

    def find_import(self, experiment_id, import_id):
        return self.runs.get((experiment_id, import_id))

    @contextmanager
    def run(self, experiment_id, name, *, tags):
        self.created += 1
        run_id = f"run-{self.created}"
        path = self.root / run_id
        path.mkdir()
        record = NS(info=NS(run_id=run_id, status="RUNNING", artifact_uri=f"mlflow-artifacts:/{run_id}"),
                    data=NS(tags={key: str(value) for key, value in tags.items()}, metrics={}, params={}))
        self.runs[(experiment_id, tags[importer.IMPORT_TAG])] = record
        try:
            yield run_id
        except BaseException:
            record.info.status = "FAILED"
            raise
        else:
            record.info.status = "FINISHED"

    def get_run(self, run_id):
        return next(run for run in self.runs.values() if run.info.run_id == run_id)

    def log_parameters(self, run_id, parameters):
        self.get_run(run_id).data.params.update(parameters)

    def log_metrics(self, run_id, metrics):
        self.get_run(run_id).data.metrics.update(metrics)

    def log_artifact(self, run_id, path, *, artifact_path=None):
        destination = self.root / run_id / (artifact_path or "")
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination / Path(path).name)

    def log_artifacts(self, run_id, directory, *, artifact_path=None):
        shutil.copytree(directory, self.root / run_id / artifact_path)

    def download_artifacts(self, run_id, path, dst_path):
        source = self.root / run_id / path
        destination = Path(dst_path) / source.name
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copyfile(source, destination)
        return str(destination)

    def search_model_versions(self, filter_string, *, page_token=None):
        name = filter_string.split("'")[1]
        return list(self.versions.get(name, []))

    def register_model(self, name, source, run_id, *, tags):
        items = self.versions.setdefault(name, [])
        version = NS(name=name, version=str(len(items)+1), run_id=run_id, source=source,
                     status="READY", tags={key: str(value) for key, value in tags.items()})
        items.append(version)
        if self.fail_registry_once:
            self.fail_registry_once = False
            raise RuntimeError("Simulated lost response after registry creation")
        return version

    def get_model_version(self, name, version):
        return next(item for item in self.versions[name] if item.version == str(version))


class TestFinalImport(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.models, self.evidence, self.bundle = [self.root / item for item in ("models", "evidence", "bundle")]
        for folder in (self.models, self.evidence, self.bundle):
            folder.mkdir()
        self.dev_path = self.root / "development.json"
        self.candidates = copy.deepcopy(importer.CANDIDATES)
        self.addCleanup(patch.stopall)
        patch.object(importer, "CANDIDATES", self.candidates).start()
        hashes = {}
        for name in importer.EVIDENCE_FILES:
            path = self.evidence / name
            path.write_bytes(name.encode())
            hashes[name] = importer.sha256_file(path)
        self.entries = {}
        for family in ("RF", "XGB"):
            for study in (0, 13, 16, 21):
                name = f"{family} E{study:02}"
                self.entries[name] = {"name": name, "signature": "signature", "panel_sha256": "panel",
                                      "source_sha256": importer.digest(name), "parameters": {"max_depth": 3},
                                      "features": ["f" + str(i) for i in range(
                                          self.candidates.get(name, {}).get("features", 19))]}
        self.dev_path.write_text(json.dumps({"schema": importer.development.SCHEMA,
                                             "signature": "signature", "panel_sha256": "panel",
                                             "runs": list(self.entries.values())}))
        parity, runs = {}, {}
        for name, candidate in self.candidates.items():
            path = self.models / candidate["filename"]
            path.write_bytes(name.encode())
            candidate["sha256"] = importer.sha256_file(path)
            features = self.entries[name]["features"]
            parity[name] = {"features": len(features), "feature_names": features, "predictions": 47804,
                            "retrained": False, "selected_sectors_preserved": True,
                            "aggregate_metrics_preserved": True, "annual_metrics_preserved": True,
                            "max_absolute_difference": 0.0, "absolute_tolerance": 1e-7}
            folder = self.bundle / candidate["slug"] / "model"
            folder.mkdir(parents=True)
            for filename in ("MLmodel", "requirements.txt", "model.bin"):
                (folder / filename).write_text(filename)
            runs[name] = {"source_sha256": candidate["sha256"],
                          "development_evidence_sha256": importer.digest(self.entries[name]),
                          "features": features, "parameters": self.entries[name]["parameters"],
                          "metrics": {"holdout_recall_pct": 41.92},
                          "package_files": importer.tree_hashes(folder),
                          "package_parity": {"status": "PASS", "sample_rows": 64,
                                             "inference_method": "predict_proba", "positive_class": 1,
                                             "max_absolute_difference": 0.0}}
        environment = {"python": "3.13.18", "platform": "x86_64", "scikit_learn": "1.6.1",
                       "xgboost": "3.4.1", "numpy": "2.4.6", "pandas": "2.2.3", "joblib": "1.6.0"}
        self.validation = {
            "status": "PASS", "canonical_pipeline_commit": "6244776", "modeling_commit": "modeling",
            "holdout": {"rows": 47804, "first_reference": "2024-01-01 00:00:00",
                        "last_reference": "2025-07-01 00:00:00"}, "environment": environment,
            "model_parity": parity, "evidence_artifacts": hashes,
        }
        manifest = self.evidence / importer.MANIFEST
        manifest.write_text(json.dumps(self.validation))
        package_env = {"python": "3.13.18", "platform": "x86_64", "packages": {
            **{k: environment[k] for k in ("xgboost", "numpy", "pandas", "joblib")},
            "scikit-learn": environment["scikit_learn"], "mlflow": importer.MLFLOW_VERSION}}
        self.bundle_manifest = {"schema": importer.SCHEMA,
                                "evidence_files": {**hashes, importer.MANIFEST: importer.sha256_file(manifest)},
                                "development_manifest_sha256": importer.sha256_file(self.dev_path),
                                "panel_sha256": "panel", "environment": package_env, "runs": runs}
        self.save_bundle()
        self.tracker = FakeTracking(self.root, self.entries)

    def save_bundle(self):
        (self.bundle / "bundle.json").write_text(json.dumps(self.bundle_manifest))

    def verify(self):
        return importer.verify_bundle(self.bundle, self.models, self.evidence, self.dev_path)

    def publish(self):
        return importer.publish(self.tracker, self.bundle, self.models, self.evidence, self.dev_path)

    def test_valid_bundle(self):
        self.verify()

    def test_original_model_tampering(self):
        (self.models / self.candidates["XGB E16"]["filename"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.publish()
        self.assertEqual(self.tracker.created, 0)

    def test_evidence_tampering(self):
        (self.evidence / "historical_metrics.parquet").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.verify()

    def test_package_tampering(self):
        (self.bundle / "XGB_E16/model/model.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Invalid transferred"):
            self.verify()

    def test_feature_order_mismatch(self):
        self.bundle_manifest["runs"]["XGB E16"]["features"].reverse()
        self.save_bundle()
        with self.assertRaisesRegex(ValueError, "Invalid transferred"):
            self.verify()

    def test_missing_development_run_blocks_all_writes(self):
        self.tracker.runs.clear()
        with self.assertRaisesRegex(ValueError, "historical development"):
            self.publish()
        self.assertEqual(self.tracker.created, 0)

    def test_publish_then_repeat_is_idempotent(self):
        expected = {"XGB E16": "1", "RF E13": "1"}
        self.assertEqual(self.publish(), expected)
        self.assertEqual(self.publish(), expected)
        self.assertEqual(self.tracker.created, 2)
        self.assertEqual(sum(map(len, self.tracker.versions.values())), 2)

    def test_lost_registry_response_reuses_created_version(self):
        self.tracker.fail_registry_once = True
        with self.assertRaisesRegex(RuntimeError, "lost response"):
            self.publish()
        self.assertEqual(self.tracker.created, 1)
        self.assertEqual(self.publish(), {"XGB E16": "1", "RF E13": "1"})
        self.assertEqual(self.tracker.created, 2)
        self.assertEqual(sum(map(len, self.tracker.versions.values())), 2)

    def test_bad_remote_artifact_blocks_retry(self):
        self.publish()
        (self.root / "run-1/model/model.bin").write_bytes(b"changed after publication")
        with self.assertRaisesRegex(ValueError, "Remote model package"):
            self.publish()
        self.assertEqual(self.tracker.created, 2)

    def test_duplicate_registry_version_fails_closed(self):
        self.publish()
        versions = self.tracker.versions["hydrosight-xgboost"]
        versions.append(copy.copy(versions[0]))
        with self.assertRaisesRegex(RuntimeError, "Duplicate model"):
            self.publish()

    def test_read_preserved_metrics(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Scientific dependencies are optional in the tracking environment.")
        rows = [{"candidate": name, "recall_pct": recall, "precision_pct": 12.0,
                 "average_precision_pct": 10.0, "f1_pct": 18.0,
                 "tp": 576, "fp": 4212, "fn": 798, "tn": 42218, "selected": 4788}
                for name, recall in (("XGB E16", 41.921397), ("RF E13", 41.921397),
                                     ("B01", 39.88), ("B02", 21.1), ("B03", 39.956332), ("B04", 31.58))]
        frame = pd.DataFrame(rows)
        for filename in ("canonical_metrics.parquet", "historical_metrics.parquet"):
            frame.to_parquet(self.evidence / filename, index=False)
        metrics = importer.read_holdout_metrics(self.evidence)
        self.assertAlmostEqual(metrics["XGB E16"]["holdout_gain_vs_best_baseline_pp"], 1.965065)
        self.assertEqual(metrics["RF E13"]["holdout_tp"], 576)


if __name__ == "__main__":
    unittest.main()
