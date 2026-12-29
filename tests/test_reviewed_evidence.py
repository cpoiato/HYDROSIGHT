"""Audit and MLflow readback checks on disposable operational evidence."""

from unittest.mock import MagicMock, patch

import pytest

import test_modeling_operational_run as fixtures
from hydrosight.modeling import config, metric_audit, operational, publish_reviewed


@pytest.fixture
def evidence():
    case = fixtures.TestOperationalRun()
    case.setUpClass()
    try:
        case.setUp()
        manifest = case.prepare()
        yield case.bundle, manifest["execution_id"]
        case.fit.assert_called_once()
    finally:
        case.doCleanups()


def test_audit_distinguishes_windows_and_search_parameters(evidence):
    bundle, identity = evidence
    development = {name: dict(first_reference="2020-08-01", last_reference="2023-07-01",
                              mean_recall_pct=42, search_parameters={"max_depth": 3})
                   for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE)}
    with patch.object(metric_audit, "notebook_results", return_value=development):
        report = metric_audit.audit(bundle, "cache")
    assert report["execution_id"] == identity
    assert report["production_approved"] is False
    primary = report["operational_cv"][config.FINAL_PRIMARY]
    assert primary["first_reference"] == "2023-03-01"
    assert primary["last_reference"] == "2026-02-01"
    assert not primary["same_reference_window"]
    assert primary["search_parameters_match"]
    assert not report["operational_cv"][config.FINAL_REFERENCE]["search_parameters_match"]
    assert primary["difference_from_search_pp"] == primary["mean_recall_pct"] - 42


def test_audit_rejects_changed_scores(evidence):
    bundle, _ = evidence
    with (bundle / "ranked.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        metric_audit.audit(bundle)


@pytest.mark.parametrize("error", [None, "metric", "status", "artifact"])
def test_readback(evidence, error):
    bundle, identity = evidence
    tracker = MagicMock()
    tracker.find_import.return_value = None
    tracker.run.return_value.__enter__.return_value = "run"
    run = tracker.client.get_run.return_value
    run.info.status = "FAILED" if error == "status" else "FINISHED"
    run.data.tags = {"hydrosight.evidence_sha256": identity,
                     "hydrosight.production_approved": "false",
                     "hydrosight.phase": "operational_cross_validation"}
    run.data.metrics = {}
    tracker.log_metrics.side_effect = lambda _, values, **kw: run.data.metrics.update(values)
    if error == "metric":
        tracker.log_metrics.side_effect = None
    tracker.client.download_artifacts.return_value = bundle / "missing" if error == "artifact" else bundle
    with patch.object(operational, "_tracking", return_value=("tag", lambda *args: tracker)):
        if error:
            with pytest.raises((RuntimeError, ValueError)):
                publish_reviewed.publish_and_check(bundle, identity)
        else:
            assert publish_reviewed.publish_and_check(bundle, identity) == ("run", True)
            tracker.client.download_artifacts.assert_called_once()
    tracker.register_model.assert_not_called()


def test_historical_artifact_hash_is_required(tmp_path):
    operational._write_json(tmp_path / "validation_manifest.json", {
        "status": "PASS", "evidence_artifacts": {"prediction_parity.parquet": "0" * 64},
    })
    (tmp_path / "prediction_parity.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Historical evidence mismatch"):
        metric_audit.historical_results(tmp_path)


def test_cached_recall_is_rechecked(tmp_path):
    with patch.object(metric_audit.shared_search, "share_panel", return_value=(None, "digest")), \
         patch.object(metric_audit.data_preparation, "prepare_temporal_folds") as prepare, \
         patch.object(metric_audit.shared_search, "read_result") as read:
        import numpy as np
        import pandas as pd

        frame = pd.DataFrame({config.SECTOR_ID: [1], config.TARGET: [1],
                              config.REFERENCE_DATE: [pd.Timestamp("2021-01-01")]})
        prepare.return_value = (None,) * 5 + ({1: frame},)
        read.return_value = (None, {1: np.array([0.7])}, {"recall": 0.5})
        with pytest.raises(ValueError, match="cached search recall"):
            metric_audit.notebook_results(tmp_path)
