"""Manual registry contract and disposable-server scenarios. No real fit or data."""
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from hydrosight.modeling import manual_registry as registry, manual_training as manual
from hydrosight.modeling.operational import _hash
from test_manual_training import panel, checked  # noqa: F401


@pytest.fixture
def native_bundle(panel, tmp_path):
    pytest.importorskip("catboost")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manual._fit_bundle(panel, checked(panel), bundle, {"fixture": True})
    return bundle


def test_validated_native_fixture(native_bundle, panel):
    manifest, x, scores, loss = registry._validated_inputs(native_bundle, panel, checked(panel))
    assert len(x) == len(scores) == manifest["training_window"]["rows"]
    assert loss == pytest.approx(manifest["diagnostics"]["log_loss"])
    assert manifest["production_approved"] is False


@pytest.mark.parametrize("field,value", [
    ("model_sha256", "0" * 64), ("production_approved", True),
    ("registry_version", "1"), ("candidate", "RF"),
    ("features", []), ("training_window", {}), ("parameters", {}),
])
def test_reject_manifest_changes(native_bundle, panel, field, value):
    path = native_bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    manual._write_json(path, manifest)
    with pytest.raises(ValueError, match="Incompatible"):
        registry._validated_inputs(native_bundle, panel, checked(panel))


def test_reject_changed_scores(native_bundle, panel):
    path = native_bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["diagnostics"]["log_loss"] += 1
    manual._write_json(path, manifest)
    with pytest.raises(ValueError, match="diagnostic"):
        registry._validated_inputs(native_bundle, panel, checked(panel))


def test_manual_registry_ci_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("HYDROSIGHT_CONTAINER", "1")
    with pytest.raises(RuntimeError, match="manual only"):
        registry.stage_manual_bundle(tmp_path, tracking_uri="http://localhost:5000", state_dir=tmp_path)


def test_manual_registry_refuses_external_destination(monkeypatch, tmp_path):
    monkeypatch.setattr(manual, "_manual_guard", lambda: None)
    with pytest.raises(ValueError, match="local MLflow"):
        registry.stage_manual_bundle(tmp_path, tracking_uri="https://example.com", state_dir=tmp_path)


def exercise_registry(uri, native_bundle, panel, root, monkeypatch):
    """Run against a caller-owned disposable MLflow server, never a historical store."""
    from hydrosight.modeling.tracking import Tracking

    def no_fit(*args, **kwargs):
        pytest.fail("Registration must never fit.")

    monkeypatch.setattr(manual.training, "fit_estimator", no_fit)
    tracker = Tracking(uri)
    client = tracker.client
    state = root / "state"
    state.mkdir()
    initial = _hash(native_bundle / "catboost.cbm")
    # Interrupt after the version and staging evidence exist, before the
    # challenger assignment. Retry must recover that exact version.
    from mlflow import MlflowClient
    original_alias = MlflowClient.set_registered_model_alias
    with monkeypatch.context() as failure:
        def interrupted(*args, **kwargs):
            raise RuntimeError("synthetic interruption before alias")
        failure.setattr(MlflowClient, "set_registered_model_alias", interrupted)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            registry.stage_bundle(native_bundle, panel, checked(panel), tracker, state_dir=state)
    assert not client.get_registered_model(registry.REGISTRY).aliases
    assert len(client.search_model_versions(f"name = '{registry.REGISTRY}'")) == 1
    assert MlflowClient.set_registered_model_alias is original_alias
    first = registry.stage_bundle(native_bundle, panel, checked(panel), tracker, state_dir=state)
    assert first["registry_version"] == "1" and first["challenger_current"]
    assert first["model_sha256"] == initial and not first["production_approved"]
    assert client.get_registered_model(registry.REGISTRY).aliases == {"challenger": "1"}
    assert registry.stage_bundle(native_bundle, panel, checked(panel), tracker, state_dir=state) == first
    experiment = client.get_experiment_by_name(registry.EXPERIMENT)
    assert len(client.search_runs([experiment.experiment_id])) == 1
    assert len(client.search_model_versions(f"name = '{registry.REGISTRY}'")) == 1

    # A human promotion is simulated only in this disposable test.
    client.set_registered_model_alias(registry.REGISTRY, "champion", "1")
    second_bundle = root / "second"
    shutil.copytree(native_bundle, second_bundle)
    manifest = json.loads((second_bundle / "manifest.json").read_text())
    manifest["run_id"] = uuid4().hex
    manual._write_json(second_bundle / "manifest.json", manifest)
    second = registry.stage_bundle(second_bundle, panel, checked(panel), tracker, state_dir=state)
    assert second["registry_version"] == "2" and second["challenger_current"]
    assert client.get_registered_model(registry.REGISTRY).aliases == {
        "champion": "1", "challenger": "2",
    }
    old = registry.stage_bundle(native_bundle, panel, checked(panel), tracker, state_dir=state)
    assert old["registry_version"] == "1" and not old["challenger_current"]
    assert client.get_registered_model(registry.REGISTRY).aliases == {
        "champion": "1", "challenger": "2",
    }
    # A corrupt artifact must fail closed, even for a previously staged version.
    bad = root / "catboost.cbm"
    bad.write_bytes(b"corrupted fixture")
    client.log_artifact(second["run_id"], str(bad), artifact_path="model")
    with pytest.raises(ValueError, match="artifact mismatch"):
        registry.stage_bundle(second_bundle, panel, checked(panel), tracker, state_dir=state)
    assert client.get_registered_model(registry.REGISTRY).aliases == {
        "champion": "1", "challenger": "2",
    }
    assert len(client.search_runs([experiment.experiment_id])) == 2
    assert len(client.search_model_versions(f"name = '{registry.REGISTRY}'")) == 2
    assert _hash(native_bundle / "catboost.cbm") == initial
    print("PASS: operational staging, exact registry version, replay, challenger only, corrupt artifact refusal")


def test_manual_entry_orders_preflight_fit_and_staging(monkeypatch, tmp_path):
    calls = []
    output = tmp_path / "new-run"
    monkeypatch.setattr(registry, "manual_destination",
                        lambda *args: (calls.append("preflight"), tmp_path))
    def fit(path):
        calls.append("fit")
        return {"run_id": "fixture", "model_sha256": "fixture", "status": "verified"}
    monkeypatch.setattr(manual, "prepare_manual_bundle", fit)
    def stage(*args, **kwargs):
        calls.append("stage")
        return {"status": "staging_verified"}
    monkeypatch.setattr(registry, "stage_manual_bundle", stage)
    args = ["--output", str(output), "--tracking-uri", "http://localhost:5000",
            "--state-dir", str(tmp_path)]
    manual.main(["--manual-fit", *args])
    assert calls == ["preflight", "fit", "stage"]
    calls.clear()
    manual.main(["--resume-staging", *args])
    assert calls == ["preflight", "stage"]
