"""Register a verified manual native bundle and stage it without activation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from . import config, manual_training as manual, training
from .import_final_models import registered_version
from .operational import _git, _hash, _json_bytes, _lock, load_catboost, package_catboost
from .tracking import IMPORT_ID_TAG, Tracking

REGISTRY = "hydrosight-operational-catboost"
EXPERIMENT = "HYDROSIGHT-operational-native"
STAGING_TAG = "hydrosight.staging"
CHALLENGER_TAG = "hydrosight.challenger_assigned"


def _validated_inputs(bundle, panel, checked):
    """Check the exact local bundle and mature verification rows, without fitting."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    x, y, window = manual.select_training_rows(panel, checked)
    candidate = config.OPERATIONAL_CATBOOST
    raw = (bundle / "catboost.cbm").read_bytes()
    if (manifest.get("schema_version") != 1
            or not re.fullmatch(r"[0-9a-f]{32}", manifest.get("run_id", ""))
            or manifest.get("candidate") != candidate
            or manifest.get("model_file") != "catboost.cbm"
            or manifest.get("model_sha256") != sha256(raw).hexdigest()
            or manifest.get("parameters") != config.final_candidate_parameters(candidate, n_jobs=1)
            or manifest.get("features") != [{"name": c, "dtype": str(t)} for c, t in x.dtypes.items()]
            or manifest.get("history_lookback_months") != config.V4_HISTORY[candidate]
            or manifest.get("training_window") != window
            or {k: v for k, v in manifest["readiness"].items() if k != "as_of"}
               != {k: v for k, v in checked.items() if k != "as_of"}
            or manifest.get("registry_version") is not None
            or manifest.get("production_approved") is not False
            or manifest.get("status") != "native_bundle_verified"):
        raise ValueError("Incompatible native bundle or verification inputs.")
    model = load_catboost(raw)
    scores = training.positive_probability(model, x)
    loss = float(log_loss(y, scores))
    diagnostics = manifest["diagnostics"]
    if (not np.isfinite(scores).all() or diagnostics.get("scope") != "training_rows_only"
            or diagnostics.get("native_reload_exact") is not True
            or not np.isclose(diagnostics.get("log_loss", np.nan), loss, rtol=0, atol=1e-12)):
        raise ValueError("Native verification differs from the training diagnostic.")
    return manifest, x, scores, loss


def _artifact(client, run_id, destination, path, expected, *, allow_missing):
    """Upload only a missing artifact; never replace different remote bytes."""
    parent, filename = path.rsplit("/", 1)
    known = {entry.path: entry for entry in client.list_artifacts(run_id, parent)}
    if path not in known:
        if not allow_missing:
            raise ValueError(f"Missing registry artifact: {path}")
        client.log_artifact(run_id, str(expected), artifact_path=parent)
    recovered = Path(client.download_artifacts(run_id, path, str(destination)))
    if recovered.name != filename or _hash(recovered) != _hash(expected):
        raise ValueError(f"Registry artifact mismatch: {path}")
    return recovered


def _register(tracker, bundle, manifest, x, scores, loss):
    """Recover one run/version for this immutable fit, then test its exact remote bytes."""
    import mlflow.catboost

    client = tracker.client
    identity = sha256(manifest["run_id"].encode()).hexdigest()
    manifest_hash = _hash(bundle / "manifest.json")
    tags = {IMPORT_ID_TAG: identity, "hydrosight.fit_run_id": manifest["run_id"],
            "hydrosight.manifest_sha256": manifest_hash,
            "hydrosight.model_sha256": manifest["model_sha256"],
            "production_approved": "false"}
    experiment = tracker.get_or_create_experiment(EXPERIMENT)
    if not client.get_experiment(experiment).artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("Expected a server-managed local artifact store.")
    with tempfile.TemporaryDirectory(prefix="hydrosight-stage-") as temp:
        root = Path(temp)
        package = root / "model"
        package_catboost(bundle / "catboost.cbm", package,
                         expected_sha256=manifest["model_sha256"])
        (package / "manifest.json").write_bytes((bundle / "manifest.json").read_bytes())
        # Package metadata includes an MLflow creation timestamp/UUID. On retry,
        # retain, rather than regenerate, a previously uploaded MLmodel.
        previous = tracker.find_import(experiment, identity)
        if previous is None:
            run_id = client.create_run(experiment_id=experiment, run_name=manifest["run_id"],
                                       tags=tags).info.run_id
        else:
            run_id = previous.info.run_id
        run = client.get_run(run_id)
        if (run.info.lifecycle_stage != "active"
                or not run.info.artifact_uri.startswith("mlflow-artifacts:/")
                or any(run.data.tags.get(k) != v for k, v in tags.items())):
            raise ValueError("Conflicting operational registration run.")
        finished = run.info.status == "FINISHED"
        if not finished and run.info.status not in {"RUNNING", "FAILED"}:
            raise ValueError("Operational registration run is not recoverable.")
        existing = {entry.path for entry in client.list_artifacts(run_id, "model")}
        if not existing <= {"model/catboost.cbm", "model/manifest.json", "model/MLmodel"}:
            raise ValueError("Unexpected registry package files.")
        if "model/MLmodel" in existing:
            saved = Path(client.download_artifacts(run_id, "model/MLmodel", str(root)))
            from mlflow.models import Model
            old, new = Model.load(str(saved)), Model.load(str(package / "MLmodel"))
            if old.flavors != new.flavors or old.metadata != new.metadata:
                raise ValueError("Conflicting native MLflow flavor.")
            (package / "MLmodel").write_bytes(saved.read_bytes())
        params = {k: str(v) for k, v in manifest["parameters"].items()}
        metric = "training_log_loss"
        if (any(k not in params or params[k] != v for k, v in run.data.params.items())
                or (metric in run.data.metrics and not np.isclose(run.data.metrics[metric], loss,
                                                                  rtol=0, atol=1e-12))):
            raise ValueError("Conflicting operational run parameters or metrics.")
        if finished:
            if run.data.params != params or metric not in run.data.metrics:
                raise ValueError("Incomplete finished operational run.")
        else:
            tracker.log_parameters(run_id, params)
            if metric not in run.data.metrics:
                tracker.log_metrics(run_id, {metric: loss})
        readback = root / "readback"
        readback.mkdir()
        for filename in ("catboost.cbm", "manifest.json", "MLmodel"):
            _artifact(client, run_id, readback, f"model/{filename}", package / filename,
                      allow_missing=not finished)
        if not finished:
            client.set_terminated(run_id, status="FINISHED")
        run = client.get_run(run_id)
        source = run.info.artifact_uri.rstrip("/") + "/model"
        version = registered_version(tracker, REGISTRY, identity, run_id, source, tags)
        # Resolve the exact version via the explicitly configured client.
        # MLflow's models:/ convenience resolver may use process-global registry
        # settings; don't let it fall back to an unrelated local/default store.
        if client.get_model_version_download_uri(REGISTRY, version) != source:
            raise ValueError("Registry download URI differs from the verified run.")
        destination = root / "registry"
        destination.mkdir()
        remote = Path(client.download_artifacts(run_id, "model", str(destination)))
        for filename in ("catboost.cbm", "manifest.json", "MLmodel"):
            if _hash(remote / filename) != _hash(package / filename):
                raise ValueError(f"Version artifact mismatch: {filename}")
        native = mlflow.catboost.load_model(str(remote))
        if not np.array_equal(training.positive_probability(native, x), scores):
            raise ValueError("Staging reload changed verification-row scores.")
        report = {"schema_version": 1, "status": "staging_verified",
                  "scope": "training_rows_only", "rows": len(x),
                  "run_id": run_id, "fit_run_id": manifest["run_id"],
                  "registry": REGISTRY, "registry_version": version,
                  "model_sha256": manifest["model_sha256"],
                  "manifest_sha256": manifest_hash, "native_reload_exact": True,
                  "training_log_loss": loss, "production_approved": False}
        report_file = root / "staging.json"
        report_file.write_bytes(_json_bytes(report))
        _artifact(client, run_id, readback, "evidence/staging.json", report_file,
                  allow_missing=True)
        info = client.get_model_version(REGISTRY, version)
        marker = info.tags.get(STAGING_TAG)
        report_hash = _hash(report_file)
        if marker not in (None, report_hash):
            raise ValueError("Conflicting staging evidence.")
        if info.tags.get(CHALLENGER_TAG) not in (None, "true"):
            raise ValueError("Conflicting challenger assignment evidence.")
        aliases = client.get_registered_model(REGISTRY).aliases or {}
        # Neither an existing champion nor an older, superseded challenger
        # is a new deployment request. Never rewrite those on a replay.
        if str(aliases.get("champion")) == version:
            if marker != report_hash:
                raise ValueError("Version already selected as champion without staging evidence.")
            return dict(report, challenger_current=str(aliases.get("challenger")) == version)
        if info.tags.get(CHALLENGER_TAG) == "true":
            if marker != report_hash:
                raise ValueError("Challenger assignment lacks valid staging evidence.")
            return dict(report, challenger_current=str(aliases.get("challenger")) == version)
        current = aliases.get("challenger")
        if marker is not None and current is not None and str(current) != version:
            raise ValueError("Interrupted staging conflicts with a different challenger; review.")
        client.set_model_version_tag(REGISTRY, version, STAGING_TAG, report_hash)
        client.set_registered_model_alias(REGISTRY, "challenger", version)
        if str(client.get_registered_model(REGISTRY).aliases.get("challenger")) != version:
            raise ValueError("Challenger assignment changed during staging.")
        client.set_model_version_tag(REGISTRY, version, CHALLENGER_TAG, "true")
        return dict(report, challenger_current=True)


def stage_bundle(bundle, panel, checked, tracker, *, state_dir, expected_manifest_sha256=None):
    """Serialize registry changes for the single configured operational writer."""
    bundle = Path(bundle)
    state = Path(state_dir)
    if not state.is_dir():
        raise ValueError("The shared private registry state directory must exist.")
    with _lock(state / "operational-registry.lock"), tempfile.TemporaryDirectory(
            prefix=".registry-", dir=state) as folder:
        # Use a private immutable copy for validation, upload and readback.
        snapshot = Path(folder)
        for filename in ("manifest.json", "catboost.cbm"):
            source = bundle / filename
            if source.is_symlink() or not source.is_file():
                raise ValueError("Expected native bundle files, not links.")
            (snapshot / filename).write_bytes(source.read_bytes())
            if _hash(source) != _hash(snapshot / filename):
                raise ValueError("Native bundle changed during snapshot.")
        if (expected_manifest_sha256 is not None
                and _hash(snapshot / "manifest.json") != expected_manifest_sha256):
            raise ValueError("Native manifest changed after preflight.")
        manifest, x, scores, loss = _validated_inputs(snapshot, panel, checked)
        return _register(tracker, snapshot, manifest, x, scores, loss)


def manual_destination(tracking_uri, state_dir):
    """Validate the explicit local destination before an expensive fit."""
    manual._manual_guard()
    uri = urlsplit(tracking_uri)
    if (uri.scheme not in {"http", "https"} or uri.hostname not in
            {"localhost", "127.0.0.1", "mlflow", "host.docker.internal"}
            or uri.username or uri.password or uri.path not in ("", "/")
            or uri.query or uri.fragment):
        raise ValueError("Select the explicit local MLflow registry endpoint.")
    root = manual.readiness.features.PROJECT_ROOT.resolve()
    state = Path(state_dir).resolve()
    if state.is_relative_to(root) or not state.is_dir():
        raise ValueError("Use an existing private registry state directory outside the checkout.")
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    tracker = Tracking(tracking_uri)
    # Read-only reachability check before fitting; no experiment/version is created.
    tracker.client.search_experiments(max_results=1)
    return tracker, state


def stage_manual_bundle(bundle, *, tracking_uri, state_dir):
    """Manual-only registry handoff; no remote data access, fit, or deployment."""
    tracker, state = manual_destination(tracking_uri, state_dir)
    root = manual.readiness.features.PROJECT_ROOT.resolve()
    bundle = Path(bundle).resolve()
    if bundle.is_relative_to(root):
        raise ValueError("Use a private bundle path outside the checkout.")
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    provenance = manifest["provenance"]
    manual.verify_locked_environment(root)
    if manual.environment_provenance() != provenance["environment"]:
        raise ValueError("Runtime differs from the native fit environment.")
    before = manual._fingerprint(root)
    if (_git(root, "status", "--porcelain")
            or _git(root, "rev-parse", "HEAD") != provenance["git_commit"]
            or before != provenance["inputs_sha256"]
            or manual._verify_locked_dependencies(root, before) != provenance["direct_dvc_pins_verified"]):
        raise ValueError("Checkout or input fingerprint differs from the completed fit.")
    checked = manual.readiness.check_checkout()
    panel = pd.read_parquet(root / manual.PANEL)
    if manual._fingerprint(root) != before or _git(root, "status", "--porcelain"):
        raise ValueError("Inputs changed during staging preflight.")
    return stage_bundle(bundle, panel, checked, tracker, state_dir=state,
                        expected_manifest_sha256=sha256(manifest_bytes).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--state-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(stage_manual_bundle(args.bundle, tracking_uri=args.tracking_uri,
                                        state_dir=args.state_dir), indent=2))


if __name__ == "__main__":
    main()
