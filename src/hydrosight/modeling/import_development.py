"""Import reviewed Notebook 14 JSON into local MLflow without training or promotion."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import mean, pstdev
from tempfile import gettempdir
from urllib.parse import urlsplit

if __package__:
    from .tracking import IMPORT_ID_TAG, Tracking
else:
    from tracking import IMPORT_ID_TAG, Tracking

EXPERIMENT = "HYDROSIGHT / Notebook 14 - Feature Engineering"
# Frozen v1 contract, computed from the reviewed notebook-14-results.csv export.
ARCHIVE = "bd8590fb77dc5adc7816b3dea265ceba2d8eff918623734da977817ab7858a77"
CANDIDATES = "77946c016ae1bf644eff9b39725ff00779fa514d51fff5dff68a9d10fa3172cd"
PROTOCOL = "51c0986cc9758eed970bab858e4e91ba4bdfc89658fa23e43b3700b04d25e318"


def identity(value):
    # Preserve the exact historical JSON separators and candidate identifiers.
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def validate(bundle):
    rows = bundle["records"]
    if bundle["schema"] != "hydrosight.nb14.development.v1" or identity(bundle["protocol"]) != PROTOCOL:
        raise ValueError("Unexpected development protocol.")
    if identity(sorted((r["model"], r["features"]) for r in rows)) != CANDIDATES:
        raise ValueError("Expected the 58 configurations and six baseline rules.")
    if bundle["source"] == "verified_historical_csv":
        if identity(bundle) != ARCHIVE:
            raise ValueError("Historical evidence differs from the verified archive.")
        return
    if (bundle["source"] != "notebook_results" or not re.fullmatch("[a-f0-9]{40}", bundle["code_revision"])
            or not re.fullmatch("[a-f0-9]{64}", bundle["dataset_fingerprint"])):
        raise ValueError("Invalid development provenance.")
    best = max(r["metrics"]["mean_recall_pct"] for r in rows if r["model"] == "Baseline")
    for row in rows:
        config = row["configuration"]
        if row["model"] != "Baseline" and not (config.get("feature_columns") and config.get("estimator_parameters")):
            raise ValueError("Missing classifier configuration.")
        m = row["metrics"]
        folds = [m[f"fold_{i}_recall_pct"] for i in (1, 2, 3)]
        if (any(isinstance(v, bool) or not math.isfinite(v) for v in m.values())
                or not all(0 <= v <= 100 for v in folds)
                or abs(mean(folds) - m["mean_recall_pct"]) > 2e-6
                or abs(pstdev(folds) - m["fold_recall_std_pct"]) > 2e-6
                or abs(m["mean_recall_pct"] - best - m["gain_vs_best_baseline_pp"]) > 2e-6):
            raise ValueError("Invalid development metrics.")
        for group in ("zero", "one", "sparse", "recurrent", "zero_ten_years"):
            hits, total, slots = (m[f"{group}_{k}"] for k in ("hits", "positives", "selected"))
            if total <= 0 or not 0 <= hits <= min(total, slots) or abs(100 * hits / total - m[f"{group}_recall_pct"]) > 2e-6:
                raise ValueError("Invalid subgroup recall.")


def inventory_tag(row):
    """Classify the reviewed feature set, including archives without column lists."""
    features = row["features"]
    inventory = features.endswith((", diameter only", ", full inventory")) or (
        row["model"] == "XGBoost" and features == "Notebook 13 reference"
    )
    return "retrospective" if inventory else "none"


def import_bundle(path, reviewed_sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reviewed_sha256:
        raise ValueError("Review the exact JSON file before importing.")
    bundle = json.loads(raw)
    validate(bundle)
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if urlsplit(uri).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Set MLFLOW_TRACKING_URI to the local server.")
    rows = bundle.pop("records")
    created = 0
    with (Path(gettempdir()) / "hydrosight-nb14-development-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tracker = Tracking(uri)
        experiment = tracker.get_or_create_experiment(EXPERIMENT)
        for row in rows:
            evidence = {**bundle, "candidate": row}
            key = identity(evidence)
            run = tracker.find_import(experiment, key)
            if run is None:
                model, features, config = row["model"], row["features"], row["configuration"]
                tags = {IMPORT_ID_TAG: key, "hydrosight.phase": "development", "hydrosight.source": "notebook_14",
                        "hydrosight.evidence_source": bundle["source"], "hydrosight.code_revision": bundle["code_revision"],
                        "hydrosight.configuration_evidence": "available" if config else "not_recorded",
                        "hydrosight.dataset_fingerprint": bundle.get("dataset_fingerprint", "not_recorded"),
                        "hydrosight.evidence_revision": bundle.get("evidence_revision", "current_notebook"),
                        "hydrosight.inventory": inventory_tag(row)}
                params = dict(model=model, feature_set=features, **bundle["protocol"])
                if config:
                    params["feature_count"] = len(config["feature_columns"])
                    params.update({f"estimator.{k}": v for k, v in config["estimator_parameters"].items()})
                with tracker.run(experiment, f"{model} | {features}", tags=tags) as run_id:
                    tracker.log_parameters(run_id, params)
                    tracker.log_metrics(run_id, row["metrics"])
                    tracker.client.log_dict(run_id, evidence, "candidate_evidence.json")
                run = tracker.client.get_run(run_id)
                created += 1
            if run.data.tags.get("hydrosight.inventory") != inventory_tag(row):
                raise RuntimeError(f"Conflicting inventory tag on run {run.info.run_id}. Review before reuse.")
            if run.info.status != "FINISHED" or any(
                not math.isclose(run.data.metrics.get(k, math.nan), v, abs_tol=1e-8)
                for k, v in row["metrics"].items()
            ):
                raise RuntimeError(f"Check incomplete or conflicting run {run.info.run_id}")
    return created, len(rows) - created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--reviewed-sha256", required=True)
    args = parser.parse_args()
    created, reused = import_bundle(args.bundle, args.reviewed_sha256)
    print(f"Created: {created}, reused: {reused}")
