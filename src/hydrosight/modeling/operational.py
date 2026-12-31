"""Prepare immutable operational CV evidence, then optionally publish it to MLflow.

The two commands deliberately support separate training and MLflow client
environments. Neither command registers or promotes a model.
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
from hashlib import sha256, file_digest
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import tempfile

EXPERIMENT = "HYDROSIGHT-operational-comparison"
ARTIFACTS = (
    "ranked.parquet", "monthly.parquet", "folds.json", "comparison.json",
    "selection.json", "provenance.json",
)
DVC_OUTPUT = "data/pipeline/operational_training"
INPUTS = (
    "data/pipeline/feature_engineering/features.parquet",
    "data/pipeline/feature_engineering/validation_report.json",
    "data/pipeline/break_history/breaks_by_sector_month.csv",
    "dvc.lock",
)

# Source closure for the DVC computation, also declared in dvc.yaml.
DVC_SOURCES = (
    "src/hydrosight/main.py",
    "src/hydrosight/modeling/__init__.py",
    "src/hydrosight/modeling/operational.py",
    "src/hydrosight/modeling/config.py",
    "src/hydrosight/modeling/data_preparation.py",
    "src/hydrosight/modeling/baselines.py",
    "src/hydrosight/modeling/evaluation.py",
    "src/hydrosight/modeling/training.py",
    "src/hydrosight/modeling/diagnostics.py",
    "src/hydrosight/modeling/visualization.py",
    "requirements-training.txt",
    "requirements-eda.txt",
)


def _dvc_source_metadata(root):
    # Mutable HEAD / dirty status and the lock being generated are not inputs.
    return {
        "source_sha256": {name: _hash(root / name) for name in DVC_SOURCES},
        "lineage_mode": "dvc_content",
    }


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _write_json(path, value):
    path.write_bytes(_json_bytes(value))


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def _lock(path):
    # Keep the lock inode stable across invocations; process exit releases it.
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _source_metadata(root):
    paths = sorted((root / "src/hydrosight/modeling").glob("*.py"))
    paths += [root / "requirements-training.txt", root / "requirements-eda.txt"]
    return {
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "source_sha256": {str(path.relative_to(root)): _hash(path) for path in paths},
    }


def _input_hashes(root, *, dvc_managed=False):
    paths = INPUTS[:-1] if dvc_managed else INPUTS
    return {name: _hash(root / name) for name in paths}


def _environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "joblib", "pyarrow")
        },
    }


def _records(frame):
    # Preserve Python numeric values (no presentation rounding).
    return frame.to_dict(orient="records")


def prepare_operational_run(repo_root, output_dir, *, device="cpu", n_bootstrap=2000,
                            seed=None, dvc_managed=False):
    """Fit only the six CV models and persist evidence in a new directory."""
    from . import baselines, config, data_preparation, evaluation, training

    root, output = Path(repo_root).resolve(), Path(output_dir).resolve()
    if dvc_managed:
        if output != root / DVC_OUTPUT or device != "cpu":
            raise ValueError("DVC requires its canonical output directory and CPU.")
        if (root / DVC_OUTPUT).is_symlink():
            raise ValueError("DVC evidence must not be a symlink.")
    elif output == root or root in output.parents:
        raise ValueError("Use an evidence directory outside the repository.")
    if type(n_bootstrap) is not int or n_bootstrap < 2:
        raise ValueError("Expected at least two bootstrap replicates.")
    seed = config.RANDOM_STATE if seed is None else seed
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a non-negative bootstrap seed.")
    config.search_jobs(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with _lock(output.with_name(output.name + ".lock")):
        if output.exists():
            raise FileExistsError(output)
        source_metadata = _dvc_source_metadata if dvc_managed else _source_metadata
        inputs = _input_hashes(root, dvc_managed=dvc_managed)
        source = source_metadata(root)
        environment = _environment()
        panel, calendar = data_preparation.load_operational_data(
            root / INPUTS[0], root / INPUTS[1])
        history = data_preparation.load_break_history(
            root / INPUTS[2], through=calendar.observation_end_month)
        names = (config.FINAL_PRIMARY, config.FINAL_REFERENCE)
        provenance = {
            **source, "input_sha256": inputs, "environment": environment,
            "calendar": {key: value.isoformat() if hasattr(value, "isoformat") else value
                         for key, value in asdict(calendar).items()},
            "cv_params": calendar.cv_params, "selection_budget": calendar.selection_budget,
            "top_percentage": config.TOP_PERCENTAGE,
            "ranking": {"columns": config.RANK_COLUMNS, "ascending": config.RANK_ASCENDING},
            "device": device, "bootstrap": {"replicates": n_bootstrap, "seed": seed},
            "candidates": {
                name: {"features": config.final_candidate_features(name),
                       "parameters": config.final_candidate_parameters(name, device=device, n_jobs=1 if dvc_managed else None)}
                for name in names
            },
            "baseline_rules": baselines.COMPARISON_RULES,
            "evaluation_scope": "operational_cross_validation",
        }
        options = {"device": device, "n_bootstrap": n_bootstrap, "seed": seed}
        limits = nullcontext()
        if dvc_managed:
            from threadpoolctl import threadpool_limits

            provenance["thread_limit"] = 1
            environment.setdefault("packages", {})["threadpoolctl"] = metadata.version("threadpoolctl")
            options["n_jobs"] = 1
            limits = threadpool_limits(limits=1)
        with limits:
            ranked, monthly, folds, comparison = training.compare_operational_candidates(
                panel, history, calendar, **options)
        selection = evaluation.select_operational_candidate(comparison, folds, calendar)
        if inputs != _input_hashes(root, dvc_managed=dvc_managed) or source != source_metadata(root):
            raise RuntimeError("Inputs or source changed during the operational comparison.")

        # Publish the directory only after every artifact is complete and verified.
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".hydrosight-") as temporary:
            staging = Path(temporary) / "evidence"
            staging.mkdir()
            ranked.to_parquet(staging / "ranked.parquet", index=False)
            monthly.to_parquet(staging / "monthly.parquet", index=False)
            for filename, data in (
                ("folds.json", _records(folds)), ("comparison.json", _records(comparison)),
                ("selection.json", selection), ("provenance.json", provenance),
            ):
                _write_json(staging / filename, data)
            _write_json(staging / "manifest.json", _manifest(staging))
            manifest = verify_bundle(staging)
            if output.exists():
                raise FileExistsError(output)
            staging.rename(output)
    return manifest


def _manifest(bundle):
    hashes = {name: _hash(bundle / name) for name in ARTIFACTS}
    return {"schema_version": 1, "execution_id": sha256(_json_bytes(hashes)).hexdigest(),
            "artifacts": hashes}


def verify_bundle(bundle):
    """Check the exact artifact set and its content identity without MLflow or fit."""
    bundle = Path(bundle)
    expected = set(ARTIFACTS) | {"manifest.json"}
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError("Expected an evidence directory.")
    if {path.name for path in bundle.iterdir()} != expected:
        raise ValueError("Unexpected or missing evidence files.")
    if any((bundle / name).is_symlink() or not (bundle / name).is_file()
           for name in expected):
        raise ValueError("Evidence must contain regular files.")
    manifest = _read_json(bundle / "manifest.json")
    if manifest != _manifest(bundle):
        raise ValueError("Evidence integrity verification failed.")
    selection = _read_json(bundle / "selection.json")
    if selection.get("production_approved") is not False:
        raise ValueError("Operational comparison cannot approve production.")
    return manifest


def _score_distance(reference_scores, scores):
    """Compare marginal probabilities, independent of sector ordering."""
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(reference_scores, scores))


def _valid_probabilities(scores):
    """Require a real numeric probability for every sector without coercion."""
    import pandas as pd

    return (isinstance(scores, pd.Series)
            and pd.api.types.is_numeric_dtype(scores)
            and not pd.api.types.is_bool_dtype(scores)
            and not pd.api.types.is_complex_dtype(scores)
            and scores.between(0, 1).fillna(False).all())


def _load_estimator(raw, name, features):
    """Deserialize digest-verified bytes using only the candidate's native format."""
    from io import BytesIO

    import joblib
    from . import config, training

    if name == config.OPERATIONAL_CATBOOST:
        return load_catboost(raw)
    model = joblib.load(BytesIO(raw))
    if isinstance(model, dict):
        model = model["estimator"]
    expected = config.final_candidate_parameters(name)
    params = model.get_params()
    if (type(model) is not type(training.build_final_estimator(name))
            or list(model.feature_names_in_) != features
            or any(params.get(key) != value for key, value in expected.items()
                   if key not in {"device", "n_jobs"})):
        raise ValueError("Unexpected candidate, parameters or predictor order.")
    return model


def load_catboost(raw):
    """Inspect a trusted native CBM without scoring or granting release approval."""
    from catboost import CatBoostClassifier
    from . import config

    name = config.OPERATIONAL_CATBOOST
    # CatBoost 1.2.10 restores get_params only from a filename.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.cbm"
        path.write_bytes(raw)
        model = CatBoostClassifier().load_model(str(path))
    expected = config.final_candidate_parameters(name)
    params = model.get_params()
    params.pop("thread_count", None)
    if (params != expected or model.tree_count_ != expected["iterations"]
            or list(model.classes_) != [0, 1]
            or model.feature_names_ != list(config.final_candidate_features(name))):
        raise ValueError("Unexpected CatBoost configuration or predictor order.")
    return model


def package_catboost(model_path, output, *, expected_sha256):
    """Prepare an immutable native MLflow package locally, without registering it."""
    from mlflow.models import Model

    raw = Path(model_path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Native artifact digest mismatch.")
    model = load_catboost(raw)
    # Re-serializing a CBM changes its digest. Keep the original reviewed bytes.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "catboost.cbm").write_bytes(raw)
    package = Model(metadata={"model_sha256": expected_sha256, "production_approved": False})
    package.add_flavor("catboost", data="catboost.cbm", save_format="cbm",
                       model_type=type(model).__name__, catboost_version=metadata.version("catboost"))
    package.save(str(output / "MLmodel"))


def predict_approved(panel, model_path, *, approval, reference_scores, drift_limit):
    """Score a single unlabeled month against an independently approved local release.

    The trusted reviewer supplies the artifact digest and reference distribution
    indexed by eligible sector. A CV selection is never a release decision.
    """
    import pandas as pd
    from numbers import Real

    from . import config, evaluation, training

    if approval.get("production_approved") is not True:
        raise ValueError("Independent model approval required.")
    name = approval["candidate"]
    features = list(config.final_candidate_features(name))
    ids = panel[config.SECTOR_ID]
    dates = panel[config.REFERENCE_DATE]
    if (not panel.columns.is_unique or config.TARGET in panel
            or len(panel) != config.EXPECTED_SECTORS or ids.isna().any()
            or not ids.is_unique or pd.api.types.infer_dtype(ids) not in {"integer", "string"}
            or not _valid_probabilities(reference_scores)
            or not pd.Index(ids).sort_values().equals(reference_scores.index.sort_values())
            or isinstance(drift_limit, bool) or not isinstance(drift_limit, Real)
            or not 0 < drift_limit <= 1):
        raise ValueError("Expected the approved population, reference scores and drift limit.")
    if (not pd.api.types.is_datetime64_dtype(dates) or dates.isna().any()
            or dates.nunique() != 1 or not dates.dt.is_month_start.all()
            or not dates.eq(dates.dt.normalize()).all()):
        raise ValueError("Expected a single reference month start.")

    raw = Path(model_path).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != approval["model_sha256"]:
        raise ValueError("Model differs from the approved artifact.")
    model = _load_estimator(raw, name, features)
    if name == config.OPERATIONAL_CATBOOST:
        import numpy as np
        values = panel.reindex(columns=features)
        if (any(pd.api.types.infer_dtype(values[c]) not in {"integer", "floating"}
                for c in features) or not np.isfinite(values.to_numpy(dtype=float)).all()):
            raise ValueError("Expected complete finite CatBoost inputs.")
    scores = training.positive_probability(model, panel[features])
    rows = panel[list(config.ROW_KEY)].assign(predicted_probability=scores,
                                             candidate=name, model_sha256=digest)
    ranked = evaluation._rank_rows(rows, [config.REFERENCE_DATE], config.SELECTION_BUDGET,
                                   "predicted_probability")
    distance = _score_distance(reference_scores, scores)
    return ranked, {"score_distance": distance, "drift_review": distance >= drift_limit}


def review_performance(predictions, outcomes, *, confirmed_through):
    """Review a saved forecast only after six complete months of confirmed coverage."""
    import pandas as pd

    from . import config, evaluation

    required = {*config.ROW_KEY, "rank", "selected", "predicted_probability",
                "candidate", "model_sha256"}
    if not predictions.columns.is_unique or not required.issubset(predictions.columns):
        raise ValueError("Incomplete saved ranking.")
    dates = predictions[config.REFERENCE_DATE]
    ids = predictions[config.SECTOR_ID]
    if (len(predictions) != config.EXPECTED_SECTORS or dates.isna().any()
            or not pd.api.types.is_datetime64_dtype(dates)
            or not dates.eq(dates.dt.normalize()).all()
            or ids.isna().any() or not ids.is_unique
            or pd.api.types.infer_dtype(ids) not in {"integer", "string"}
            or not _valid_probabilities(predictions.predicted_probability)
            or not predictions.model_sha256.str.fullmatch("[a-f0-9]{64}", na=False).all()
            or not predictions.candidate.isin([config.FINAL_PRIMARY, config.FINAL_REFERENCE,
                                               config.OPERATIONAL_CATBOOST]).all()
            or dates.nunique() != 1 or not dates.dt.is_month_start.all()
            or predictions["model_sha256"].nunique(dropna=False) != 1
            or predictions["candidate"].nunique(dropna=False) != 1):
        raise ValueError("Expected one complete monthly prediction batch.")
    # Reconstruct from scores alone, even when outcome coverage is still pending.
    rows = predictions.reset_index(drop=True)
    expected = evaluation._rank_rows(
        rows[[*config.ROW_KEY, "predicted_probability"]], [config.REFERENCE_DATE],
        config.SELECTION_BUDGET, "predicted_probability",
    ).sort_index()
    for field in ("rank", "selected"):
        if rows[field].isna().any() or not rows[field].eq(expected[field]).all():
            raise ValueError("Saved ranking or selection differs from monthly scores.")

    end = dates.iloc[0] + pd.DateOffset(months=config.FORECAST_HORIZON) - pd.Timedelta(days=1)
    pending = {"recall_pct": None, "retraining_review": False}
    # Empty strings and textual NaT become missing only after timestamp parsing.
    coverage = pd.NaT if pd.isna(confirmed_through) else pd.Timestamp(confirmed_through)
    if pd.isna(coverage) or coverage < end:
        return {"status": "pending_coverage", **pending}

    keys = list(config.ROW_KEY)
    joined = predictions.merge(outcomes[keys + [config.TARGET]], on=keys,
                               how="outer", validate="one_to_one")
    if len(joined) != len(predictions):
        raise ValueError("Outcome population differs from predictions.")
    # Reuse the research calculation, including its check of the saved selection.
    selected = joined.loc[joined.selected.eq(True)]
    recall = evaluation.calculate_recall_top10({1: joined}, {1: selected}, verbose=False)[1]
    if pd.isna(recall):
        return {"status": "no_positives", **pending}
    return {"status": "measured", "recall_pct": float(100 * recall),
            "retraining_review": bool(recall < config.RECALL_TOP10_TARGET)}


def _tracking():
    if __package__:
        from .tracking import IMPORT_ID_TAG, Tracking
    else:
        # Direct script execution in the isolated MLflow client environment.
        from tracking import IMPORT_ID_TAG, Tracking
    return IMPORT_ID_TAG, Tracking


def _metrics(rows, *, fold=False):
    return {
        f'{row["candidate"].replace(" ", "_")}'
        + (f'.fold_{row["fold"]}' if fold else "")
        + f".{key}": value
        for row in rows for key, value in row.items()
        if key != "fold" and type(value) in (float, int)
    }


def publish_operational_run(bundle, *, verified_execution_id, tracking_uri=None):
    """Publish one completed comparison; reruns never create another run.

    Publication is independent of training and of the historical model registry.
    """
    original = Path(bundle)
    if original.is_symlink():
        raise ValueError("Expected an evidence directory, not a symlink.")
    bundle = original.resolve()
    with _lock(bundle.with_name(bundle.name + ".lock")):
        manifest = verify_bundle(bundle)
        identity = manifest["execution_id"]
        if identity != verified_execution_id:
            raise ValueError("Execution ID differs from the reviewed evidence.")
        provenance = _read_json(bundle / "provenance.json")
        selection = _read_json(bundle / "selection.json")
        comparison = _read_json(bundle / "comparison.json")
        folds = _read_json(bundle / "folds.json")
        import_tag, Tracking = _tracking()
        tracker = Tracking(tracking_uri)
        experiment = tracker.get_or_create_experiment(EXPERIMENT)
        existing = tracker.find_import(experiment, identity)
        if existing is not None:
            if (existing.info.status != "FINISHED"
                    or existing.data.tags.get("hydrosight.evidence_sha256") != identity):
                raise RuntimeError("Existing publication requires manual review.")
            return existing.info.run_id, False

        tags = {
            import_tag: identity, "hydrosight.evidence_sha256": identity,
            "hydrosight.phase": provenance["evaluation_scope"],
            "hydrosight.source_snapshot": provenance["calendar"]["source_snapshot_utc"],
            "hydrosight.coverage": selection["coverage_status"],
            "hydrosight.best_observed_ml": selection["best_observed_ml"],
            "hydrosight.eligible_candidate": selection["eligible_candidate"] or "none",
            "hydrosight.production_approved": "false",
        }
        if "git_commit" in provenance:
            tags["hydrosight.git_commit"] = provenance["git_commit"]
        if "lineage_mode" in provenance:
            tags["hydrosight.lineage_mode"] = provenance["lineage_mode"]
        parameters = {
            "device": provenance["device"],
            "selection_budget": provenance["selection_budget"],
            "top_percentage": provenance["top_percentage"],
            "bootstrap_replicates": provenance["bootstrap"]["replicates"],
            "bootstrap_seed": provenance["bootstrap"]["seed"],
            "cv_params": json.dumps(provenance["cv_params"], sort_keys=True),
            "selection_policy": json.dumps(selection["policy"], sort_keys=True),
            "baseline_rules": json.dumps(provenance["baseline_rules"], sort_keys=True),
        }
        for name, candidate in provenance["candidates"].items():
            prefix = name.replace(" ", "_")
            parameters[f"{prefix}.features"] = json.dumps(candidate["features"])
            parameters.update({f"{prefix}.{key}": value
                               for key, value in candidate["parameters"].items()})
        with tracker.run(experiment, f"Operational comparison {identity[:12]}", tags=tags) as run_id:
            tracker.log_parameters(run_id, parameters)
            tracker.log_metrics(run_id, _metrics(comparison))
            for fold in sorted({row["fold"] for row in folds}):
                tracker.log_metrics(run_id, _metrics(
                    [row for row in folds if row["fold"] == fold], fold=True), step=fold)
            for filename in (*ARTIFACTS, "manifest.json"):
                tracker.log_artifact(run_id, bundle / filename, artifact_path="evidence")
            if verify_bundle(bundle) != manifest:
                raise RuntimeError("Evidence changed during publication.")
        return run_id, True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Explicitly train the six CV estimators")
    prepare.add_argument("--repo-root", type=Path, default=Path.cwd())
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    prepare.add_argument("--n-bootstrap", type=int, default=2000)
    prepare.add_argument("--seed", type=int)
    verify = commands.add_parser("verify", help="Verify local evidence without training")
    verify.add_argument("--bundle", type=Path, required=True)
    publish = commands.add_parser("publish", help="Publish reviewed evidence without training")
    publish.add_argument("--bundle", type=Path, required=True)
    publish.add_argument("--verified-execution-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if not __package__:
            parser.error("Run prepare with python -m hydrosight.modeling.operational.")
        manifest = prepare_operational_run(args.repo_root, args.output_dir, device=args.device,
                                           n_bootstrap=args.n_bootstrap, seed=args.seed)
        print("Prepared evidence:", manifest["execution_id"])
        print(json.dumps(_read_json(args.output_dir / "selection.json"), indent=2))
    elif args.command == "verify":
        print("Verified evidence:", verify_bundle(args.bundle)["execution_id"])
        print(json.dumps(_read_json(args.bundle / "selection.json"), indent=2))
    else:
        run_id, created = publish_operational_run(
            args.bundle, verified_execution_id=args.verified_execution_id)
        print("PUBLISHED" if created else "SKIP", run_id)


if __name__ == "__main__":
    main()
