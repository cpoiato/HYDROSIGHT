"""HYDROSIGHT training and notebook-compatible experiment caching.

The operational fit_estimator needs no experiment cache or Drive.
Mount the private Drive only for notebook caching. Only load trusted joblib files.
Pass the complete tuple from prepare_temporal_folds as folds.
By default, a missing fit raises CacheMiss instead of starting training.
"""

import hashlib
import platform
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV

from . import config
from .evaluation import calculate_recall_top10, mean_recall_top10, prepare_prediction_results

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class CacheMiss(FileNotFoundError):
    """No compatible saved result was found."""


def _cache_key(estimator, x, y):
    # Keep the original version list for compatibility with existing caches.
    versions = {}
    for package in ("scikit-learn", "numpy", "pandas", "scipy", "joblib",
                    "xgboost", "lightgbm"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue

    # Only the estimator's own optional dependency should affect its key.
    module = type(estimator).__module__.split(".")[0]
    package = {
        "catboost": "catboost",
        "interpret": "interpret-core",
        "imblearn": "imbalanced-learn",
    }.get(module)
    if package:
        versions[package] = metadata.version(package)

    signature = joblib.hash((
        config.CACHE_VERSION, platform.python_version(), platform.machine(),
        versions, type(estimator).__module__, type(estimator).__qualname__,
        estimator.get_params(deep=True), x, y,
    ), hash_name="sha1")
    return hashlib.sha256(signature.encode()).hexdigest()


def _load(key, folder, name, *, isolated=False):
    # V3 uses a bare key. V1/V2 used experiment_name + key.
    roots = [folder] if isolated else dict.fromkeys([folder, *config.CACHE_DIRS.values()])
    for root in roots:
        direct = root / f"{key}.joblib"
        paths = [direct] if direct.is_file() else []
        paths.extend(sorted(root.glob(f"*_{key}.joblib")))
        for path in paths:
            payload = joblib.load(path)
            if payload["signature"] != key:
                raise ValueError(f"Invalid cache signature: {path}")
            return payload["estimator"]
    raise CacheMiss(f"{name}: no matching cache entry ({key}).")


@contextmanager
def atomic_output(path):
    """Publish a completed cache or search file in one same-directory rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _save(result, key, folder):
    with atomic_output(folder / f"{key}.joblib") as temp:
        joblib.dump({"signature": key, "estimator": result}, temp, compress=3)


def fit_estimator(estimator, x, y, experiment_name="estimator"):
    """Clone and fit a fresh estimator without reading or writing any cache."""
    if isinstance(estimator, RandomizedSearchCV):
        raise ValueError("Use run_randomized_search to cache each fit separately.")
    print(f"Training: {experiment_name}", flush=True)
    return clone(estimator).fit(x, y)


def build_final_estimator(name, *, device="cpu", n_jobs=None):
    """Construct a fresh, frozen candidate without creating a search or fitting."""
    config.search_jobs(device)  # Reject unsupported devices even for a CPU forest.
    params = config.final_candidate_parameters(name, device=device, n_jobs=n_jobs)
    if name == config.FINAL_REFERENCE:
        return RandomForestClassifier(**params)
    from xgboost import XGBClassifier
    return XGBClassifier(**params)


def compare_operational_candidates(panel, history, calendar, *, device="cpu",
                                   n_bootstrap=2000, seed=config.RANDOM_STATE, n_jobs=None):
    """Fit six fresh fold estimators and evaluate eight candidates jointly.

    This explicit operation is for operational cross-validation only. It uses
    the canonical monthly split, fixed parameters and ordered features; fitted
    fold estimators are not saved, registered, or used for production promotion.
    """
    from .data_preparation import prepare_operational_folds
    from .evaluation import evaluate_operational_candidates

    folds = prepare_operational_folds(panel, calendar)
    df_val = folds.validation
    x_train, y_train, x_val = folds.x_train, folds.y_train, folds.x_val
    for fold, target in y_train.items():
        if set(target.unique()) != {0, 1}:
            raise ValueError(f"Fold {fold}: training requires both binary classes.")

    # Construct both candidates before fitting, so a missing dependency fails
    # without partially training one candidate.
    names = (config.FINAL_PRIMARY, config.FINAL_REFERENCE)
    estimators = {name: build_final_estimator(name, device=device, n_jobs=n_jobs) for name in names}
    probabilities = {}
    for name, estimator in estimators.items():
        columns = list(config.final_candidate_features(name))
        probabilities[name] = {}
        for fold, train in x_train.items():
            model = fit_estimator(
                estimator, train[columns], y_train[fold], f"{name}_fold_{fold}",
            )
            classes = list(model.classes_)
            if len(classes) != 2 or set(classes) != {0, 1}:
                raise ValueError(f"{name}, fold {fold}: expected binary model classes.")
            validation = x_val[fold][columns]
            if not validation.index.equals(df_val[fold].index):
                raise ValueError(f"{name}, fold {fold}: validation row order differs.")
            scores = np.asarray(model.predict_proba(validation))
            if (scores.shape != (len(validation), 2)
                    or not np.isfinite(scores).all()
                    or not ((scores >= 0) & (scores <= 1)).all()):
                raise ValueError(f"{name}, fold {fold}: invalid predicted probabilities.")
            probabilities[name][fold] = scores[:, classes.index(1)]

    return evaluate_operational_candidates(
        df_val, history, calendar, probabilities, n_bootstrap=n_bootstrap, seed=seed,
    )


def fit_or_load(estimator, x, y, experiment_name, *, version,
                allow_fit=False, force_fit=config.FORCE_FIT, cache_group=None):
    """Reuse a compatible model. allow_fit enables misses, force_fit replaces it."""
    folder = config.CACHE_DIRS[version]
    if cache_group is not None:
        if not isinstance(cache_group, str) or not cache_group.isidentifier():
            raise ValueError("Expected a simple cache group name.")
        folder = folder / cache_group
    key = _cache_key(estimator, x, y)
    if not force_fit:
        try:
            return _load(key, folder, experiment_name, isolated=cache_group is not None)
        except CacheMiss:
            if not allow_fit:
                raise

    model = fit_estimator(estimator, x, y, experiment_name)
    _save(model, key, folder)
    return model


def train_model(estimator, folds, experiment_name, *, version, features=None,
                allow_fit=False, force_fit=config.FORCE_FIT, show_report=False,
                zero_division="warn", cache_group=None):
    """Return fitted models, class predictions and positive probabilities by fold."""
    x_train, y_train, x_val, y_val = folds[6:10]
    models, predictions, probabilities = {}, {}, {}

    columns = list(features) if features is not None else None
    for fold, train in x_train.items():
        validation = x_val[fold]
        if columns is not None:
            train, validation = train[columns], validation[columns]

        model = fit_or_load(
            estimator, train, y_train[fold], f"{experiment_name}_fold_{fold}",
            version=version, allow_fit=allow_fit, force_fit=force_fit,
            cache_group=cache_group,
        )
        models[fold] = model
        predictions[fold] = model.predict(validation)
        probabilities[fold] = model.predict_proba(validation)[:, list(model.classes_).index(1)]
        if show_report:
            print(f"Fold {fold}:")
            print(classification_report(y_val[fold], predictions[fold],
                                        zero_division=zero_division))

    return models, predictions, probabilities


def run_randomized_search(estimator, param_dist, experiment_name, folds, *,
                          version, device="cpu", n_iter=None, allow_fit=False, force_fit=False,
                          cache_group=None):
    """Rank sampled fits by mean Recall@Top10% on the same folds as Notebook 09.

    Reuse compatible fold fits only. Earlier search summaries used a different
    objective and cannot supply the winning configuration for this protocol.
    """
    samples = ParameterSampler(
        param_dist, n_iter=config.N_ITER_BY_VERSION[version] if n_iter is None else n_iter,
        random_state=config.RANDOM_STATE,
    )
    if tqdm is not None:
        samples = tqdm(samples, desc=experiment_name, unit="config")
    rows, scores = [], {}
    for index, params in enumerate(samples):
        candidate = clone(estimator).set_params(**params)
        _, _, proba = train_model(
            candidate, folds, f"{experiment_name}_{index}",
            version=version, allow_fit=allow_fit, force_fit=force_fit,
            cache_group=cache_group,
        )
        scores[index] = proba
        results = prepare_prediction_results(folds[5], proba)
        recall = calculate_recall_top10(results, verbose=False)
        rows.append({
            "params": params,
            "mean_test_score": mean_recall_top10(recall),
            "std_test_score": np.std(list(recall.values())),
            **{f"split{fold - 1}_test_score": value for fold, value in recall.items()},
        })

    table = pd.DataFrame(rows)
    mean = table["mean_test_score"]
    table["rank_test_score"] = mean.rank(ascending=False, method="min").astype(int)
    best = mean.idxmax()
    return SimpleNamespace(
        cv_results_=table.to_dict("list"), best_index_=best,
        best_params_=rows[best]["params"], best_score_=mean[best],
        probabilities_=scores, estimator=estimator, cache_group=cache_group,
    )


def display_search_results(search, limit=10):
    """Show the Recall@Top10% search summary and return the full results table."""
    table = pd.DataFrame(search.cv_results_)
    columns = ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    print("Best hyperparameters:", search.best_params_)
    print(f"Best mean Recall@Top10%: {search.best_score_:.2%}")
    print(table[columns].sort_values("rank_test_score", kind="stable").head(limit))
    return table


def evaluate_top_configurations(search, estimator, folds, experiment_name, *,
                                version, top_n=config.TOP_CONFIGURATIONS,
                                optimized_models=None, optimized_probabilities=None):
    """Collect top Recall@Top10% candidates without fitting. Ranking metrics belong to evaluation."""
    if hasattr(search, "probabilities_"):
        estimator = search.estimator
    table = pd.DataFrame(search.cv_results_)
    top = table.sort_values("rank_test_score", kind="stable").head(top_n)
    models, probabilities = {}, {}
    for index in top.index:
        if index == search.best_index_ and optimized_models is not None:
            if optimized_probabilities is None:
                raise ValueError("Supply both optimized models and probabilities.")
            models[index] = optimized_models
            probabilities[index] = optimized_probabilities
            continue

        candidate = clone(estimator).set_params(**table.at[index, "params"])
        models[index], _, probabilities[index] = train_model(
            candidate, folds, f"{experiment_name}_{index}", version=version,
            force_fit=False, cache_group=getattr(search, "cache_group", None),
        )
    return models, probabilities


def get_top_score_sources(model_name, search, candidates_proba):
    """Keep the candidate labels used by the universal evaluator."""
    return {
        f"{model_name} Optimized" if i == search.best_index_
        else f"{model_name} Config {i}": scores
        for i, scores in candidates_proba.items()
    }


def run_ablation_study(estimator, model_name, feature_groups, folds, *,
                       version, allow_fit=False, return_predictions=False):
    """Return models and probabilities, optionally including predictions as in train_model."""
    models, predictions, probabilities = {}, {}, {}
    for experiment, features in feature_groups.items():
        name = f"{model_name} - {experiment}"
        candidate = clone(estimator)
        if isinstance(candidate, RandomForestClassifier) and isinstance(candidate.max_features, int):
            candidate.set_params(max_features=min(candidate.max_features, len(features)))
        models[name], labels, probabilities[name] = train_model(
            candidate, folds, name, version=version, features=features,
            allow_fit=allow_fit,
        )
        if return_predictions:
            predictions[name] = labels
    if return_predictions:
        return models, predictions, probabilities
    return models, probabilities
