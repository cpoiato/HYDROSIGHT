"""HYDROSIGHT training and notebook-compatible experiment caching.

Mount the private Drive before use. Only load trusted joblib files.
Pass the complete tuple from prepare_temporal_folds as folds.
By default, a missing fit raises CacheMiss instead of starting training.
"""

import hashlib
import platform
import tempfile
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
from .evaluation import calculate_average_precision

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class CacheMiss(FileNotFoundError):
    """No compatible saved result was found."""


def _cache_key(estimator, x, y):
    # Preserve the exact signature used by the original Colab notebooks.
    versions = {}
    for package in ("scikit-learn", "numpy", "pandas", "scipy", "joblib",
                    "xgboost", "lightgbm"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue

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


def _save(result, key, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        joblib.dump({"signature": key, "estimator": result}, temporary, compress=3)
        temporary.replace(folder / f"{key}.joblib")
    finally:
        temporary.unlink(missing_ok=True)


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

    if isinstance(estimator, RandomizedSearchCV):
        raise ValueError("Use run_randomized_search to cache each fit separately.")
    print(f"Training: {experiment_name}", flush=True)
    model = clone(estimator).fit(x, y)
    _save(model, key, folder)
    return model


def train_model(estimator, folds, experiment_name, *, version, features=None,
                allow_fit=False, force_fit=config.FORCE_FIT, show_report=False,
                zero_division="warn"):
    """Return fitted models, class predictions and positive probabilities by fold."""
    x_train, y_train, x_val, y_val = folds[6:10]
    models, predictions, probabilities = {}, {}, {}

    for fold, train in x_train.items():
        validation = x_val[fold]
        if features is not None:
            columns = list(features)
            train, validation = train[columns], validation[columns]

        model = fit_or_load(
            estimator, train, y_train[fold], f"{experiment_name}_fold_{fold}",
            version=version, allow_fit=allow_fit, force_fit=force_fit,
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
                          version, device="cpu", n_iter=None, allow_fit=False):
    """Load a historical RandomizedSearchCV or run a resumable AP search.

    New searches use sklearn's same sampler, but cache each fold independently.
    Results expose cv_results_, best_index_, best_params_ and best_score_.
    No full-development refit is performed. Use the same estimator for scoring.
    """
    x, y = folds[2:4]
    x_train, y_train, x_val, y_val = folds[6:10]
    options = config.search_params(version, device)
    if n_iter is not None:
        options["n_iter"] = n_iter
    search = RandomizedSearchCV(estimator, param_dist, cv=folds[10], **options)
    try:
        return fit_or_load(search, x, y, experiment_name, version=version,
                           force_fit=False)
    except CacheMiss:
        pass

    # Include the original fold indices and validation data in the new cache key.
    key = _cache_key(search, (x_train, y_train), (x_val, y_val))
    folder = config.CACHE_DIRS[version]
    try:
        return _load(key, folder, experiment_name)
    except CacheMiss:
        if not allow_fit:
            raise

    if search.scoring != "average_precision" or search.refit:
        raise ValueError("Fold search requires average_precision and refit=False.")
    samples = ParameterSampler(param_dist, n_iter=search.n_iter,
                               random_state=search.random_state)
    if tqdm is not None:
        samples = tqdm(samples, desc=experiment_name, unit="config")
    rows, scores = [], {}
    for index, params in enumerate(samples):
        candidate = clone(estimator).set_params(**params)
        _, _, proba = train_model(
            candidate, folds, f"{experiment_name}_{index}",
            version=version, allow_fit=True, force_fit=False,
        )
        scores[index] = proba
        ap = list(calculate_average_precision(y_val, proba, show_report=False).values())
        rows.append({
            "params": params,
            "mean_test_score": np.mean(ap),
            "std_test_score": np.std(ap),
            **{f"split{i}_test_score": value for i, value in enumerate(ap)},
        })

    table = pd.DataFrame(rows)
    mean = table["mean_test_score"]
    table["rank_test_score"] = mean.rank(ascending=False, method="min").astype(int)
    best = mean.idxmax()
    result = SimpleNamespace(
        cv_results_=table.to_dict("list"), best_index_=best,
        best_params_=rows[best]["params"], best_score_=mean[best],
        probabilities_=scores, estimator=estimator,
    )
    _save(result, key, folder)
    return result


def display_search_results(search, limit=10):
    """Show the AP search summary and return the full results table."""
    table = pd.DataFrame(search.cv_results_)
    columns = ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    print("Best hyperparameters:", search.best_params_)
    print(f"Best Average Precision: {search.best_score_:.4f}")
    print(table[columns].sort_values("rank_test_score", kind="stable").head(limit))
    return table


def evaluate_top_configurations(search, estimator, folds, experiment_name, *,
                                version, top_n=config.TOP_CONFIGURATIONS,
                                optimized_models=None, optimized_probabilities=None):
    """Collect top AP candidates without fitting. Ranking metrics belong to evaluation."""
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
            force_fit=False,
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
                       version, allow_fit=False):
    """Evaluate feature subsets using the same training and cache path."""
    models, probabilities = {}, {}
    for experiment, features in feature_groups.items():
        name = f"{model_name} - {experiment}"
        candidate = clone(estimator)
        if isinstance(candidate, RandomForestClassifier) and isinstance(candidate.max_features, int):
            candidate.set_params(max_features=min(candidate.max_features, len(features)))
        models[name], _, probabilities[name] = train_model(
            candidate, folds, name, version=version, features=features,
            allow_fit=allow_fit,
        )
    return models, probabilities
