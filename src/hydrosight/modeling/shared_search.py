"""Exchange research development data and predictions, never fitted models."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from . import config, training

# Public aliases retained for notebooks and the historical exchange protocol.
DIAMETER = config.NOTEBOOK13_DIAMETER
SPATIAL = config.NOTEBOOK13_SPATIAL
PANELS = config.NOTEBOOK13_PANELS


def get_families(notebook_id=13):
    """Return the explicitly enabled families for a research notebook."""
    try:
        families = config.NOTEBOOK_FAMILIES[notebook_id]
    except KeyError:
        raise ValueError(f"Unsupported notebook: {notebook_id}") from None
    if len(set(families)) != len(families) or not set(families) <= config.MODEL_CATALOG.keys():
        raise ValueError(f"Invalid model families for notebook {notebook_id}")
    return families


def get_jobs(notebook_id=13):
    return tuple(f"{family} {study}" for study in PANELS for family in get_families(notebook_id))


def get_modes(notebook_id=13):
    jobs = get_jobs(notebook_id)
    modes = {
        family: tuple(job for job in jobs if job.split()[0] == family)
        for family in get_families(notebook_id)
    }
    if notebook_id == 13:
        # Preserve the original Mac/Colab worker allocation and mode order.
        return {
            "RF": modes["RF"][1:], "RF_E00": modes["RF"][:1],
            "XGB": modes["XGB"], "ALL": jobs, "EVALUATION": (), "FINAL": (),
            "COLAB": modes["RF"][:1] + modes["XGB"],
        }
    modes.update({name.replace(" ", "_"): (name,) for name in jobs})
    modes.update(ALL=jobs, EVALUATION=())
    return modes


# Historical public names are also consumed by the MLflow importer.
JOBS = get_jobs()
MODES = get_modes()
EXTENDED_FAMILIES = get_families(14)


def shared_folder(local, override=None, *, notebook_id=13):
    """Find the notebook's synced folder; explicit overrides are exact paths."""
    get_families(notebook_id)
    name = config.NOTEBOOK13_FOLDER if notebook_id == 13 else f"nb{notebook_id}_parallel"
    if override:
        return Path(override).expanduser()
    if not local:
        return config.CACHE_ROOT / name
    cloud = Path.home() / "Library/CloudStorage"
    folders = list(cloud.glob(f"GoogleDrive-*/*/HYDROSIGHT/{name}"))
    if len(folders) != 1:
        raise FileNotFoundError("Run Colab setup first. Wait for Drive sync or set SHARED_DIR.")
    return folders[0]


@contextmanager
def _publish(path):
    """A partial write must never appear under a completed filename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def share_panel(folder, panel=None):
    """Colab publishes once. The local worker reads exactly the same ordered rows."""
    path = folder / "development.parquet"
    if panel is not None and not path.exists():
        with _publish(path) as temp:
            panel.to_parquet(temp, index=False)
    if not path.is_file():
        raise FileNotFoundError(f"Wait for the Colab export to sync: {path}")
    saved = pd.read_parquet(path)
    if panel is None:
        panel = saved
    else:
        pd.testing.assert_frame_equal(panel.reset_index(drop=True), saved, check_exact=True)
    digest = sha256(path.read_bytes()).hexdigest()
    return panel, digest


def _spec(family):
    try:
        return config.MODEL_CATALOG[family]
    except KeyError:
        raise ValueError(f"Unknown model family: {family}") from None


def _device(family, device):
    config.search_jobs(device)
    return device if device in _spec(family).get("devices", {}) else "cpu"


def search_settings(family, width, device):
    """Resolve a catalog entry lazily and return independent search settings."""
    spec = _spec(family)
    actual_device = _device(family, device)
    params = deepcopy(spec["params"])
    params.update(deepcopy(spec.get("devices", {}).get(actual_device, {})))
    grid = deepcopy(spec["grid"])
    if "width_grid_parameter" in spec:
        grid[spec["width_grid_parameter"]][-1] = width
    module, class_name = spec["class"].rsplit(".", 1)
    try:
        estimator_class = getattr(import_module(module), class_name)
    except ImportError as error:
        raise ImportError(f"{family} requires {spec['distribution']}; install its research dependencies.") from error
    return estimator_class(**params), grid


def protocol(panel_id, n_iter, *, notebook_id=13):
    """Preserve the legacy digest; bind new runs to the full declared contract."""
    families = get_families(notebook_id)
    if notebook_id == 13:
        settings = [panel_id, PANELS, n_iter, config.RANDOM_STATE, config.CV_PARAMS,
                    config.rf_param_dist("V2"), config.XGB_COMMON, config.XGB_PARAM_DIST,
                    config.SELECTION_BUDGET, config.CACHE_VERSION]
    else:
        settings = {
            "protocol_version": config.SHARED_SEARCH_PROTOCOL_VERSION,
            "notebook": notebook_id, "panel": panel_id, "jobs": get_jobs(notebook_id),
            "panels": PANELS, "base_features": config.NOTEBOOK13_BASE_FEATURES,
            "n_iter": n_iter, "seed": config.RANDOM_STATE, "cv": config.CV_PARAMS,
            "calendar": [config.DEVELOPMENT_START, config.DEVELOPMENT_END],
            "budget": config.SELECTION_BUDGET, "cache_version": config.CACHE_VERSION,
            "families": {family: _spec(family) for family in families},
        }
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _cache_group(notebook_id, signature, family):
    """Keep new research caches separate, including optional estimator versions."""
    distribution = _spec(family)["distribution"]
    version = metadata.version(distribution)
    digest = sha256(f"{distribution}=={version}".encode()).hexdigest()
    return f"nb{notebook_id}_{signature}_{family}_{digest}"


def _row_id(frame):
    keys = frame[list(config.EXCLUDED_COLUMNS)]
    data = keys.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return sha256(data.encode()).hexdigest()


def _file(folder, name, signature=None, *, notebook_id=13):
    if name not in get_jobs(notebook_id):
        raise ValueError(f"Unknown job for notebook {notebook_id}: {name}")
    if notebook_id != 13:
        if not isinstance(signature, str) or len(signature) != 64 or any(
            char not in "0123456789abcdef" for char in signature
        ):
            raise ValueError("Expected a SHA-256 protocol signature.")
        folder = folder / f"nb{notebook_id}_results" / signature
    return folder / (name.replace(" ", "_") + ".npz")


def run_search(folder, name, folds, signature, n_iter, device, allow_fit, *, notebook_id=13):
    """Save each completed search separately so either machine can resume."""
    path = _file(folder, name, signature, notebook_id=notebook_id)
    if notebook_id != 13:
        digest = sha256((folder / "development.parquet").read_bytes()).hexdigest()
        if signature != protocol(digest, n_iter, notebook_id=notebook_id):
            raise ValueError("Incompatible research panel or search settings.")
    if path.exists():
        read_result(folder, name, folds[5], signature, notebook_id=notebook_id)
        print("Completed:", name)
        return
    family, study = name.split()
    width = folds[2].shape[1]
    if width != config.N_FEATURES["V2"] + len(PANELS[study]):
        raise ValueError(f"Unexpected predictors for {name}")
    if notebook_id != 13:
        expected = [*config.NOTEBOOK13_BASE_FEATURES, *PANELS[study]]
        if list(folds[2].columns) != expected:
            raise ValueError(f"Unexpected predictor order for {name}")
    estimator, grid = search_settings(family, width, device)
    cache = {} if notebook_id == 13 else {"cache_group": _cache_group(notebook_id, signature, family)}
    search = training.run_randomized_search(
        estimator, grid, name, folds, version="V3", n_iter=n_iter, allow_fit=allow_fit, **cache
    )
    training.display_search_results(search, limit=3)
    winner = clone(estimator).set_params(**search.best_params_)
    _, labels, scores = training.train_model(
        winner, folds, name, version="V3", allow_fit=False, **cache,
    )
    info = dict(name=name, signature=signature, params=search.best_params_,
                recall=search.best_score_, search=search.cv_results_,
                device=_device(family, device), host=platform.machine(),
                sklearn=sklearn.__version__, python=platform.python_version())
    if notebook_id == 13 and family == "XGB":
        info["xgboost"] = import_module("xgboost").__version__
    if notebook_id != 13:
        distribution = _spec(family)["distribution"]
        versions = {
            package: metadata.version(package)
            for package in dict.fromkeys(("scikit-learn", "numpy", "pandas", "scipy", "joblib", distribution))
        }
        info.update(notebook=notebook_id, family=family, distribution=distribution,
                    distribution_version=versions[distribution], versions=versions,
                    protocol_version=config.SHARED_SEARCH_PROTOCOL_VERSION)
    arrays = {}
    for fold, frame in folds[5].items():
        arrays[f"rows_{fold}"] = _row_id(frame)
        values = labels[fold]
        arrays[f"labels_{fold}"] = values if notebook_id == 13 else np.asarray(values).reshape(-1)
        arrays[f"scores_{fold}"] = scores[fold]
    with _publish(path) as temp:
        with temp.open("wb") as output:
            np.savez_compressed(output, info=json.dumps(info, default=lambda x: x.item()), **arrays)
    print("Saved:", path.name)


def read_result(folder, name, validation, signature, *, notebook_id=13):
    labels, scores = {}, {}
    with np.load(_file(folder, name, signature, notebook_id=notebook_id), allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        if info["name"] != name or info["signature"] != signature:
            raise ValueError(f"Incompatible search for {name}. Check data and settings.")
        if notebook_id != 13 and (info.get("notebook") != notebook_id
                                  or info.get("family") != name.split()[0]):
            raise ValueError(f"Incompatible notebook or family for {name}")
        for fold, frame in validation.items():
            if data[f"rows_{fold}"].item() != _row_id(frame):
                raise ValueError(f"Validation rows differ for {name}, fold {fold}")
            labels[fold] = data[f"labels_{fold}"]
            scores[fold] = data[f"scores_{fold}"]
            for values in (labels[fold], scores[fold]):
                if values.shape != (len(frame),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid predictions for {name}")
            if not np.isin(labels[fold], [0, 1]).all() or not np.logical_and(
                scores[fold] >= 0, scores[fold] <= 1
            ).all():
                raise ValueError(f"Invalid classes or probabilities for {name}")
    return labels, scores, info


def collect(folder, validation, signature, *, notebook_id=13):
    jobs = get_jobs(notebook_id)
    missing = [name for name in jobs
               if not _file(folder, name, signature, notebook_id=notebook_id).exists()]
    if missing:
        print("Waiting for:", ", ".join(missing))
        return None
    predictions, scores, parameters, recalls = {}, {}, {}, {}
    for name in jobs:
        predictions[name], scores[name], info = read_result(
            folder, name, validation, signature, notebook_id=notebook_id,
        )
        parameters[name], recalls[name] = info["params"], info["recall"]
        print(name, info["host"], info["device"], f'{info["recall"]:.2%}')
    return predictions, scores, parameters, recalls
