"""Exchange Notebook 13 development data and predictions, never fitted models."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from . import config, training

# Public aliases retained for notebooks and the historical exchange protocol.
DIAMETER = config.NOTEBOOK13_DIAMETER
SPATIAL = config.NOTEBOOK13_SPATIAL
PANELS = config.NOTEBOOK13_PANELS
JOBS = tuple(f"{family} {study}" for study in PANELS for family in ("RF", "XGB"))
MODES = {
    "RF": ("RF E13", "RF E16", "RF E21"),
    "RF_E00": ("RF E00",),
    "XGB": tuple(job for job in JOBS if job.startswith("XGB")),
    "ALL": JOBS,
    "EVALUATION": (),
    "FINAL": (),
}
MODES["COLAB"] = MODES["RF_E00"] + MODES["XGB"]
EXTENDED_FAMILIES = ("CAT", "LGBM", "ET", "EBM")


def get_jobs(notebook_id=13):
    if notebook_id == 13:
        return JOBS

    if notebook_id == 14:
        return tuple(
            f"{family} {study}"
            for study in PANELS
            for family in EXTENDED_FAMILIES
        )

    raise ValueError(f"Unsupported notebook: {notebook_id}")


def get_modes(notebook_id=13):
    if notebook_id == 13:
        return MODES

    jobs = get_jobs(notebook_id)

    modes = {
        family: tuple(
            job for job in jobs
            if job.startswith(f"{family} ")
        )
        for family in EXTENDED_FAMILIES
    }

    modes.update({
        "ALL": jobs,
        "EVALUATION": (),
        "FINAL": (),
    })

    return modes


def shared_folder(local, override=None):
    """Find one synced folder. An explicit path also supports manual transfers."""
    if override:
        return Path(override).expanduser()
    if not local:
        return config.CACHE_ROOT / config.NOTEBOOK13_FOLDER
    cloud = Path.home() / "Library/CloudStorage"
    folders = list(cloud.glob(f"GoogleDrive-*/*/HYDROSIGHT/{config.NOTEBOOK13_FOLDER}"))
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


def search_settings(family, width, device):
    if family == "RF":
        grid = config.rf_param_dist("V2")
        grid["max_features"][-1] = width
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=config.CPU_JOBS), grid
    from xgboost import XGBClassifier
    return XGBClassifier(**config.xgb_params(config.XGB_COMMON, device=device)), config.XGB_PARAM_DIST


def protocol(panel_id, n_iter):
    """Any change to data, feature order, search space or split invalidates the exchange."""
    settings = [panel_id, PANELS, n_iter, config.RANDOM_STATE, config.CV_PARAMS,
                config.rf_param_dist("V2"), config.XGB_COMMON, config.XGB_PARAM_DIST,
                config.SELECTION_BUDGET, config.CACHE_VERSION]
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _row_id(frame):
    keys = frame[list(config.EXCLUDED_COLUMNS)]
    data = keys.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return sha256(data.encode()).hexdigest()


def _file(folder, name):
    return folder / (name.replace(" ", "_") + ".npz")


def run_search(folder, name, folds, signature, n_iter, device, allow_fit):
    """Save each completed search separately so either machine can resume."""
    if name not in JOBS:
        raise ValueError(name)
    path = _file(folder, name)
    if path.exists():
        read_result(folder, name, folds[5], signature)
        print("Completed:", name)
        return
    family, study = name.split()
    width = folds[2].shape[1]
    if width != config.N_FEATURES["V2"] + len(PANELS[study]):
        raise ValueError(f"Unexpected predictors for {name}")
    estimator, grid = search_settings(family, width, device)
    search = training.run_randomized_search(
        estimator, grid, name, folds, version="V3", n_iter=n_iter, allow_fit=allow_fit
    )
    training.display_search_results(search, limit=3)
    winner = clone(estimator).set_params(**search.best_params_)
    _, labels, scores = training.train_model(winner, folds, name, version="V3", allow_fit=False)
    info = dict(name=name, signature=signature, params=search.best_params_,
                recall=search.best_score_, search=search.cv_results_,
                device="cpu" if family == "RF" else device, host=platform.machine(),
                sklearn=sklearn.__version__, python=platform.python_version())
    if family == "XGB":
        import xgboost
        info["xgboost"] = xgboost.__version__
    arrays = {}
    for fold, frame in folds[5].items():
        arrays[f"rows_{fold}"] = _row_id(frame)
        arrays[f"labels_{fold}"] = labels[fold]
        arrays[f"scores_{fold}"] = scores[fold]
    with _publish(path) as temp:
        with temp.open("wb") as output:
            np.savez_compressed(output, info=json.dumps(info, default=lambda x: x.item()), **arrays)
    print("Saved:", path.name)


def read_result(folder, name, validation, signature):
    labels, scores = {}, {}
    with np.load(_file(folder, name), allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        if info["name"] != name or info["signature"] != signature:
            raise ValueError(f"Incompatible search for {name}. Check data and settings.")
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


def collect(folder, validation, signature):
    missing = [name for name in JOBS if not _file(folder, name).exists()]
    if missing:
        print("Waiting for:", ", ".join(missing))
        return None
    predictions, scores, parameters, recalls = {}, {}, {}, {}
    for name in JOBS:
        predictions[name], scores[name], info = read_result(folder, name, validation, signature)
        parameters[name], recalls[name] = info["params"], info["recall"]
        print(name, info["host"], info["device"], f'{info["recall"]:.2%}')
    return predictions, scores, parameters, recalls
