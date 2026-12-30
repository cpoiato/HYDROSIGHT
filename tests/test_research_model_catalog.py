"""Research catalogue contracts using only synthetic data and temporary caches."""
from copy import deepcopy
from hashlib import sha256
from importlib import import_module, util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import config, shared_search as shared, training


def test_legacy_contract_is_frozen():
    assert shared.protocol("step44-regression-panel", 50) == (
        "e40c56687d6e5965e9e3145f97d8844c5b7c340379e12cb097e46853db50ef93"
    )
    assert shared.get_jobs() == shared.JOBS
    assert shared.get_modes() == shared.MODES
    assert list(shared.MODES) == ["RF", "RF_E00", "XGB", "ALL", "EVALUATION", "FINAL", "COLAB"]
    assert shared.MODES["COLAB"] == ("RF E00", *shared.MODES["XGB"])
    assert len(shared.JOBS) == 8


def test_modes_are_generated_from_notebook_family_configuration(monkeypatch):
    families = ("CAT", "LGBM", "ET", "EBM")
    assert shared.get_families(14) == families
    jobs = shared.get_jobs(14)
    modes = shared.get_modes(14)
    assert len(jobs) == 16 and set(jobs).isdisjoint(shared.JOBS)
    assert modes["ALL"] == jobs and modes["EVALUATION"] == ()
    assert "FINAL" not in modes
    for family in families:
        assert modes[family] == tuple(f"{family} {study}" for study in shared.PANELS)
        assert modes[f"{family}_E16"] == (f"{family} E16",)
    # Adding a model requires no changes in the executor or modes.
    monkeypatch.setitem(config.MODEL_CATALOG, "NEW", deepcopy(config.MODEL_CATALOG["ET"]))
    monkeypatch.setitem(config.NOTEBOOK_FAMILIES, 15, ("NEW",))
    assert shared.get_modes(15)["NEW"] == tuple(f"NEW {study}" for study in shared.PANELS)
    with pytest.raises(ValueError, match="Unsupported notebook"):
        shared.get_jobs(99)


def test_lazy_imports_and_unknown_family():
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
from hydrosight.modeling import shared_search as s
s.get_modes(14)
s.protocol("panel", 50, notebook_id=14)
assert not {"catboost", "lightgbm", "interpret", "xgboost"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True,
                   env={**os.environ, "PYTHONPATH": str(root / "src")})
    with pytest.raises(ValueError, match="Unknown model family"):
        shared.search_settings("TYPO", 19, "cpu")


def test_protocol_fingerprints_and_folders_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_ROOT", tmp_path)
    historic = shared.protocol("panel", 50)
    signature = shared.protocol("panel", 50, notebook_id=14)
    assert historic != signature
    assert signature != shared.protocol("panel", 49, notebook_id=14)
    assert signature != shared.protocol("changed", 50, notebook_id=14)
    monkeypatch.setitem(config.MODEL_CATALOG["ET"]["grid"], "n_estimators", [5])
    assert signature != shared.protocol("panel", 50, notebook_id=14)
    assert historic == shared.protocol("panel", 50)
    assert shared.shared_folder(False) == tmp_path / "nb13_parallel"
    assert shared.shared_folder(False, notebook_id=14) == tmp_path / "nb14_parallel"
    assert shared._file(tmp_path, "RF E13") == tmp_path / "RF_E13.npz"
    assert shared._file(tmp_path, "ET E13", signature, notebook_id=14) == (
        tmp_path / "nb14_results" / signature / "ET_E13.npz"
    )
    with pytest.raises(ValueError, match="Unknown job"):
        shared._file(tmp_path, "ET E13")
    with pytest.raises(ValueError, match="SHA-256"):
        shared._file(tmp_path, "ET E13", "../unsafe", notebook_id=14)


def test_catalog_settings_are_copied_and_devices_selected():
    first, grid = shared.search_settings("RF", 20, "cuda")
    assert first.n_jobs == config.CPU_JOBS
    assert grid["max_features"][-1] == 20
    grid["max_features"][-1] = 999
    _, next_grid = shared.search_settings("RF", 21, "cpu")
    assert next_grid["max_features"][-1] == 21
    assert shared._device("CAT", "cuda") == "cuda"
    assert shared._device("ET", "cuda") == shared._device("LGBM", "cuda") == "cpu"
    assert shared._device("EBM", "cuda") == "cpu"
    with pytest.raises(ValueError, match="Expected"):
        shared.search_settings("RF", 19, "invalid")


def test_cache_namespace_includes_family_library_version(monkeypatch):
    sig = shared.protocol("panel", 50, notebook_id=14)
    monkeypatch.setattr(shared.metadata, "version", lambda _: "1")
    one = shared._cache_group(14, sig, "ET")
    assert one.isidentifier()
    assert one != shared._cache_group(15, sig, "ET")
    assert one != shared._cache_group(14, sig, "RF")
    monkeypatch.setattr(shared.metadata, "version", lambda _: "2")
    assert one != shared._cache_group(14, sig, "ET")


def fixture_folds():
    columns = list(config.NOTEBOOK13_BASE_FEATURES)
    rng = np.random.default_rng(42)
    folds = [None] * 10
    folds[5], folds[6], folds[7], folds[8], folds[9] = {}, {}, {}, {}, {}
    for fold in (1, 2, 3):
        x = pd.DataFrame(rng.integers(0, 5, size=(40, len(columns))), columns=columns)
        y = pd.Series(np.tile([0, 1], 20), name=config.TARGET)
        val = x.iloc[:12].copy()
        target = y.iloc[:12].copy()
        frame = val.assign(cell_id=[f"S{i:02d}" for i in range(len(val))],
                           reference_date=pd.Timestamp(2020, fold, 1), target_6m=target)
        folds[5][fold], folds[6][fold], folds[7][fold] = frame, x, y
        folds[8][fold], folds[9][fold] = val, target
    folds[2] = pd.concat(list(folds[6].values()), ignore_index=True)
    return folds


@pytest.mark.parametrize("family, module, small_grid", [
    ("CAT", "catboost", {"iterations": [3], "depth": [2]}),
    ("LGBM", "lightgbm", {"n_estimators": [3], "min_child_samples": [2]}),
    ("ET", "sklearn.ensemble", {"n_estimators": [3], "max_depth": [2]}),
    ("EBM", "interpret.glassbox", {"max_rounds": [5], "interactions": [0], "max_bins": [16]}),
])
def test_real_estimator_search_and_cache_replay(family, module, small_grid, tmp_path, monkeypatch):
    if util.find_spec(module.split(".")[0]) is None:
        if os.environ.get("HYDROSIGHT_REQUIRE_RESEARCH_MODELS") == "1":
            pytest.fail(f"Required research dependency missing: {module}")
        pytest.skip(f"Optional research dependency missing: {module}")
    import_module(module)  # A broken installed dependency must fail, not skip.
    original, grid = shared.search_settings(family, 19, "cpu")
    # Verify that the declared grid is accepted by real estimator APIs.
    from sklearn.base import clone
    from sklearn.model_selection import ParameterSampler
    for params in ParameterSampler(grid, n_iter=5, random_state=42):
        clone(original).set_params(**params)

    spec = deepcopy(config.MODEL_CATALOG[family])
    # Use a real sampled catalog configuration; reduce only expensive limits.
    sampled = next(iter(ParameterSampler(grid, n_iter=1, random_state=42)))
    spec["grid"] = {**{key: [value] for key, value in sampled.items()}, **small_grid}
    spec.pop("width_grid_parameter", None)
    for params in [spec["params"], *spec.get("devices", {}).values()]:
        for key in ("n_jobs", "thread_count"):
            if key in params:
                params[key] = 1
    monkeypatch.setitem(config.MODEL_CATALOG, family, spec)
    cache = tmp_path / "cache"
    monkeypatch.setitem(config.CACHE_DIRS, "V3", cache)
    folds = fixture_folds()
    folder = tmp_path / "exchange"
    _, digest = shared.share_panel(folder, pd.concat(list(folds[5].values()), ignore_index=True))
    signature = shared.protocol(digest, 1, notebook_id=14)
    job = f"{family} E00"

    with pytest.raises(training.CacheMiss):
        shared.run_search(folder, job, folds, signature, 1, "cpu", False, notebook_id=14)
    shared.run_search(folder, job, folds, signature, 1, "cpu", True, notebook_id=14)
    path = shared._file(folder, job, signature, notebook_id=14)
    digest = sha256(path.read_bytes()).hexdigest()
    labels, scores, info = shared.read_result(folder, job, folds[5], signature, notebook_id=14)
    assert info["notebook"] == 14 and info["family"] == family
    assert info["distribution_version"]
    assert info["versions"][info["distribution"]] == info["distribution_version"]
    assert all(values.shape == (12,) for values in scores.values())
    group = shared._cache_group(14, signature, family)
    assert len(list((cache / group).glob("*.joblib"))) == 3
    assert not list(cache.glob("*.joblib"))

    def no_fit(*args, **kwargs):
        pytest.fail("Replay must not fit again")

    monkeypatch.setattr(training, "fit_estimator", no_fit)
    shared.run_search(folder, job, folds, signature, 1, "cpu", False, notebook_id=14)
    assert sha256(path.read_bytes()).hexdigest() == digest
    # Even if the exchange file is lost, the same isolated fold cache is sufficient.
    path.unlink()
    shared.run_search(folder, job, folds, signature, 1, "cpu", False, notebook_id=14)
    replay_labels, replay_scores, _ = shared.read_result(
        folder, job, folds[5], signature, notebook_id=14,
    )
    for fold in scores:
        np.testing.assert_array_equal(replay_labels[fold], labels[fold])
        np.testing.assert_array_equal(replay_scores[fold], scores[fold])
    with pytest.raises(ValueError, match="Incompatible research"):
        shared.run_search(folder, job, folds, signature, 2, "cpu", False, notebook_id=14)


def test_collect_requires_all_enabled_jobs(tmp_path):
    folds = fixture_folds()
    validation = folds[5]
    signature = shared.protocol("fixture", 1, notebook_id=14)
    assert shared.collect(tmp_path, validation, signature, notebook_id=14) is None
    for name in shared.get_jobs(14):
        path = shared._file(tmp_path, name, signature, notebook_id=14)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = dict(name=name, signature=signature, notebook=14, family=name.split()[0],
                    params={}, recall=0.5, host="fixture", device="cpu")
        arrays = {}
        for fold, frame in validation.items():
            arrays[f"rows_{fold}"] = shared._row_id(frame)
            arrays[f"labels_{fold}"] = np.zeros(len(frame), dtype=int)
            arrays[f"scores_{fold}"] = np.full(len(frame), 0.1)
        np.savez_compressed(path, info=json.dumps(info), **arrays)
    predictions, scores, params, recalls = shared.collect(
        tmp_path, validation, signature, notebook_id=14,
    )
    assert tuple(predictions) == tuple(scores) == tuple(params) == tuple(recalls) == shared.get_jobs(14)


@pytest.mark.parametrize("cpus, parallel", [(2, True), (6, True), (6, False)])
def test_controller_forest_checkpoints_match_standard_search(tmp_path, monkeypatch, cpus, parallel):
    """Use tiny synthetic folds only. No course dataset or notebook execution."""
    folds = fixture_folds()
    normal, compact = tmp_path / "normal", tmp_path / "compact"
    monkeypatch.setitem(config.CACHE_DIRS, "V3", tmp_path / "trees")
    estimator, _ = shared.search_settings("RF", 19, "cpu")
    estimator.set_params(n_jobs=1, n_estimators=5)
    monkeypatch.setattr(shared, "search_settings", lambda *_: (estimator, {"max_depth": [2, 4]}))
    monkeypatch.delenv("HYDROSIGHT_COLAB_WORKER", raising=False)
    monkeypatch.setenv("HYDROSIGHT_PARALLEL_RF_FOLDS", str(int(parallel)))
    monkeypatch.setattr(training.joblib, "cpu_count", lambda: cpus)
    signature = shared.protocol("synthetic", 2)
    job = "RF E00"
    shared.run_search(normal, job, folds, signature, 2, "cpu", True)
    monkeypatch.setenv("HYDROSIGHT_COLAB_WORKER", "1")
    shared.run_search(compact, job, folds, signature, 2, "cpu", True)
    original = shared.read_result(normal, job, folds[5], signature)
    resumed = shared.read_result(compact, job, folds[5], signature)
    assert original[2] == resumed[2]
    for fold in folds[5]:
        for index in (0, 1):
            np.testing.assert_array_equal(original[index][fold], resumed[index][fold])
    files = list((compact / "fold_predictions").glob("*.npz"))
    assert len(files) == 6
    (compact / "RF_E00.npz").unlink()
    files[0].unlink()
    from unittest.mock import Mock
    fit = Mock(wraps=training.fit_estimator)
    monkeypatch.setattr(training, "fit_estimator", fit)
    shared.run_search(compact, job, folds, signature, 2, "cpu", True)
    assert fit.call_count == 1
    assert fit.call_args.args[0].n_jobs == (2 if parallel and cpus == 6 else 1)
    (compact / "RF_E00.npz").unlink()
    shared.run_search(compact, job, folds, signature, 2, "cpu", False)
    assert fit.call_count == 1
    assert fit.call_args.args[0].n_jobs == (2 if parallel and cpus == 6 else 1)
    (compact / "RF_E00.npz").unlink()
    folds[8][1] = folds[8][1].iloc[::-1]
    with pytest.raises(training.CacheMiss):
        shared.run_search(compact, job, folds, signature, 2, "cpu", False)
