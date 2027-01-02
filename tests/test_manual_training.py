"""Operational fit contract; all learning uses small synthetic fixtures only."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import config, manual_training as manual


@pytest.fixture
def panel():
    months = pd.date_range("2003-01-01", periods=200, freq="MS")
    keys = pd.MultiIndex.from_product([months, ["s1", "s2"]],
                                      names=[config.REFERENCE_DATE, config.SECTOR_ID])
    frame = keys.to_frame(index=False)
    frame[config.TARGET] = np.arange(len(frame)) % 2
    for col in config.final_candidate_features(config.OPERATIONAL_CATBOOST):
        frame[col] = np.arange(len(frame)) % 7
    return frame


def checked(panel):
    dates = panel[config.REFERENCE_DATE]
    last = dates.max()
    return {"data_checks": "PASS", "horizon_months": 6, "last_reference": str(last.date()),
            "label_window_end": str((last + pd.DateOffset(months=5) + pd.offsets.MonthEnd()).date()),
            "sectors": 2, "rows": len(panel), "months": dates.nunique(),
            "coverage_status": "provisional"}


def test_window(panel):
    x, y, window = manual.select_training_rows(panel.iloc[::-1], checked(panel))
    assert list(x) == list(config.final_candidate_features(config.OPERATIONAL_CATBOOST))
    assert len(x) == len(y) == 192 * 2
    assert window["actual_months"] == 192
    short = panel.tail(12)
    assert manual.select_training_rows(short, checked(short))[2]["actual_months"] == 6


@pytest.mark.parametrize("problem", ["duplicate", "future", "wrong_order", "nan", "missing_month", "immature"])
def test_rejects_bad_data(panel, problem):
    report = checked(panel)
    if problem == "duplicate":
        panel.iloc[0] = panel.iloc[1]
    elif problem == "future":
        panel.loc[0, config.REFERENCE_DATE] = pd.Timestamp("2050-01-01")
    elif problem == "wrong_order":
        panel = panel[panel.columns[::-1]]
    elif problem == "nan":
        panel[config.V4_BLOCKS[0]] = float("nan")
    elif problem == "missing_month":
        panel = panel.iloc[2:]
    else:
        report["label_window_end"] = report["last_reference"]
    with pytest.raises(ValueError):
        manual.select_training_rows(panel, report)


def test_one_fit_native_bundle(panel, tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    fit = manual.training.fit_estimator
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return fit(*args, **kwargs)
    monkeypatch.setattr(manual.training, "fit_estimator", counted)
    result = manual._fit_bundle(panel, checked(panel), tmp_path, {"fixture": True})
    assert calls == [1]
    assert json.loads((tmp_path / "manifest.json").read_text()) == result
    assert manual._hash(tmp_path / "catboost.cbm") == result["model_sha256"]
    assert result["diagnostics"]["native_reload_exact"]
    assert result["diagnostics"]["scope"] == "training_rows_only"
    assert result["production_approved"] is False and result["registry_version"] is None
    assert result["parameters"]["iterations"] == 500
    assert len(result["features"]) == 23


def test_ci_guard(monkeypatch):
    monkeypatch.setenv("HYDROSIGHT_CONTAINER", "1")
    monkeypatch.setenv("CI", "true")
    with pytest.raises(RuntimeError, match="manual only"):
        manual.prepare_manual_bundle("/does-not-exist")


def test_noncontainer_guard(monkeypatch):
    for key in ("CI", "GITHUB_ACTIONS", "COLAB_RELEASE_TAG", "HYDROSIGHT_CONTAINER"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="Docker"):
        manual.prepare_manual_bundle("/does-not-exist")


def test_dvc_pins_ignore_historical_training(tmp_path):
    import hashlib
    import yaml
    names = [manual.DATA_INPUTS[i] for i in (2, 3, 4, 5, 6, 7, 9)]
    entries = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        entries.append({"path": name, "hash": "md5", "md5": hashlib.md5(b"fixture").hexdigest(),
                        "size": 7})
    lock = {"stages": {"data": {"deps": entries},
                       "operational_training": {"deps": [{**entries[0], "md5": "bad"}]}}}
    (tmp_path / "dvc.lock").write_text(yaml.safe_dump(lock))
    assert manual._verify_locked_dependencies(tmp_path, names) == sorted(names)
    (tmp_path / names[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="reviewed DVC lock"):
        manual._verify_locked_dependencies(tmp_path, names)


def test_preflight_failures_release_reservation(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    output = tmp_path / "new-bundle"
    monkeypatch.setattr(manual, "_manual_guard", lambda: None)
    monkeypatch.setattr(manual.readiness.features, "PROJECT_ROOT", root)
    monkeypatch.setattr(manual, "_git", lambda *args: "" if "status" in args else "test")
    monkeypatch.setattr(manual, "subprocess", SimpleNamespace(run=lambda *args, **kwargs: None))
    def fail(_):
        raise ValueError("unavailable inputs")
    monkeypatch.setattr(manual, "_fingerprint", fail)
    with pytest.raises(ValueError, match="unavailable inputs"):
        manual.prepare_manual_bundle(output)
    assert not output.exists()
    assert not output.with_name(output.name + ".training").exists()
    output.mkdir()
    with pytest.raises(ValueError, match="new output"):
        manual.prepare_manual_bundle(output)


def test_atomic_run_and_existing_bundle(panel, tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    root = tmp_path / "repo"
    root.mkdir()
    output = tmp_path / "new-bundle"
    monkeypatch.setattr(manual, "_manual_guard", lambda: None)
    monkeypatch.setattr(manual.readiness.features, "PROJECT_ROOT", root)
    monkeypatch.setattr(manual, "_git", lambda *args: "" if "status" in args else "test")
    monkeypatch.setattr(manual, "subprocess", SimpleNamespace(run=lambda *args, **kwargs: None))
    monkeypatch.setattr(manual, "_fingerprint", lambda *_: {"fixture": "fixture"})
    monkeypatch.setattr(manual, "_verify_locked_dependencies", lambda *_: ["fixture"])
    monkeypatch.setattr(manual.readiness, "check_checkout", lambda: checked(panel))
    monkeypatch.setattr(manual.pd, "read_parquet", lambda *_: panel)
    manifest = manual.prepare_manual_bundle(output)
    assert manual._hash(output / "catboost.cbm") == manifest["model_sha256"]
    assert set(p.name for p in output.iterdir()) == {"catboost.cbm", "manifest.json"}
    assert not output.with_name(output.name + ".training").exists()
    with pytest.raises(ValueError, match="new output"):
        manual.prepare_manual_bundle(output)
    assert json.loads((output / "manifest.json").read_text()) == manifest
