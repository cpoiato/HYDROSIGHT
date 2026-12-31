"""Exercise Notebook 16 without real test rows or estimator training."""
import json
import os
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

import nbformat
import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import catboost_validation as study

BOOK = Path(__file__).parents[1] / "src/hydrosight/eda/notebooks/validation/16_final_model_validation.ipynb"


def test_review(monkeypatch):
    monkeypatch.delenv("HYDROSIGHT_NB16_APPROVAL", raising=False)
    book = nbformat.read(BOOK, 4)
    nbformat.validate(book)
    scope = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            exec(compile(cell.source, str(BOOK), "exec"), scope)
    assert scope["report"] is None
    assert study.digest(Path(study.__file__)) in BOOK.read_text()


def test_frozen_protocol():
    assert study.PARAMETERS == dict(depth=5, iterations=500, learning_rate=.01,
                                    l2_leaf_reg=1, bagging_temperature=.5, auto_class_weights="None")
    assert len(study.calendar()) == 19


def test_fixed_catboost():
    if find_spec("catboost") is None and os.getenv("HYDROSIGHT_REQUIRE_RESEARCH_MODELS") != "1":
        pytest.skip("CatBoost is optional in the lightweight development image.")
    params = study.estimator().get_params()
    assert params["random_seed"] == 42 and params["task_type"] == "CPU"


def test_denied_before_io(tmp_path):
    with pytest.raises(PermissionError):
        study.run(None, None, approval="yes", revision="synthetic")
    (tmp_path / "nb16-cat-v1").mkdir()
    with pytest.raises(FileExistsError):
        study.run(None, tmp_path, approval=study.APPROVAL, revision="synthetic")


def test_wrong_snapshot(tmp_path):
    path = tmp_path / next(iter(study.INPUTS))
    path.parent.mkdir()
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Snapshot"):
        study.run(tmp_path, tmp_path, approval=study.APPROVAL, revision="synthetic")
    assert not (tmp_path / "nb16-cat-v1").exists()


def test_synthetic_run(tmp_path, monkeypatch):
    # All tied model scores. Only the first sector is positive, except in July 2025.
    cfg = study.config
    dates = pd.date_range("2016-01", "2023-07", freq="MS").append(study.calendar())
    panel = pd.MultiIndex.from_product([dates, range(2516)], names=["reference_date", "cell_id"]).to_frame(index=False)
    panel["target_6m"] = ((panel.cell_id == 0) & (panel.reference_date < dates[-1])).astype(int)
    for name in (*cfg.NOTEBOOK13_BASE_FEATURES, *cfg.NOTEBOOK13_SPATIAL):
        panel[name] = 0
    panel.loc[(panel.cell_id == 2515) & (panel.reference_date >= "2024-01-01"), "breaks_last_60m"] = 1
    features, counts = [tmp_path / name for name in study.INPUTS]
    for path in (features, counts):
        path.parent.mkdir()
    panel.to_parquet(features, index=False)
    counts.write_text("cell_id,month,break_count\n0,1999-12-01,3\n0,2000-01-01,1\n2515,2023-12-01,1\n")
    for path in (features, counts):
        monkeypatch.setitem(study.INPUTS, path.relative_to(tmp_path).as_posix(), study.digest(path, "md5"))
    fake = Mock(classes_=[0, 1])
    fake.get_params.return_value = study.PARAMETERS
    fake.predict_proba.side_effect = lambda x: np.full((len(x), 2), .5)
    fake.save_model.side_effect = lambda path: Path(path).write_bytes(b"stub")
    monkeypatch.setattr(study, "estimator", lambda: fake)
    report = study.run(tmp_path, tmp_path, approval=study.APPROVAL, revision="synthetic")
    fake.fit.assert_called_once()
    predictors, target = fake.fit.call_args.args
    assert predictors.shape == (228956, 23) and target.sum() == 91
    assert predictors.breaks_121_192m.sum() == 1
    assert "target_6m" not in predictors
    output = tmp_path / "nb16-cat-v1"
    assert json.loads((output / "complete.json").read_text()) == report
    assert study.reopen(tmp_path) == report
    assert report["metrics"]["B05"] == report["metrics"]["CatBoost"]
    rows = report["metrics"]["CatBoost"]
    assert len(rows) == 22 and rows[18]["recall_pct"] is None
    assert rows[-1]["hits"] == 18 and rows[-1]["selected"] == 19 * 252
    assert rows[-1]["recall_pct"] == 100 and rows[-2]["positives"] == 6
    with pytest.raises(FileExistsError):
        study.run(tmp_path, tmp_path, approval=study.APPROVAL, revision="synthetic")
    fake.fit.assert_called_once()


def test_incomplete_or_missing(tmp_path):
    assert study.reopen(tmp_path) is None
    (tmp_path / "nb16-cat-v1").mkdir()
    with pytest.raises(FileExistsError):
        study.reopen(tmp_path)
    with pytest.raises(FileNotFoundError, match="features.parquet"):
        study.find_inputs([tmp_path])


def test_drive_resolution(tmp_path, monkeypatch):
    sample = tmp_path / "features_canonical.parquet"
    sample.write_bytes(b"sample")
    monkeypatch.setattr(study, "INPUTS", {"a/features.parquet": study.digest(sample, "md5")})
    assert study.find_inputs([tmp_path]) == [sample]
    sample.write_bytes(b"invalid")
    with pytest.raises(FileNotFoundError):
        study.find_inputs([tmp_path])
