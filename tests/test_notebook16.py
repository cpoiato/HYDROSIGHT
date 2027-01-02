"""Exercise Notebook 16 without real test rows or estimator training."""
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import nbformat
import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import catboost_validation as study

BOOK = Path(__file__).parents[1] / "src/hydrosight/eda/notebooks/validation/16_final_model_validation.ipynb"


@pytest.fixture(autouse=True)
def optional_catboost(monkeypatch):
    """Allow setup in the lightweight image while keeping strict CI imports real."""
    if os.getenv("HYDROSIGHT_REQUIRE_RESEARCH_MODELS") != "1" and find_spec("catboost") is None:
        module = ModuleType("catboost")
        module.CatBoostClassifier = Mock(side_effect=AssertionError("Unexpected estimator construction"))
        monkeypatch.setitem(sys.modules, "catboost", module)


def cells():
    book = nbformat.read(BOOK, 4)
    nbformat.validate(book)
    return [cell.source for cell in book.cells if cell.cell_type == "code"
            and not cell.source.startswith("# Initialize the HYDROSIGHT checkout")]


def test_review(monkeypatch):
    monkeypatch.delenv("NB16_OUTPUT", raising=False)
    with pytest.raises(RuntimeError, match="Explicit final evaluation authorization"):
        exec(cells()[0], {})
    assert "randomized_search" not in BOOK.read_text()


def test_wrong_snapshot(tmp_path):
    path = tmp_path / next(iter(study.INPUTS))
    path.parent.mkdir()
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Snapshot"):
        study.reserve(tmp_path / "out", tmp_path, [], {}, "test")
    assert not (tmp_path / "out").exists()


def test_synthetic_run(tmp_path, monkeypatch):
    # All tied model scores. Only the first sector is positive, except in July 2025.
    from hydrosight.eda import candidate_notebook
    from hydrosight.modeling import data_preparation as data
    output = tmp_path / "nb16-cat-v1"
    monkeypatch.setenv("NB16_OUTPUT", str(output))
    monkeypatch.setenv("NB16_CONFIRM_FINAL_EVALUATION", "1")
    monkeypatch.setattr(candidate_notebook, "initialize", lambda project, n: (project, "synthetic"))
    monkeypatch.setattr(candidate_notebook, "retrieve_data", Mock())
    scope = {"candidate_root": tmp_path}
    tmp_path = tmp_path / "data/pipeline"
    tmp_path.mkdir(parents=True)
    cfg = study.config
    dates = pd.date_range("2016-01", "2023-07", freq="MS").append(data.holdout_months())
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
    fake.get_params.return_value = {}
    fake.predict_proba.side_effect = lambda x: np.full((len(x), 2), .5)
    fake.save_model.side_effect = lambda path: Path(path).write_bytes(b"stub")
    setup, split, fit, *rest = cells()
    exec(setup, scope)
    exec(split, scope)
    factory = Mock(return_value=fake)
    scope["CatBoostClassifier"] = factory
    exec(fit, scope)
    factory.assert_called_once_with(iterations=500, depth=5, learning_rate=.01, l2_leaf_reg=1,
                                    bootstrap_type="Bayesian", bagging_temperature=.5,
                                    auto_class_weights="None", random_seed=42, task_type="CPU",
                                    loss_function="Logloss", verbose=False, allow_writing_files=False)
    for source in rest:
        exec(source, scope)
    report = json.loads((output / "complete.json").read_text())
    assert report["metrics"] == scope["metrics"]
    fake.fit.assert_called_once()
    predictors, target = fake.fit.call_args.args
    assert predictors.shape == (228956, 23) and target.sum() == 91
    assert predictors.breaks_121_192m.sum() == 1
    assert "target_6m" not in predictors
    assert scope["history"].month.min() == pd.Timestamp("2000-01-01")
    assert report["metrics"]["B05"] == report["metrics"]["CatBoost"]
    rows = report["metrics"]["CatBoost"]
    assert len(rows) == 22 and rows[18]["recall_pct"] is None
    assert rows[-1]["hits"] == 18 and rows[-1]["selected"] == 19 * 252
    assert rows[-1]["recall_pct"] == 100 and rows[-2]["positives"] == 6
    with pytest.raises(FileExistsError):
        exec(fit, scope)
    fake.fit.assert_called_once()


def test_saved_review_never_retrieves_or_scores(tmp_path, monkeypatch):
    from hydrosight.eda import candidate_notebook
    output = tmp_path / "saved"
    output.mkdir()
    for name in ("catboost.cbm", "ranking.parquet"):
        (output / name).write_bytes(b"fixture")
    protocol = dict(status="retrospective_only", inputs_md5=study.INPUTS,
                    development=study.DEVELOPMENT, horizon_months=6, monthly_budget=252)
    (output / "protocol.json").write_text(json.dumps(protocol))
    periods = [*pd.date_range("2024-01", "2025-07", freq="MS").strftime("%Y-%m"),
               "2024", "2025", "Overall"]
    metrics = {name: [dict(period=p, recall_pct=42.0, precision_pct=12.0,
                            selected=252, positives=100, hits=42) for p in periods]
               for name in ("CatBoost", "B05")}
    marker = output / "complete.json"
    marker.write_text(json.dumps(dict(metrics=metrics, sha256={
        p.name: study.digest(p) for p in output.iterdir()})))
    before = {p.name: study.digest(p) for p in output.iterdir()}
    monkeypatch.setenv("NB16_OUTPUT", str(output))
    monkeypatch.setenv("NB16_CONFIRM_FINAL_EVALUATION", "0")
    monkeypatch.setattr(candidate_notebook, "retrieve_data", Mock(side_effect=AssertionError("Retrieval")))
    monkeypatch.setattr(candidate_notebook, "initialize", Mock(side_effect=AssertionError("Initialize")))
    scope = {}
    for source in cells():
        exec(source, scope)
    assert scope["review_saved"] and scope["metrics"] == metrics
    assert before == {p.name: study.digest(p) for p in output.iterdir()}
    (output / "ranking.parquet").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="hash mismatch"):
        exec(cells()[0], {})
    marker.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        exec(cells()[0], {})
