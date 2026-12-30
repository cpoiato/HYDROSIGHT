"""Static checks for the development-only hyperparameter study."""
from pathlib import Path

import nbformat

BOOK = (Path(__file__).parents[1] / "src/hydrosight/eda/notebooks/validation"
        / "15_hyperparameter_search.ipynb")


def test_search_notebook():
    notebook = nbformat.read(BOOK, as_version=4)
    nbformat.validate(notebook)
    code = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, str(BOOK), "exec")
            code.append(cell.source)
    source = "\n".join(code)
    assert "training.run_randomized_search(" in source
    assert 'cache_group="notebook15"' in source
    assert "data.load_development_data(" in source
    assert "data.prepare_temporal_folds(" in source
    assert "N_ITER == 50" in source
    for forbidden in ("holdout_months(", "TEST_START", "TEST_END", "retrospective_review(", "mlflow.", "read_parquet("):
        assert forbidden not in source


def test_notebook15_history_uses_notebook14_cutoff(tmp_path):
    """The default 2011 loader would discard the first eleven years of V4 history."""
    import ast
    import pandas as pd
    from hydrosight.features.feature_engineering_v4 import build_v4
    from hydrosight.modeling import config, data_preparation as data

    path = tmp_path / "break_history" / "breaks_by_sector_month.csv"
    path.parent.mkdir()
    pd.DataFrame({"cell_id": ["A"] * 6,
                  "month": ["1999-12-01", "2000-01-01", "2005-12-01",
                            "2010-12-01", "2015-12-01", "2024-01-01"],
                  "break_count": [99, 1, 2, 3, 4, 99]}).to_csv(path, index=False)
    book = nbformat.read(BOOK, 4)
    source = next(c.source for c in book.cells if c.cell_type == "code"
                  and "build_v4(base, history)" in c.source)
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "history" for t in n.targets)]
    scope = dict(pd=pd, pipeline=tmp_path, data=data, config=config)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BOOK), "exec"), scope)
    history = scope["history"]
    assert history.month.min() == pd.Timestamp("2000-01-01")
    assert history.month.max() <= pd.Timestamp(config.OUTCOMES_END)
    panel = pd.DataFrame({"cell_id": ["A"], "reference_date": [pd.Timestamp("2016-01-01")],
                          "breaks_last_60m": [4]})
    result = build_v4(panel, history)
    assert result.breaks_61_120m.iloc[0] == 3
    assert result.breaks_121_192m.iloc[0] == 3


def test_three_searches_resume_and_report(tmp_path, monkeypatch):
    """Exercise the actual search and summary cells with reduced test-only workloads."""
    import numpy as np
    import pandas as pd
    import pytest
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import ParameterSampler
    from hydrosight.modeling import config, data_preparation as data, evaluation, shared_search, training

    pytest.importorskip("catboost")
    pytest.importorskip("interpret")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    monkeypatch.setitem(config.CACHE_DIRS, "V4", tmp_path)
    cells = [c.source for c in nbformat.read(BOOK, 4).cells if c.cell_type == "code"]
    names = list(config.V4_HISTORY)
    features = {name: ["x", "y"] for name in names}
    scope = dict(locals(), display=lambda table: None)
    exec(next(s for s in cells if s.startswith("cat, cat_grid")), scope)
    candidates = scope["candidates"]
    assert set(candidates) == set(names)
    for estimator, grid in candidates.values():
        assert len(list(ParameterSampler(grid, n_iter=50, random_state=42))) == 50
    assert scope["cat_grid"]["auto_class_weights"] == ["None", "Balanced", "SqrtBalanced"]
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({"cell_id": range(260), "x": rng.normal(size=260),
                         "y": rng.normal(size=260), "target_6m": np.arange(260) % 5 == 0})
    validation = {i: rows.assign(reference_date=pd.Timestamp(2020 + i, 1, 1)) for i in (1, 2, 3)}
    x = {i: rows[["x", "y"]].iloc[:200+i] for i in validation}
    y = {i: rows.target_6m.iloc[:200+i].astype(int) for i in validation}
    validation = {i: v.astype({"target_6m": int}) for i, v in validation.items()}
    folds = data.TemporalFolds(*([None] * 12))._replace(
        validation=validation, x_train=x, y_train=y, x_val={i: rows[["x", "y"]] for i in validation})
    sampled = list(ParameterSampler(scope["cat_grid"], n_iter=50, random_state=config.RANDOM_STATE))
    assert sampled[1]["auto_class_weights"] == "None"
    candidates["CatBoost"] = (scope["cat"].set_params(thread_count=1),
                              [{k: [v] for k, v in params.items()} for params in sampled[:2]])
    candidates["Logistic Regression"] = (scope["logistic"], {"logisticregression__alpha": [2., 1.]})
    candidates["Explainable Boosting Machine"] = (
        scope["ebm"].set_params(n_jobs=1, interactions=0), {"max_rounds": [2, 3]})
    ref = {"metrics": {"mean_recall_pct": 50.0}}
    scope.update(folds=folds, N_ITER=2, references=dict.fromkeys(names, ref),
                 shortlist=dict.fromkeys(names, "test"), bundle={"records": [dict(ref, model="Baseline")]})
    search = next(s for s in cells if s.startswith("searches ="))
    exec(search, scope)
    exec(next(s for s in cells if s.startswith("baseline =")), scope)
    assert len(scope["summary"]) == 3
    monkeypatch.setattr(training, "fit_estimator", lambda *a: pytest.fail("unexpected refit"))
    exec(search, scope)
