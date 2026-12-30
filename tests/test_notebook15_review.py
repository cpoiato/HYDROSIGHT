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
