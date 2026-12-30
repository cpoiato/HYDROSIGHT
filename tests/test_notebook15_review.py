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
