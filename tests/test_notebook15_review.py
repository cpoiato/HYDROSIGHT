"""Check Notebook 15 statically without executing its cells or opening a test panel."""
import ast
from pathlib import Path

import nbformat

BOOK = (Path(__file__).parents[1] / "src/hydrosight/eda/notebooks/validation"
        / "15_retrospective_validation.ipynb")


def test_review_only_notebook():
    notebook = nbformat.read(BOOK, as_version=4)
    nbformat.validate(notebook)
    review = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, str(BOOK), "exec")
            review.extend(ast.parse(cell.source).body)
    procedure, = [n for n in review if isinstance(n, ast.FunctionDef)
                  and n.name == "retrospective_review"]
    gate = procedure.body[0]
    assert isinstance(gate, ast.If) and "approved_sha256" in ast.unparse(gate.test)
    assert isinstance(gate.body[0], ast.Raise)
    top = ast.Module(body=[n for n in review if not isinstance(n, ast.FunctionDef)], type_ignores=[])
    assignments = [n for n in ast.walk(top) if isinstance(n, ast.Assign)
                   and any(ast.unparse(t) == "approved_sha256" for t in n.targets)]
    assert len(assignments) == 1 and ast.literal_eval(assignments[0].value) is None
    calls = {ast.unparse(n.func).split(".")[-1] for n in ast.walk(top) if isinstance(n, ast.Call)}
    assert "validate" in calls
    assert calls.isdisjoint({"retrospective_review", "read_parquet", "fit", "fit_estimator",
                             "evaluate_candidates", "load_development_data", "load_break_history"})
