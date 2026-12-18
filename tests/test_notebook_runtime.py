"""Contracts for read-only notebook preparation; no network in tests."""
import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hydrosight.eda.notebook_runtime import assert_checkout, prepare_notebook
from scripts.verify_eda_parity import DATASETS

ROOT = Path(__file__).resolve().parents[1]


NOTEBOOK_DIRECTORY = ROOT / "src/hydrosight/eda/notebooks"
EXPLORATORY_NOTEBOOKS = {
    "07_eda_historical_infrastructure_feasibility.ipynb",
    "08_eda_feature_engineering.ipynb",
    "09_model_development.ipynb",
    "10_historical_feature_enrichment.ipynb",
}


def test_notebook_inventory():
    """Keep the six required parity notebooks and permit only reviewed additional names."""
    actual = {path.name for path in NOTEBOOK_DIRECTORY.glob("*.ipynb")}
    required = set(DATASETS)
    assert required <= actual, f"Missing parity notebooks: {required - actual}"
    assert actual <= required | EXPLORATORY_NOTEBOOKS, (
        f"Unexpected notebook names: {actual - required - EXPLORATORY_NOTEBOOKS}"
    )


def test_exploratory_notebook_code():
    """Check exploratory Python cells without executing them or accessing R2."""
    for path in sorted(NOTEBOOK_DIRECTORY.glob("*.ipynb")):
        if path.name not in EXPLORATORY_NOTEBOOKS:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for cell in data["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if not any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
                ast.parse(source, filename=path.name)


def test_all_notebooks_share_the_same_bootstrap_and_approved_sources():
    notebooks = [NOTEBOOK_DIRECTORY / name for name in sorted(DATASETS)]
    bootstrap = []
    for path in notebooks:
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"]
        starts = [c for c in cells if c.startswith("# Initialize the HYDROSIGHT checkout")]
        assert len(starts) == 1, path.name
        bootstrap.append(starts[0])
        assert sum("approved = prepare_notebook(" in c for c in cells) == 1
        body = "\n".join(cells)
        assert "latest_file = files[-1]" not in body
        assert "water_main_breaks_clean_20261105" not in body
        assert "public_water_mains_clean_20261105" not in body
        assert sum('["git", "pull"' in c for c in cells) == 1
        assert '"reports" / "eda" / "exports"' in body
        for cell in cells:
            # All Python cells must compile independently; IPython magic is not Python.
            if not any(line.lstrip().startswith(("%", "!")) for line in cell.splitlines()):
                ast.parse(cell, filename=path.name)
    assert len(set(bootstrap)) == 1


def test_spatial_notebook_uses_locked_inputs_and_checks_equivalence():
    path = ROOT / "src/hydrosight/eda/notebooks/06_eda_spatial_relationships.ipynb"
    body = "\n".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"])
    for name in ("pipeline/preprocessed/pipes.jsonl", "pipeline/preprocessed/water_breaks.jsonl",
                 "pipeline/break_history/breaks_by_sector_month.csv",
                 "pipeline/spatial_relationships/sector_summary.jsonl"):
        assert name in body
    assert "grids_equal(grid, active_grid)" in body
    assert "grid = active_grid" in body
    assert "canonical_summary" in body


def test_checkout_change_is_rejected(tmp_path):
    with patch("hydrosight.eda.notebook_runtime.subprocess.check_output", return_value="other\n"):
        with pytest.raises(RuntimeError, match="Git commit changed"):
            assert_checkout(tmp_path, "expected")


def test_missing_credentials_prevents_pull(tmp_path):
    with patch("hydrosight.eda.notebook_runtime.assert_checkout"), patch(
        "hydrosight.eda.notebook_runtime.subprocess.run"
    ) as run:
        with pytest.raises(ValueError, match="Missing read-only"):
            prepare_notebook(tmp_path, "commit", source_keys=[], derived=[], credentials={})
        run.assert_not_called()
