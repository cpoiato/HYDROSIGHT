"""Offline Notebook 14 exchange and preflight checks, without an MLflow server."""
import hashlib
import json
from pathlib import Path

import pytest

from hydrosight.modeling import import_development as exchange

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "2c3085131340b514723e20eeface50f854e5d3b32bdd1c81273fb92de0f44d9c"


@pytest.fixture
def export(tmp_path, monkeypatch):
    notebook = next((ROOT / "src/hydrosight/eda/notebooks").glob("14_*.ipynb"))
    cells = json.loads(notebook.read_text())["cells"]
    code = next("".join(c["source"]) for c in cells
                if "".join(c["source"]).startswith("# Prepare development evidence"))
    path = tmp_path / "evidence.json"
    monkeypatch.setenv("HYDROSIGHT_ROOT", str(ROOT))
    monkeypatch.setenv("NB14_EXPORT_PATH", str(path))
    archive = code.replace("use_archive = False", "use_archive = True")
    with pytest.raises(ValueError, match="Run the complete study"):
        exec(code, {})
    exec(archive, {})
    with pytest.raises(FileExistsError):
        exec(archive, {})
    return path


def test_archived_export(export):
    assert hashlib.sha256(export.read_bytes()).hexdigest() == DIGEST
    bundle = json.loads(export.read_bytes())
    exchange.validate(bundle)
    rows = bundle.pop("records")
    assert len({exchange.identity({**bundle, "candidate": r}) for r in rows}) == 64


def test_review_and_local_server_required(export, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://remote.invalid")
    with pytest.raises(ValueError, match="Review"):
        exchange.import_bundle(export, "0" * 64)
    with pytest.raises(ValueError, match="local server"):
        exchange.import_bundle(export, DIGEST)


def test_reject_changed_evidence(export):
    bundle = json.loads(export.read_bytes())
    bundle["records"][0]["metrics"]["mean_recall_pct"] += 1
    with pytest.raises(ValueError, match="archive"):
        exchange.validate(bundle)
    bundle["records"].pop()
    with pytest.raises(ValueError, match="58 configurations"):
        exchange.validate(bundle)
    bundle["protocol"]["monthly_selection_budget"] = 253
    with pytest.raises(ValueError, match="protocol"):
        exchange.validate(bundle)


def test_inventory_provenance(export):
    rows = json.loads(export.read_bytes())["records"]
    tagged = [r for r in rows if exchange.inventory_tag(r) == "retrospective"]
    assert len(tagged) == 37
    assert sum("diameter only" in r["features"] for r in tagged) == 16
    assert sum("full inventory" in r["features"] for r in tagged) == 20
    assert [r["model"] for r in tagged if r["features"] == "Notebook 13 reference"] == ["XGBoost"]


def test_reuse_requires_completed_matching_runs(export, monkeypatch):
    from types import SimpleNamespace

    bundle = json.loads(export.read_bytes())
    rows = bundle.pop("records")
    runs = {
        exchange.identity({**bundle, "candidate": row}): SimpleNamespace(
            info=SimpleNamespace(status="FINISHED", run_id=str(index)),
            data=SimpleNamespace(metrics=row["metrics"], tags={"hydrosight.inventory": exchange.inventory_tag(row)}),
        )
        for index, row in enumerate(rows)
    }
    tracker = SimpleNamespace(get_or_create_experiment=lambda name: "1",
                              find_import=lambda experiment, key: runs[key])
    monkeypatch.setattr(exchange, "Tracking", lambda uri: tracker)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
    assert exchange.import_bundle(export, DIGEST) == (0, 64)
    diameter = next(row for row in rows if "diameter only" in row["features"])
    stale = runs[exchange.identity({**bundle, "candidate": diameter})]
    stale.data.tags["hydrosight.inventory"] = "none"
    with pytest.raises(RuntimeError, match="Conflicting inventory"):
        exchange.import_bundle(export, DIGEST)
    assert stale.data.tags["hydrosight.inventory"] == "none"
    stale.data.tags["hydrosight.inventory"] = "retrospective"
    first = next(iter(runs.values()))
    first.info.status = "FAILED"
    with pytest.raises(RuntimeError, match="incomplete"):
        exchange.import_bundle(export, DIGEST)
    first.info.status = "FINISHED"
    first.data.metrics.clear()
    with pytest.raises(RuntimeError, match="conflicting"):
        exchange.import_bundle(export, DIGEST)
