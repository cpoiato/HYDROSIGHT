"""Diagnostic comparison tests use synthetic fixtures only."""
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import yaml

from scripts.compare_dvc_artifacts import compare_file, snapshot, output_paths


def test_snapshot_is_independent_and_uses_lock(tmp_path):
    root, baseline = tmp_path / "checkout", tmp_path / "baseline"
    root.mkdir()
    baseline.mkdir()
    output = root / "data" / "pipeline" / "stage"
    output.mkdir(parents=True)
    artifact = output / "records.jsonl"
    artifact.write_text('{"cell_id":"a","length":1.0}\n')
    lock = root / "dvc.lock"
    lock.write_text(yaml.safe_dump({"stages": {"example": {
        "outs": [{"path": "data/pipeline/stage"}]
    }}}))
    snapshot(root, baseline)
    artifact.write_text('{"cell_id":"a","length":1.000000001}\n')
    relative = artifact.relative_to(root)
    assert output_paths(baseline / "dvc.lock") == [output.relative_to(root)]
    report = compare_file(baseline / relative, artifact)
    assert report["bytes_equal"] is False
    assert report["changed_record_positions"] == 1
    assert report["fields"]["length"]["max_absolute_numeric_difference"] == Decimal("0.000000001")


def test_jsonl_reports_type_keys_order_and_missing_records(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"id":"a","n":1,"nested":{"value":2.0}}\n{"id":"b","n":2}\n')
    b.write_text('{"n":1.0,"id":"c","nested":{"value":2.0001}}\n')
    report = compare_file(a, b)
    assert report["reviewed_records"] == 2
    assert report["reproduced_records"] == 1
    assert report["changed_record_positions"] == 2
    assert report["fields"]["n"]["counts"]["type_change"] == 1
    assert report["fields"]["id"]["counts"]["value_change"] == 1
    assert report["fields"]["nested.value"]["max_absolute_numeric_difference"] == Decimal("0.0001")
    assert report["fields"][""]["counts"]["missing_field_or_record"] == 1


def test_parquet_distinguishes_metadata_from_value_changes(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    frame = pd.DataFrame({"cell_id": ["a", "b"], "pipe_length_m": [1.0, 2.0]})
    frame.to_parquet(a, index=False, compression="snappy")
    frame.to_parquet(b, index=False, compression=None)
    same_values = compare_file(a, b)
    assert not same_values["bytes_equal"]
    assert same_values["changed_record_positions"] == 0
    frame.loc[0, "pipe_length_m"] = 1.00001
    frame.to_parquet(b, index=False)
    changed = compare_file(a, b)
    assert changed["changed_record_positions"] == 1
    assert changed["fields"]["pipe_length_m"]["max_absolute_numeric_difference"] == Decimal("0.00001")


def test_identical_files_need_no_semantic_comparison(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"status": "PASS"}))
    b.write_bytes(a.read_bytes())
    assert compare_file(a, b)["bytes_equal"] is True


def test_data_snapshot_never_reads_operational_training(tmp_path):
    root, baseline = tmp_path / "repo", tmp_path / "baseline"
    root.mkdir()
    baseline.mkdir()
    lock = Path(__file__).resolve().parents[1] / "dvc.lock"
    (root / "dvc.lock").write_bytes(lock.read_bytes())
    stages = yaml.safe_load(lock.read_text())["stages"]
    expected = set()
    for name, stage in stages.items():
        if name != "operational_training":
            for output in stage["outs"]:
                path = Path(output["path"])
                expected.add(path)
                (root / path).mkdir(parents=True)
    assert len(expected) == 5
    snapshot(root, baseline)
    assert set(output_paths(baseline / "dvc.lock")) == expected
    assert all((baseline / path).is_dir() for path in expected)
    assert not (baseline / "data/pipeline/operational_training").exists()
