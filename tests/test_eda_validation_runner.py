"""Test presentation adaptation without accessing data or remote services."""
import ast
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts/verify_eda_parity.py"
spec = importlib.util.spec_from_file_location("verify_eda_parity", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_adaptation_preserves_computation_assertions_and_export():
    source = """
from google.colab import files as colab_files
def export(df):
    df.to_json("evidence.jsonl")
    colab_files.download("evidence.jsonl")
    assert len(df) == 3
for axis in axes:
    ctx.add_basemap(axis, source=provider)
    axis.plot(x, y)
"""
    adapted = ast.unparse(module.adapt_cell(source))
    assert "google.colab" not in adapted
    assert "colab_files.download" not in adapted
    assert "ctx.add_basemap" not in adapted
    assert 'df.to_json(' in adapted
    assert "assert len(df) == 3" in adapted
    assert "axis.plot(x, y)" in adapted
    compile(module.adapt_cell(source), "test", "exec")


def test_feature_changes_trigger_read_only_real_data_validation():
    import yaml

    workflow = yaml.safe_load((PATH.parents[1] / ".github/workflows/eda-real-data.yaml").read_text())
    # PyYAML interprets the YAML 1.1 key "on" as True.
    triggers = workflow.get("on", workflow.get(True))
    assert "src/hydrosight/features/**" in triggers["push"]["paths"]
    assert "workflow_dispatch" in triggers
    assert workflow["permissions"] == {"contents": "read", "packages": "read"}
    job = workflow["jobs"]["parity"]
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert runs.index("bash scripts/run_eda_ci.sh retrieve") < runs.index("bash scripts/run_eda_ci.sh audit")
    assert job["env"] == {"DOCKER_DEFAULT_PLATFORM": "linux/amd64"}
    assert job["name"] == "Validate reviewed data and selected scope"
    steps = {step.get("name"): step for step in job["steps"]}
    retrieve = steps["Retrieve only the reviewed DVC data"]
    audit = steps["Validate selected scope and publish results"]
    assert retrieve["id"] == "reviewed"
    assert audit["if"] == "steps.reviewed.outputs.ready == 'true'"
    assert set(retrieve["env"]) == {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}
    assert "HYDROSIGHT_R2_READ_ACCESS_KEY_ID" in retrieve["env"]["AWS_ACCESS_KEY_ID"]
    assert "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" in retrieve["env"]["AWS_SECRET_ACCESS_KEY"]
    assert set(audit["env"]) == {"VALIDATION_SCOPE", "PUSH_BEFORE"}
    assert steps["Clean up EDA Docker project"]["if"] == "always()"
    assert "setup-python" not in str(job) and "pip install" not in runs
    helper = (PATH.parent / "run_eda_ci.sh").read_text()
    retrieval = (PATH.parent / "retrieve_reviewed_eda_data.sh").read_text()
    assert "dvc pull -r r2" in retrieval
    assert "publication_pending" in retrieval
    assert "ready=false" in retrieval and "ready=true" in retrieval
    assert triggers["push"]["branches"] == ["main"]
    assert "scripts/ci_workspace.sh" in triggers["push"]["paths"]
    assert "ci_workspace.sh" in helper and "build_workspace" in helper
    helper += (PATH.parent / "ci_workspace.sh").read_text()
    assert "compose.dvc.yaml" in helper and "--pull never" in helper
    assert "git rev-parse --is-shallow-repository" in helper
    assert "python scripts/verify_eda_parity.py --scope" in helper
    assert "unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN" in helper
    assert "dvc push" not in helper + retrieval and "dvc repro" not in helper + retrieval
    assert "HYDROSIGHT_R2_WRITE_" not in str(job)
    for path in ("scripts/run_eda_ci.sh", "scripts/retrieve_reviewed_eda_data.sh",
                 "Dockerfile", ".dockerignore", "compose.yaml", "compose.dvc.yaml",
                 "requirements-dev.txt", "docker/constraints-py313.txt"):
        assert path in triggers["push"]["paths"]
    assert "src/hydrosight/eda/**" in triggers["push"]["paths"]
    paths = triggers["push"]["paths"]
    for name in (
        "07_eda_historical_infrastructure_feasibility.ipynb",
        "08_eda_feature_engineering.ipynb",
        "09_model_development.ipynb",
        "10_historical_feature_enrichment.ipynb",
        "11_model_development_v2.ipynb",
        "12_advanced_feature_engineering.ipynb",
        "13_model_development_v3.ipynb",
    ):
        exclusion = f"!src/hydrosight/eda/notebooks/{name}"
        assert exclusion in paths
        assert paths.index(exclusion) > paths.index("src/hydrosight/eda/**")
    assert "dvc.lock" in triggers["push"]["paths"]
    assert "src/hydrosight/preprocessing/**" in triggers["push"]["paths"]
    assert "requirements-eda.txt" in triggers["push"]["paths"]
    assert triggers["workflow_dispatch"]["inputs"]["scope"]["default"] == "all"
    checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    assert "dvc push" not in runs and "dvc repro" not in runs


import subprocess
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("paths, expected", [
    (["src/hydrosight/features/feature_engineering.py"], "features"),
    (["src/hydrosight/features/feature_engineering.py", "tests/test_feature_weather.py", "docs/github-actions-dvc.md"], "features"),
    (["src/hydrosight/features/feature_engineering.py", "dvc.lock"], "all"),
    (["src/hydrosight/features/feature_engineering.py", "requirements-eda.txt"], "all"),
    (["src/hydrosight/features/feature_engineering.py", "src/hydrosight/eda/notebooks/03_eda_weather.ipynb"], "all"),
    (["src/hydrosight/features/feature_engineering.py", "src/hydrosight/preprocessing/weather.py"], "all"),
    (["src/hydrosight/features/feature_engineering.py", "scripts/verify_eda_parity.py"], "all"),
    ([], "all"),
])
def test_scope_classifies_the_entire_change_set(paths, expected):
    assert module.select_scope(paths) == expected


def test_resolve_scope_uses_entire_push_and_disables_rename_detection():
    before, head = "a" * 40, "b" * 40
    with patch.object(module.subprocess, "check_output", return_value="src/hydrosight/features/feature_engineering.py\0") as git:
        assert module.resolve_scope(head, before, "refs/heads/main") == "features"
    git.assert_called_once_with(
        ["git", "diff", "--name-only", "--no-renames", "-z", before, head], text=True
    )


def test_new_branch_uses_main_only_when_main_is_its_ancestor():
    head, main = "b" * 40, "a" * 40
    with patch.object(module.subprocess, "check_output", side_effect=[
        main, main, "src/hydrosight/features/feature_engineering.py\0"
    ]):
        assert module.resolve_scope(head, "0" * 40, "refs/heads/feature") == "features"
    with patch.object(module.subprocess, "check_output", side_effect=[main, "c" * 40]):
        assert module.resolve_scope(head, "0" * 40, "refs/heads/feature") == "all"


def test_missing_git_history_requires_full_audit():
    with patch.object(module.subprocess, "check_output", side_effect=subprocess.CalledProcessError(128, "git")):
        assert module.resolve_scope("b" * 40, "a" * 40, "refs/heads/main") == "all"


def test_features_mode_skips_notebooks_and_independent_geometry(monkeypatch, tmp_path):
    # Test-only stubs verify orchestration; no simulated operational outputs.
    from hydrosight.eda import notebook_runtime
    from hydrosight import source_snapshots
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    with (
        patch.object(module.subprocess, "check_output", side_effect=["test-commit", "{}", "{}"]),
        patch.object(notebook_runtime, "assert_checkout"),
        patch.object(source_snapshots, "approved_sources", return_value={"test": "snapshot"}),
        patch.object(module.os, "chdir"),
        patch.object(module, "run_notebook") as notebook,
        patch.object(module, "compare_baseline") as spatial,
        patch.object(module, "verify_features", return_value=None) as features,
    ):
        module.main("features")
    notebook.assert_not_called()
    spatial.assert_not_called()
    features.assert_called_once_with()
    summary = (tmp_path / "summary.md").read_text()
    assert "**SKIPPED**" in summary
    assert "notebooks were not executed" in summary


def test_summary_contains_measured_feature_results():
    report = {
        "commit": "test", "scope": "features", "notebooks": [],
        "spatial_equivalence": None, "integrity": "PASS", "failures": [],
        "features": {
            "grid_sectors": 3, "eligible_sectors": 2, "reference_dates": 2,
            "target_rows": 4, "target_positive": 1, "target_negative": 3,
            "target_positive_rate": 0.25, "target_duplicate_keys": 0,
            "first_reference": "2024-01-01", "last_reference": "2024-02-01",
            "baseline": {"priority_sectors": 1, "years": [
                {"year": 2024, "captured_breaks": 1, "observed_breaks": 2, "capture_rate": 0.5}]},
            "temporal": {"rows": 4, "feature_columns": 4, "duplicate_keys": 0,
                         "missing_values": 0, "negative_values": 0, "invalid_windows": 0},
            "weather": {"reference_dates": 2, "feature_columns": 12,
                        "excluded_temperature_measurements": 1, "affected_reference_windows": 1,
                        "missing_aggregates": 0, "missing_days": {"precip_missing_days_last_30d": 3},
                        "windows_with_missing_days": {"precip_missing_days_last_30d": 2}},
            "consolidated": {"status": "PASS", "rows": 4, "columns": 19, "predictor_columns": 16},
            "persistence": "PASS",
            "geographic_context": {
                "sector_rows": 3, "current_pipe_length_m": 150.01,
                "services": {"hospital": {"source_records": 2, "assigned_records": 1,
                    "unassigned_records": 1, "multi_sector_records": 1,
                    "sector_memberships": 2, "sectors_with_service": 2}},
            },
        },
    }
    summary = module.render_summary(report)
    for expected in ("| Target rows | 4 |", "| Positive targets | 1 |",
                     "| Temporal feature columns | 4 |", "| Weather feature columns | 12 |",
                     "| 2024 | 1 | 2 | 50.0% |", "| precip_missing_days_last_30d | 3 | 2 |",
                     "| hospital | 2 | 1 | 1 | 1 | 2 | 2 |",
                     "not historical ML predictors", "Persisted Parquet and JSON equivalence: **PASS**", "**SKIPPED**"):
        assert expected in summary

@pytest.mark.parametrize("status, expected", [
    ({}, False),
    ({"feature_engineering": [{"changed deps": {"feature.py": "modified"}}]}, True),
    ({"preprocess": [{"changed deps": {"main.py": "modified"}}],
      "feature_engineering": ["changed command"]}, True),
    ({"feature_engineering": [{"changed outs": {"features.parquet": "deleted"}}]}, False),
    ({"feature_engineering": [{"changed deps": {"input": "deleted"}}]}, False),
    ({"unexpected": ["changed command"]}, False),
])
def test_publication_pending_never_defers_output_or_unknown_failures(status, expected):
    assert module.publication_pending(status) == expected


def test_eda_ci_scripts_parse_and_reject_local_execution():
    import os

    for name in ("run_eda_ci.sh", "retrieve_reviewed_eda_data.sh"):
        subprocess.run(["bash", "-n", str(PATH.parent / name)], check=True)
    result = subprocess.run(
        ["bash", str(PATH.parent / "run_eda_ci.sh"), "audit"],
        env={**os.environ, "GITHUB_ACTIONS": "false"},
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Expected a GitHub-hosted Actions job" in result.stderr


def test_independent_temporal_audit_checks_all_boundaries():
    import pandas as pd

    # Test-only fixture: offset -13 enters extended windows only; +6 enters no feature or target.
    history = pd.DataFrame({
        "cell_id": ["A"] * 7 + ["B"],
        "month": ["2022-12-01", "2023-01-01", "2023-07-01", "2023-10-01",
                  "2023-12-01", "2024-06-01", "2024-07-01", "2024-01-01"],
        "break_count": [99, 1, 2, 3, 4, 5, 99, 1],
    })
    features = pd.DataFrame({
        "cell_id": ["A", "B"], "reference_date": pd.to_datetime(["2024-01-01"] * 2),
        "breaks_last_1m": [4, 0], "breaks_last_3m": [7, 0],
        "breaks_last_6m": [9, 0], "breaks_last_12m": [10, 0],
        "breaks_last_24m": [109, 0], "breaks_last_36m": [109, 0],
        "breaks_last_60m": [109, 0], "target_6m": [1, 1],
    })
    result = module.verify_temporal_integrity(features, history)
    assert result["validated_values"] == 16
    assert result["status"] == "PASS"
    assert set(result["differences"].values()) == {0}
    for column in result["differences"]:
        modified = features.copy()
        modified.loc[0, column] += 1
        with pytest.raises(AssertionError, match="Independent history/target integrity failed"):
            module.verify_temporal_integrity(modified, history)
    # A future event at +6 is excluded; a month at reference is included.
    future_only = history[history["month"] == "2024-07-01"]
    zero = features.iloc[[0]].copy()
    for column in result["differences"]:
        zero[column] = 0
    assert module.verify_temporal_integrity(zero, future_only)["status"] == "PASS"


def test_independent_temporal_audit_rejects_duplicate_history():
    import pandas as pd

    history = pd.DataFrame({"cell_id": ["A", "A"], "month": ["2024-01-01"] * 2,
                            "break_count": [1, 1]})
    features = pd.DataFrame({"cell_id": ["A"], "reference_date": ["2024-02-01"]})
    with pytest.raises(AssertionError):
        module.verify_temporal_integrity(features, history)
