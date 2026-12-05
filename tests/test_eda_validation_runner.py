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
    assert workflow["permissions"]["contents"] == "read"
    job = workflow["jobs"]["parity"]
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert runs.index("dvc pull -r r2") < runs.index("python -m hydrosight.features.feature_engineering")
    assert "dvc push" not in runs and "dvc repro" not in runs
