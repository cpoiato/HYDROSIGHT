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
