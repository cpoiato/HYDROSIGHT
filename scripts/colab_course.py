"""Compatibility entry point for previously distributed notebooks."""
from pathlib import Path

exec(compile((Path(__file__).with_name("colab_runner.py")).read_text(),
             "colab_runner.py", "exec"))
