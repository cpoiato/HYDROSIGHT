"""Test isolated course startup without network access or user secrets."""
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = ROOT / "colab/00_HYDROSIGHT.ipynb"


def test_worker_selects_only_course_cells(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from run_colab import notebook_cells
    for number in range(1, 15):
        cells = notebook_cells(number)
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        assert code[0].startswith("from hydrosight.eda.candidate_notebook import")
        assert "initialize(candidate_root, NOTEBOOK_ID)" in code[0]
        assert all("prepare_kernel(" not in source for source in code)
        for source in code:
            compile(source, str(number), "exec")
    for number in (0, 15, 16):
        with pytest.raises(ValueError):
            notebook_cells(number)


def test_controller_reuses_checkout_and_leaves_host_untouched(tmp_path, monkeypatch):
    source = "".join(json.loads(CONTROLLER.read_text())["cells"][1]["source"])
    home = tmp_path / "course"
    source = source.replace("/content/hydrosight-course", str(home))
    colab = ModuleType("google.colab")
    colab.userdata = Mock()
    colab.userdata.get.side_effect = lambda name: "test-" + name
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        if args[:2] == ["git", "clone"]:
            (home / "source").mkdir()
            (home / "source/.python-version").write_text("3.13.18")
        elif "pip" in args and "install" in args:
            assert "--target" in args
            binary = home / "uv-0.13.15/bin/uv"
            binary.parent.mkdir(parents=True)
            binary.touch()
        else:
            assert "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" not in kwargs["env"]

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=[
        "refactor/course-simplification", "https://github.com/cpoiato/HYDROSIGHT.git",
        "", "test-revision"] * 2))
    process = Mock()
    process.stdout = []
    process.wait.return_value = 0
    popen = Mock()
    popen.return_value.__enter__ = Mock(return_value=process)
    popen.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(subprocess, "Popen", popen)
    namespace = {}
    exec(source, namespace)
    namespace["run_course"](2)
    with pytest.raises(ValueError):
        namespace["run_course"](15)
    assert sum("clone" in args for args in commands) == 1
    assert sum("install" in args for args in commands) == 1
    assert sum("sync" in args and "--locked" in args for args in commands) == 2
    assert popen.call_args.args[0] == [str(home / "cpu/bin/python"), "-u", "scripts/run_colab.py", "2"]
    assert "test-HYDROSIGHT_GITHUB_TOKEN" not in str(popen.call_args.kwargs["env"])
