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
    assert not popen.called
    namespace["run_course"](1)
    namespace["run_course"](2)
    with pytest.raises(ValueError):
        namespace["run_course"](15)
    assert sum("clone" in args for args in commands) == 1
    assert sum("install" in args for args in commands) == 1
    assert sum("sync" in args and "--locked" in args for args in commands) == 2
    assert popen.call_args.args[0] == [str(home / "cpu/bin/python"), "-u", "scripts/run_colab.py", "2"]
    assert "test-HYDROSIGHT_GITHUB_TOKEN" not in str(popen.call_args.kwargs["env"])


def test_menu_dispatches_one_notebook_per_click(monkeypatch):
    from unittest.mock import MagicMock

    widgets = MagicMock()
    widgets.HTML.side_effect = lambda value, **kwargs: Mock(value=value)
    widgets.Output.side_effect = MagicMock
    widgets.Button.side_effect = lambda **kwargs: Mock(disabled=False, **kwargs)
    monkeypatch.setitem(sys.modules, "ipywidgets", widgets)
    calls = []

    def run(number):
        assert all(b.disabled for b in buttons)
        assert results.children[results.selected_index] is panels[number]
        assert panels[number].__enter__.called
        assert buttons[number - 1].description == "En execution"
        assert not checks[number - 1].value
        namespace["execute"](buttons[0])
        calls.append(number)
        if number == 2 or calls.count(number) > 1:
            raise RuntimeError("Test failure")
        if number == 3:
            raise KeyboardInterrupt

    namespace = {"run_course": run, "display": Mock()}
    exec("".join(json.loads(CONTROLLER.read_text())["cells"][2]["source"]), namespace)
    buttons = namespace["buttons"]
    checks = namespace["checks"]
    panels = namespace["panels"]
    results = namespace["results"]
    assert not calls and len(buttons) == 14
    assert widgets.HBox.call_count == 14
    for number, button in enumerate(buttons, 1):
        assert button.description == "Executer"
        assert button.tooltip.startswith(f"Run {number:02} ")
        button.on_click.call_args.args[0](button)
        assert calls == list(range(1, number + 1))
        expected = {2: "Failed", 3: "Interrupted"}.get(number, "Completed")
        assert expected in namespace["status"].value
        assert not any(b.disabled for b in buttons)
        assert all(b.description == "Executer" for b in buttons)
        assert ("✓" in checks[number - 1].value) == (expected == "Completed")
        assert "✓" in checks[0].value

    assert len(results.children) == 14
    previous = results.children
    namespace["execute"](buttons[0])
    assert results.children == previous
    assert panels[1].clear_output.call_count == 2
    for number in range(2, 15):
        panels[number].clear_output.assert_called_once_with(wait=True)
    assert not checks[0].value
    assert "✓" in checks[-1].value
    assert not any(b.disabled for b in buttons)


def test_controller_styles_tables_without_reformatting_data(monkeypatch):
    import pandas as pd

    colab = ModuleType("google.colab")
    colab.userdata = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    namespace = {}
    exec("".join(json.loads(CONTROLLER.read_text())["cells"][1]["source"]), namespace)
    display = namespace["display"] = Mock()
    html = pd.DataFrame({"Name": ["A & B"], "Value": [0.000123]}).to_html()
    namespace["show_output"]({"text/html": html, "text/plain": "fallback"})
    rendered = display.call_args.args[0]
    assert html in rendered["text/html"] and "hydro-table" in rendered["text/html"]
    assert rendered["text/plain"] == "fallback"
    for data in ({"text/html": "<b>Title</b>"}, {"image/png": "image"}, {"text/plain": "log"}):
        namespace["show_output"](data)
        display.assert_called_with(data, raw=True)
