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
    cells = notebook_cells(15)
    source = "".join("".join(c["source"]) for c in cells)
    assert "training.run_randomized_search(" in source
    assert "retrospective_review" not in source and "holdout_months" not in source
    for cell in cells:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "15", "exec")
    for number in (0, 17):
        with pytest.raises(ValueError):
            notebook_cells(number)


def test_controller_reuses_checkout_and_leaves_host_untouched(tmp_path, monkeypatch):
    source = "".join(json.loads(CONTROLLER.read_text())["cells"][1]["source"])
    home = tmp_path / "course"
    source = source.replace("/content/hydrosight", str(home))
    colab = ModuleType("google.colab")
    colab.userdata = Mock()
    colab.drive = Mock()
    drive = tmp_path / "MyDrive"
    drive.mkdir()
    source = source.replace("/content/drive/MyDrive", str(drive))
    colab.userdata.get.side_effect = lambda name: "test-" + name
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    commands = []
    revision = "a" * 40

    def run(args, **kwargs):
        commands.append(args)
        if args[:2] == ["git", "clone"]:
            (home / revision).mkdir()
            (home / revision / "uv.lock").write_text("lock")
            (home / revision / ".python-version").write_text("3.13.18")
            (home / revision / "scripts").mkdir()
            (home / revision / "scripts/colab_paths.py").write_text(
                (ROOT / "scripts/colab_paths.py").read_text())
        elif "pip" in args and "install" in args:
            assert "--target" in args
            binary = home / "uv-0.13.15/bin/uv"
            binary.parent.mkdir(parents=True)
            binary.touch()
        else:
            assert "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" not in kwargs["env"]

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=[
        revision + "\trefs/heads/main",
        "main", "https://github.com/cpoiato/HYDROSIGHT.git",
        "", revision] * 2))
    process = Mock()
    process.stdout = ["first test-HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY\n",
                      "HYDROSIGHT_CELL_END\n", "second\n", "HYDROSIGHT_CELL_END\n"]
    process.wait.return_value = 0
    popen = Mock()
    popen.return_value.__enter__ = Mock(return_value=process)
    popen.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(subprocess, "Popen", popen)
    namespace = {}
    exec(source, namespace)
    assert not popen.called
    _, _, store = namespace["open_store"]()
    namespace.update(home=home, project=home / revision, store=store)
    namespace["run_notebook"](1)
    attempt, = (store / "01").iterdir()
    assert namespace["replay"](attempt)
    assert "test-HYDROSIGHT" not in (attempt / "cell-00001.json").read_text()
    (attempt / "cell-00002.json").unlink()
    assert not namespace["replay"](attempt)
    (home / revision / "uv.lock").write_text("different lock")
    assert namespace["open_store"]()[2] != store
    (home / revision / "uv.lock").write_text("lock")
    process.wait.return_value = 1
    with pytest.raises(RuntimeError, match="stopped"):
        namespace["run_notebook"](2)
    partial, = (store / "02").iterdir()
    assert (partial / "cell-00002.json").exists()
    assert not namespace["replay"](partial)
    assert popen.call_args.kwargs["env"]["HYDROSIGHT_CANDIDATE_CACHE_DIR"] == str(store / "training/02")
    with pytest.raises(ValueError):
        namespace["run_notebook"](16, force=True)
    assert sum("clone" in args for args in commands) == 1
    assert sum("install" in args for args in commands) == 1
    assert sum("sync" in args and "--locked" in args for args in commands) == 2
    assert popen.call_args.args[0] == [str(home / "cpu/bin/python"), "-u", "scripts/run_colab.py", "2"]
    assert "test-HYDROSIGHT_GITHUB_TOKEN" not in str(popen.call_args.kwargs["env"])

    process.wait.return_value = 0
    namespace["PARALLEL_RF_FOLDS"] = True
    namespace["run_notebook"](13)
    assert popen.call_args.kwargs["env"]["HYDROSIGHT_PARALLEL_RF_FOLDS"] == "1"
    assert popen.call_args.kwargs["env"]["HYDROSIGHT_CANDIDATE_CACHE_DIR"] == str(store / "training/13")
    other = store / "training/01/keep"
    other.touch()
    marker = store / "training/13/old.npz"
    marker.touch()
    process.wait.return_value = 0
    namespace["run_notebook"](2)
    assert marker.exists()
    namespace["run_notebook"](13, force=True)
    assert other.exists() and not marker.exists()
    assert not list((store / "13").glob("*/previous-cache"))
    marker.touch()
    process.wait.return_value = 1
    with pytest.raises(RuntimeError, match="stopped"):
        namespace["run_notebook"](13, force=True)
    assert other.exists() and not marker.exists()
    assert len(list((store / "13").glob("*/previous-cache/old.npz"))) == 1


    process.wait.return_value = 0
    with pytest.raises(FileNotFoundError, match="reviewed Notebook 14"):
        namespace["run_notebook"](15)
    export = store.parents[2] / "nb14_mlflow_evidence.json"
    export.touch()
    colab.userdata.get.reset_mock()
    namespace["run_notebook"](15)
    assert {call.args[0] for call in colab.userdata.get.call_args_list} == {
        "HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"}
    env = popen.call_args.kwargs["env"]
    assert env["NB14_EXPORT_PATH"] == str(export)
    assert env["HYDROSIGHT_CANDIDATE_CACHE_DIR"] == str(store / "training/15")
    assert (store / "training/15").is_dir()

    output = store.parents[3] / "nb16-cat-v1"
    with pytest.raises(RuntimeError, match="Explicit final evaluation authorization"):
        namespace["run_notebook"](16)
    output.mkdir()
    with pytest.raises(RuntimeError, match="Incomplete final validation"):
        namespace["run_notebook"](16)
    (output / "complete.json").write_text("{}")
    colab.userdata.get.reset_mock()
    namespace["run_notebook"](16)
    assert not colab.userdata.get.called
    env = popen.call_args.kwargs["env"]
    assert env["NB16_OUTPUT"] == str(output)
    assert env["NB16_CONFIRM_FINAL_EVALUATION"] == "0"
    assert "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" not in env
    with pytest.raises(ValueError, match="restricted"):
        namespace["run_notebook"](1, force=True)



def test_menu_dispatches_one_notebook_per_click(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    widgets = MagicMock()
    widgets.HTML.side_effect = lambda value, **kwargs: Mock(value=value)
    widgets.Output.side_effect = MagicMock
    widgets.Checkbox.side_effect = lambda **kwargs: Mock(disabled=False, **kwargs)
    widgets.Button.side_effect = lambda **kwargs: Mock(disabled=False, **kwargs)
    monkeypatch.setitem(sys.modules, "ipywidgets", widgets)
    calls = []

    def run(number, **kwargs):
        assert all(b.disabled for b in buttons + [o for o in options if o is not None])
        assert kwargs == ({"confirm": False} if number == 16 else
                          {"force": number == 13} if number >= 9 else {})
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

    namespace = {"run_notebook": run, "display": Mock(), "open_store": lambda: (None, None, tmp_path), "TRAINING_NOTEBOOKS": frozenset(range(9, 16))}
    exec("".join(json.loads(CONTROLLER.read_text())["cells"][2]["source"]), namespace)
    buttons = namespace["buttons"]
    checks = namespace["checks"]
    options = namespace["retrain"]
    assert len(options) == 16 and all(o is None for o in options[:8])
    assert not any(o.value for o in options[8:])
    options[12].value = True
    panels = namespace["panels"]
    results = namespace["results"]
    assert not calls and len(buttons) == 16
    assert widgets.HBox.call_count == 16
    for number, button in enumerate(buttons, 1):
        assert button.description == "Executer"
        assert button.tooltip.startswith(f"Run {number:02} ")
        button.on_click.call_args.args[0](button)
        assert calls == list(range(1, number + 1))
        expected = {2: "Failed", 3: "Interrupted"}.get(number, "Completed")
        assert expected in namespace["status"].value
        assert not any(b.disabled for b in buttons + [o for o in options if o is not None])
        assert options[number - 1] is None or not options[number - 1].value
        assert all(b.description == "Executer" for b in buttons)
        assert ("✓" in checks[number - 1].value) == (expected == "Completed")
        assert "✓" in checks[0].value

    assert len(results.children) == 16
    previous = results.children
    namespace["execute"](buttons[0])
    assert results.children == previous
    assert panels[1].clear_output.call_count == 2
    for number in range(2, 17):
        panels[number].clear_output.assert_called_once_with(wait=True)
    assert not checks[0].value
    assert "✓" in checks[-1].value
    assert not any(b.disabled for b in buttons)

    for number in ("01", "02"):
        (tmp_path / number / "20261229Z").mkdir(parents=True)
    namespace["replay"] = lambda folder: folder.parent.name == "01"
    exec("".join(json.loads(CONTROLLER.read_text())["cells"][2]["source"]), namespace)
    assert "✓" in namespace["checks"][0].value
    assert not namespace["checks"][1].value
    assert list(namespace["panels"]) == [1, 2]
    assert len(calls) == 17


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


def test_worker_marks_only_completed_cells(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_colab

    cells = [{"cell_type": "code", "source": [line]} for line in (
        'print("ok")', 'raise ValueError("interrupted")')]
    monkeypatch.setattr(run_colab, "notebook_cells", lambda number: cells)
    with pytest.raises(ValueError, match="interrupted"):
        run_colab.run(1)
    output = capsys.readouterr().out
    assert output.count("HYDROSIGHT_CELL_END") == 1
    assert "Notebook 01 completed." not in output

def test_menu_switches_revisions_without_restarting_or_modifying_old_checkout(tmp_path, monkeypatch):
    source = "".join(json.loads(CONTROLLER.read_text())["cells"][1]["source"])
    home = tmp_path / "course"
    repo = tmp_path / "remote"
    branch = "main"
    subprocess.run(["git", "init", "-q", "-b", branch, str(repo)], check=True)
    colab = ModuleType("google.colab")
    colab.userdata = Mock()
    colab.userdata.get.return_value = "fake"
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    namespace = {}
    exec(source.replace("/content/hydrosight", str(home)).replace(
        "https://github.com/cpoiato/HYDROSIGHT.git", str(repo)), namespace)

    def publish(mode):
        (repo / "mode").write_text(mode)
        subprocess.run(["git", "add", "mode"], cwd=repo, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@example.invalid",
                        "commit", "-qm", mode], cwd=repo, check=True)
        return namespace["checkout"]()[1]

    old = publish("COLAB")
    current = publish("ALL")
    assert (old / "mode").read_text() == "COLAB"
    assert (current / "mode").read_text() == "ALL"
    assert namespace["checkout"]()[1] == current


def test_direct_session_runs_editable_cells_in_real_isolated_worker(tmp_path, monkeypatch, capsys):
    """Use a real worker process with synthetic Python cells; never load notebook data."""
    import os
    from IPython.core.interactiveshell import InteractiveShell

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    colab = ModuleType("google.colab")
    colab.userdata = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    import importlib
    course = importlib.import_module("colab_runner")
    monkeypatch.setattr(course, "open_store", lambda selection: (tmp_path, ROOT, tmp_path))
    attempt = tmp_path / "interactive"
    attempt.mkdir()
    env = {**os.environ, "HYDROSIGHT_R2_READ_ACCESS_KEY_ID": "synthetic-reader",
           "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY": "synthetic-secret", "MPLBACKEND": "Agg"}
    monkeypatch.setattr(course, "prepare_run", lambda number, **kw: (
        [sys.executable, "-u", str(ROOT / "scripts/run_colab.py"), str(number)],
        env, attempt, attempt / "previous-cache"))
    shell = InteractiveShell.instance()
    session = course.DirectSession(1, (tmp_path, ROOT, "fixture"))
    try:
        course.attach_direct_session(shell, session)
        # The host never receives the variable. Edits and repeated cells share
        # the worker namespace and display outputs, without running other cells.
        shell.run_cell("fixture_value = 40").raise_error()
        shell.run_cell("fixture_value += 2\nprint(fixture_value)").raise_error()
        assert "fixture_value" not in shell.user_ns
        assert "42" in capsys.readouterr().out
        shell.run_cell("print('synthetic-secret')").raise_error()
        assert "[redacted]" in capsys.readouterr().out
        assert "synthetic-secret" not in (attempt / "cell-00003.json").read_text()
        with pytest.raises(ValueError, match="Cell failed"):
            session.run_cell("raise RuntimeError('fixture failure')")
        session.run_cell("print(fixture_value + 1)")
        assert "43" in capsys.readouterr().out
        assert not (attempt / "complete.json").exists()
    finally:
        course.stop_direct_session(shell)
    assert session.process.poll() is not None


def test_embedded_course_and_numbered_bootstraps_are_generated():
    from scripts.sync_notebook_bootstrap import HOST, bootstrap
    source = "".join(json.loads(CONTROLLER.read_text())["cells"][1]["source"])
    assert source == HOST.read_text().split("\nclass DirectSession:", 1)[0].rstrip()
    for path in (ROOT / "src/hydrosight/eda/notebooks").rglob("*.ipynb"):
        number = int(path.name.split("_", 1)[0])
        first = next(c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code")
        assert "".join(first["source"]) == bootstrap(number)


def test_all_direct_docker_bootstraps_without_data_access(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("HYDROSIGHT_CONTAINER", "1")
    monkeypatch.setenv("HYDROSIGHT_ROOT", str(ROOT))
    for path in (ROOT / "src/hydrosight/eda/notebooks").rglob("*.ipynb"):
        number = int(path.name.split("_", 1)[0])
        source = "".join(next(c for c in json.loads(path.read_text())["cells"]
                              if c["cell_type"] == "code")["source"])
        scope = {}
        if number == 16:
            with pytest.raises(RuntimeError, match="Set NB16_OUTPUT"):
                exec(source, scope)
        else:
            exec(source, scope)
            assert scope["candidate_root"] == ROOT
            assert scope["NOTEBOOK_ID"] == number
            assert scope["in_colab"] is False


def test_delivered_notebooks_have_neutral_names_and_valid_cells():
    import nbformat

    paths = [CONTROLLER, *(ROOT / "src/hydrosight/eda/notebooks").rglob("*.ipynb")]
    assert len(paths) == 17
    for path in paths:
        raw = path.read_text()
        assert "course" not in raw.casefold(), path
        book = nbformat.read(path, 4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
