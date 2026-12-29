"""Exercise the Colab selector in isolated Python processes, without Drive or DVC."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src/hydrosight"


class NotebookModelingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Notebook Test")
        self.git("config", "user.email", "test@example.invalid")
        pkg = self.root / "src/hydrosight"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").touch()
        self.snapshots = {}
        for notebook, version in [(9, "V1"), (11, "V2"), (13, "V3")]:
            (self.root / "dvc.lock").write_text(version)
            (pkg / "historical.py").write_text(f"VERSION = {version!r}")
            self.snapshots[notebook] = self.commit(version)

        shutil.copytree(SOURCE / "modeling", pkg / "modeling",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.pin = self.commit("Approved modeling package")
        self.snapshots[14] = self.snapshots[13]
        (pkg / "modeling/research_marker.py").write_text("NOTEBOOK = 14")
        self.research_pin = self.commit("Independent research modeling package")
        # A later main must not leak either newer models or other scientific code.
        (pkg / "modeling/config.py").write_text("raise RuntimeError('Unpinned code')")
        (pkg / "historical.py").write_text("raise RuntimeError('Wrong snapshot')")
        (pkg / "eda").mkdir()
        shutil.copyfile(SOURCE / "eda/notebook_checkout.py", pkg / "eda/notebook_checkout.py")
        self.git("update-ref", "refs/remotes/origin/main", self.commit("New main"))

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-m", message)
        return self.git("rev-parse", "HEAD")

    def run_kernel(self, notebook, pin, script):
        bootstrap = f"""
import sys, subprocess
from pathlib import Path
root = Path.cwd()
source = subprocess.check_output(
    ["git", "show", "origin/main:src/hydrosight/eda/notebook_checkout.py"], text=True)
def select():
    selector = {{"__name__": "notebook_checkout"}}
    exec(compile(source, "notebook_checkout.py", "exec"), selector)
    selector["NOTEBOOK_REVISIONS"] = {self.snapshots!r}
    selector["MODELING_REVISION"] = {pin!r}
    selector["NOTEBOOK_MODELING_REVISIONS"] = {{14: {self.research_pin!r}}}
    return selector["select_notebook_revision"](root, {notebook})
assert select() == {self.snapshots[notebook]!r}
assert "hydrosight" not in sys.modules
sys.path.insert(0, str(root / "src"))
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap + script],
                       cwd=self.root, check=True)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.snapshots[notebook])
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_pinned_package_isolated_from_all_three_snapshots(self):
        for notebook, version in [(9, "V1"), (11, "V2"), (13, "V3")]:
            with self.subTest(version=version):
                self.run_kernel(notebook, self.pin, f"""
from hydrosight import historical
from hydrosight.modeling import config, prepare_temporal_folds
assert historical.VERSION == (root / "dvc.lock").read_text() == {version!r}
assert config.N_FEATURES == {{"V1": 16, "V2": 19, "V3": 21, "V4": 23}}
assert callable(prepare_temporal_folds)
from hydrosight import modeling as model
assert callable(model.calculate_average_precision)
assert callable(model.prepare_prediction_results)
assert callable(model.select_top_sectors)
assert callable(model.calculate_recall_top10)
assert callable(model.mean_recall_top10)
assert callable(model.historical_baseline)
assert callable(model.calculate_ranking_metrics)
assert callable(model.calculate_annual_capture)
assert callable(model.summarize_model_metrics)
assert not (root / "src/hydrosight/modeling").exists()
assert select() == {self.snapshots[notebook]!r}
from hydrosight.modeling import config as again
assert again is config
""")

    def test_missing_pin_has_no_fallback_and_does_not_block_eda(self):
        self.run_kernel(9, "0" * 40, """
from hydrosight import historical
assert historical.VERSION == "V1"
try:
    import hydrosight.modeling
except (ImportError, subprocess.CalledProcessError):
    pass
else:
    raise AssertionError("Unexpected fallback to another modeling revision")
""")

    def test_notebook14_uses_distinct_modeling_commit_on_same_data(self):
        self.run_kernel(14, self.pin, """
from hydrosight import historical
from hydrosight.modeling import research_marker
assert historical.VERSION == "V3"
assert research_marker.NOTEBOOK == 14
assert select() == (subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
""")
        self.run_kernel(13, self.pin, """
from hydrosight import historical
from hydrosight.modeling import config
assert historical.VERSION == "V3"
try:
    from hydrosight.modeling import research_marker
except ImportError:
    pass
else:
    raise AssertionError("Notebook 13 unexpectedly loaded Notebook 14 code")
""")
