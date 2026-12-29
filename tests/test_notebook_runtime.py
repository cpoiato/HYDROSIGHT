"""Contracts for read-only notebook preparation; no network in tests."""
import ast
import json
import re
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import pytest

from hydrosight.eda import notebook_checkout
from hydrosight.eda.notebook_runtime import assert_checkout, prepare_notebook
from scripts.verify_eda_parity import DATASETS

ROOT = Path(__file__).resolve().parents[1]


NOTEBOOK_DIRECTORY = ROOT / "src/hydrosight/eda/notebooks"
EXPLORATORY_NOTEBOOKS = {
    "07_eda_historical_infrastructure_feasibility.ipynb",
    "08_eda_feature_engineering.ipynb",
    "09_model_development.ipynb",
    "10_historical_feature_enrichment.ipynb",
    "11_model_development_v2.ipynb",
    "12_advanced_feature_engineering.ipynb",
    "13_model_development_v3.ipynb",
    "14_model_development_v3_other_algoritms.ipynb",
}


def test_notebook_inventory():
    """Keep the six required parity notebooks and permit only reviewed additional names."""
    actual = {path.name for path in NOTEBOOK_DIRECTORY.glob("*.ipynb")}
    required = set(DATASETS)
    assert required <= actual, f"Missing parity notebooks: {required - actual}"
    assert actual <= required | EXPLORATORY_NOTEBOOKS, (
        f"Unexpected notebook names: {actual - required - EXPLORATORY_NOTEBOOKS}"
    )


def test_exploratory_notebook_code():
    """Check exploratory Python cells without executing them or accessing R2."""
    for path in sorted(NOTEBOOK_DIRECTORY.glob("*.ipynb")):
        if path.name not in EXPLORATORY_NOTEBOOKS:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for cell in data["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if not any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
                ast.parse(source, filename=path.name)


def test_all_notebooks_share_the_same_bootstrap_and_approved_sources():
    notebooks = [NOTEBOOK_DIRECTORY / name for name in sorted(DATASETS)]
    bootstrap = []
    for path in notebooks:
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"]
        starts = [c for c in cells if c.startswith("# Initialize the HYDROSIGHT checkout")]
        assert len(starts) == 1, path.name
        bootstrap.append(re.sub(r"(?m)^NOTEBOOK_ID = \d+$", "NOTEBOOK_ID = <id>", starts[0]))
        assert sum("approved = prepare_notebook(" in c for c in cells) == 1
        prep = [c for c in cells if c.startswith("# Retrieve and validate the selected DVC inputs")]
        assert len(prep) == 1
        assert "refs/remotes/origin/main" in prep[0]
        assert 'f"{preparation_commit}:src/hydrosight/eda/notebook_runtime.py"' in prep[0]
        assert prep[0].index('prepare_notebook = runtime["prepare_notebook"]') < prep[0].index("approved = prepare_notebook(")
        assert "from hydrosight.eda.notebook_runtime import prepare_notebook" not in prep[0]
        body = "\n".join(cells)
        assert "latest_file = files[-1]" not in body
        assert "water_main_breaks_clean_20261105" not in body
        assert "public_water_mains_clean_20261105" not in body
        assert sum('["git", "fetch"' in c for c in cells) == 1
        assert '"reports" / "eda" / "exports"' in body
        for cell in cells:
            # All Python cells must compile independently; IPython magic is not Python.
            if not any(line.lstrip().startswith(("%", "!")) for line in cell.splitlines()):
                ast.parse(cell, filename=path.name)
    assert len(set(bootstrap)) == 1


def test_spatial_notebook_uses_locked_inputs_and_checks_equivalence():
    path = ROOT / "src/hydrosight/eda/notebooks/06_eda_spatial_relationships.ipynb"
    body = "\n".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"])
    for name in ("pipeline/preprocessed/pipes.jsonl", "pipeline/preprocessed/water_breaks.jsonl",
                 "pipeline/break_history/breaks_by_sector_month.csv",
                 "pipeline/spatial_relationships/sector_summary.jsonl"):
        assert name in body
    assert "grids_equal(grid, active_grid)" in body
    assert "grid = active_grid" in body
    assert "canonical_summary" in body


def test_checkout_change_is_rejected(tmp_path):
    with patch("hydrosight.eda.notebook_runtime.subprocess.check_output", return_value="other\n"):
        with pytest.raises(RuntimeError, match="Git commit changed"):
            assert_checkout(tmp_path, "expected")


def test_missing_credentials_prevents_pull(tmp_path):
    with patch("hydrosight.eda.notebook_runtime.assert_checkout"), patch(
        "hydrosight.eda.notebook_runtime.subprocess.run"
    ) as run:
        with pytest.raises(ValueError, match="Missing read-only"):
            prepare_notebook(tmp_path, "commit", source_keys=[], derived=[], credentials={})
        run.assert_not_called()


def test_notebook_snapshot_assignments():
    assert set(notebook_checkout.NOTEBOOK_REVISIONS) == set(range(1, 15))
    assert len(set(notebook_checkout.NOTEBOOK_REVISIONS[i] for i in range(1, 11))) == 1
    assert notebook_checkout.NOTEBOOK_REVISIONS[11] != notebook_checkout.NOTEBOOK_REVISIONS[1]
    assert notebook_checkout.NOTEBOOK_REVISIONS[12] == notebook_checkout.NOTEBOOK_REVISIONS[11]
    assert notebook_checkout.NOTEBOOK_REVISIONS[13] not in {notebook_checkout.V1, notebook_checkout.V2}
    assert notebook_checkout.NOTEBOOK_REVISIONS[13] == notebook_checkout.V3
    for path in NOTEBOOK_DIRECTORY.glob("*.ipynb"):
        notebook_id = int(path.name.split("_", 1)[0])
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        if notebook_id == 14:
            # Notebook 14 pins a separate corrected development checkout in Colab.
            code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            assert sum(line.strip() == 'revision = "cc2b794ec49b633cd46a77f39e291c8072fac882"' for line in code.splitlines()) == 1
            assert 'Repo(root).git.checkout("--detach", revision)' in code
            assert 'assert Repo(root).head.commit.hexsha == revision' in code
            assert code.count("retrieve_data(root, revision, [") == 1
            assert 'history.month.between("2000-01-01", config.OUTCOMES_END)' in code
            assert 'assert df_features.reference_date.max() == pd.Timestamp("2023-07-01")' in code
            continue
        starts = [
            "".join(c["source"]) for c in cells
            if c["cell_type"] == "code"
            and "".join(c["source"]).startswith("# Initialize the HYDROSIGHT checkout")
        ]
        assert len(starts) == 1, path.name
        source = starts[0]
        if notebook_id in (9, 10, 11, 12, 13):
            assert "from notebook_init import notebook_init, retrieve_data" in source
            assert 'drive.mount("/content/drive")' in source
            assert f"ROOT_DIR, repo_commit = notebook_init({notebook_id})" in source
            assert "git clone" not in source and "subprocess.run(" not in source
            retrieval = [ast.parse("".join(c["source"])) for c in cells
                         if c["cell_type"] == "code" and "retrieve_data(" in "".join(c["source"])]
            assert len(retrieval) == 1
            call = retrieval[0].body[0]
            if notebook_id == 13:
                assert isinstance(call, ast.If) and ast.unparse(call.test) == "not LOCAL"
                call = call.body[0]
            targets = ["data/pipeline/feature_engineering"]
            if notebook_id in (12, 13):
                targets = [
                    "data/processed/spatial_grid.geojson.dvc",
                    "data/pipeline/preprocessed",
                    "data/pipeline/break_history",
                    "data/pipeline/feature_engineering",
                ]
            if notebook_id == 10:
                targets.extend(["data/pipeline/break_history", "data/pipeline/preprocessed"])
            expected = ast.parse(f"retrieve_data(ROOT_DIR, repo_commit, {targets!r})").body[0]
            assert ast.dump(call) == ast.dump(expected)
            expected_revision = {
                11: notebook_checkout.V2,
                12: notebook_checkout.V2,
                13: notebook_checkout.V3,
            }.get(notebook_id, notebook_checkout.V1)
            assert notebook_checkout.NOTEBOOK_REVISIONS[notebook_id] == expected_revision
            continue
        assert f"NOTEBOOK_ID = {notebook_id}\n" in source
        assert 'origin/main:src/hydrosight/eda/notebook_checkout.py' in source
        assert source.index('selector["select_notebook_revision"]') < source.index("sys.path.insert")
        assert '["git", "pull"' not in source
        assert notebook_id in notebook_checkout.NOTEBOOK_REVISIONS


def test_notebook10_controlled_comparison():
    """Use one 300-tree configuration and the same validation rows for both panels."""
    path = NOTEBOOK_DIRECTORY / "10_historical_feature_enrichment.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    tree = ast.parse(source)
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls.count("model.prepare_temporal_folds") == 1
    assert calls.count("model.evaluate_candidates") == 1
    assert calls.count("RandomForestClassifier") == 1
    assert "model.fit_or_load" in calls
    assert "model.history_diagnostics" in calls
    assert "model.calculate_classification_metrics" in calls
    assert "forest.predict" in calls
    assert "config.NOTEBOOK09_RECALL_TARGET" in source
    assert "model.plot_annual_capture" not in calls
    assert "model.evaluate_acceptance_criteria" not in calls
    assert 'mean_recall.loc["B02"]' in source
    assert "build_temporal_features" in calls
    assert 'params = {**config.RF_REFERENCE, "n_estimators": 300}' in source
    assert "RandomForestClassifier(**params)" in source
    assert "def fit_or_load" not in source
    assert "RandomizedSearchCV" not in calls
    assert not any(call.endswith((".to_parquet", ".to_csv")) for call in calls)


@pytest.fixture
def snapshot_repository(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-b", "main")
    git("config", "user.name", "Notebook Test")
    git("config", "user.email", "test@example.invalid")
    lock = tmp_path / "dvc.lock"
    lock.write_text("historical test fixture", encoding="utf-8")
    git("add", "dvc.lock")
    git("commit", "-m", "V1 fixture")
    v1 = git("rev-parse", "HEAD")
    lock.write_text("current test fixture", encoding="utf-8")
    git("commit", "-am", "V2 fixture")
    v2 = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", v2)
    monkeypatch.setattr(notebook_checkout, "NOTEBOOK_REVISIONS", {9: v1, 11: v2, 12: v2})
    monkeypatch.setattr(notebook_checkout, "sys", SimpleNamespace(modules={}, meta_path=[]))
    return tmp_path, v1, v2


def test_historical_checkout_and_current_snapshot(snapshot_repository):
    root, v1, v2 = snapshot_repository
    assert notebook_checkout.select_notebook_revision(root, 9) == v1
    assert (root / "dvc.lock").read_text() == "historical test fixture"
    assert notebook_checkout.select_notebook_revision(root, 9) == v1
    assert notebook_checkout.select_notebook_revision(root, 11) == v2
    assert (root / "dvc.lock").read_text() == "current test fixture"
    assert notebook_checkout.select_notebook_revision(root, 12) == v2
    assert (root / "dvc.lock").read_text() == "current test fixture"


def test_v3_snapshot_requires_approved_main(snapshot_repository, monkeypatch):
    root, _, _ = snapshot_repository
    lock = root / "dvc.lock"
    lock.write_text("V3 test fixture", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "V3 fixture"], cwd=root, check=True)
    v3 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    monkeypatch.setitem(notebook_checkout.NOTEBOOK_REVISIONS, 13, v3)
    # A published artifact is not yet approved while its commit is outside main.
    with pytest.raises(subprocess.CalledProcessError):
        notebook_checkout.select_notebook_revision(root, 13)
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", v3], cwd=root, check=True)
    assert notebook_checkout.select_notebook_revision(root, 13) == v3
    assert lock.read_text() == "V3 test fixture"


def test_unknown_notebook_is_rejected(snapshot_repository):
    root, _, _ = snapshot_repository
    with pytest.raises(ValueError, match="No approved snapshot"):
        notebook_checkout.select_notebook_revision(root, 99)


def test_dirty_checkout_is_rejected(snapshot_repository):
    root, _, _ = snapshot_repository
    (root / "dvc.lock").write_text("local changes", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        notebook_checkout.select_notebook_revision(root, 9)
    assert (root / "dvc.lock").read_text() == "local changes"


def test_switch_with_loaded_project_modules_is_rejected(snapshot_repository):
    root, _, _ = snapshot_repository
    notebook_checkout.sys.modules["hydrosight"] = object()
    with pytest.raises(RuntimeError, match="Restart the Colab runtime"):
        notebook_checkout.select_notebook_revision(root, 9)


def test_prepare_pulls_distinct_targets_sequentially(tmp_path):
    # Test-only mocks: real notebook execution always pulls real R2 artifacts.
    from hydrosight.eda import notebook_runtime as module

    credentials = {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test"}
    with (
        patch.object(module, "assert_checkout"),
        patch.object(module.subprocess, "run") as run,
        patch.object(module, "approved_sources", side_effect=ValueError("stop after pull")) as verify,
    ):
        with pytest.raises(ValueError, match="stop after pull"):
            module.prepare_notebook(
                tmp_path, "historical", source_keys=["pipes"],
                derived=["boundary", "pipes", "water_breaks"], credentials=credentials,
            )
        assert [call.args[0] for call in run.call_args_list] == [
            [sys.executable, "-m", "dvc", "pull", "-r", "r2", target]
            for target in [
                "data/raw.dvc",
                "data/processed/calgary_boundary.geojson.dvc",
                "data/pipeline/preprocessed",
            ]
        ]
        for call in run.call_args_list:
            assert call.kwargs["check"] is True
            assert call.kwargs["cwd"] == tmp_path.resolve()
            assert "AWS_SESSION_TOKEN" not in call.kwargs["env"]
        verify.assert_called_once_with(tmp_path.resolve(), verify_files=True)


def test_prepare_stops_on_failed_individual_pull(tmp_path):
    from hydrosight.eda import notebook_runtime as module

    credentials = {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test"}
    with (
        patch.object(module, "assert_checkout"),
        patch.object(module.subprocess, "run", side_effect=[
            None, subprocess.CalledProcessError(255, ["dvc", "pull"])
        ]) as run,
        patch.object(module, "approved_sources") as verify,
    ):
        with pytest.raises(subprocess.CalledProcessError):
            module.prepare_notebook(
                tmp_path, "historical", source_keys=["pipes"],
                derived=["boundary", "water_breaks"], credentials=credentials,
            )
        assert run.call_count == 2
        verify.assert_not_called()


def test_notebook11_v2_random_forest_comparison():
    path = NOTEBOOK_DIRECTORY / "11_model_development_v2.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    ast.parse(code)
    assert code.index("retrieve_data(") < code.index("pq.read_metadata(")
    assert 'VERSION = "V2"' in code
    assert "config.RF_V2_INITIAL" in code
    assert "config.HISTORICAL_WINDOWS[VERSION]" in code
    assert "config.RECALL_TOP10_TARGET" in code
    assert "model.mean_recall_top10(scores)" in code
    assert '"mean_recall", ascending=False, kind="stable"' in code
    assert 'best_params_unbalanced.update({"class_weight": None})' in code
    assert 'best_params_balanced.update({"class_weight": "balanced"})' in code
    assert '"RF Balanced Subsample": (optimized_metrics, optimized_mean)' in code
    assert "RandomizedSearchCV(" not in code


@pytest.mark.parametrize("number", [12, 13])
def test_development_comparison_uses_shared_protocol(number):
    path, = NOTEBOOK_DIRECTORY.glob(f"{number}_*.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "model.development_comparison(df_universal_fold)" in code
    assert "model.build_performance_summary(df_universal_fold)" in code
    annual_charts = ["".join(c["source"]) for c in cells
                     if c["cell_type"] == "code" and "Annual Break Capture" in "".join(c["source"])
                     and "plt.show(" in "".join(c["source"])]
    assert annual_charts
    assert all(".axhline(" not in chart for chart in annual_charts)
    if number == 13:
        assert "shared_search.run_search(" in code
        assert "RandomizedSearchCV(" not in code


@pytest.mark.parametrize("number", [12, 13])
def test_notebooks_reuse_modeling_and_keep_experiments(number):
    path, = NOTEBOOK_DIRECTORY.glob(f"{number}_*.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    tree = ast.parse(code)
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    shared = {
        "prepare_temporal_folds", "fit_or_load", "train_model", "build_baseline_scores",
        "calculate_ranking_metrics", "build_evaluation_inputs", "evaluate_candidates",
    }
    assert not functions.intersection(shared | {"run_randomized_search", "run_ablation_study"})
    # Shared training handles cache access and the universal evaluator computes rankings.
    shared -= {"fit_or_load", "calculate_ranking_metrics"}
    if number == 13:
        shared.remove("train_model")  # shared_search reloads the winning folds.
    assert all(f"model.{name}(" in code for name in shared)
    if number == 12:
        calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
        assert calls.count("RandomForestClassifier") == calls.count("XGBClassifier") == 1
        assert calls.count("model.run_ablation_study") == 1
        assert "model.fit_or_load" not in calls
        assert "model.run_randomized_search" not in calls
        assert "config.XGB_V2_OPTIMIZED" in code
        assert "config.RF_REFERENCE" not in code
        assert "extra_features=new_features" in code
        assert all(f"E{i:02d} " in code for i in range(21))
        assert "audit_checks" in code and "additional_spatial_history" in code
        assert "len(new_features) == 12" in code
        assert "len(references) * len(additions)" in code
        assert "layout=(-1, 2)" in code
    else:
        assert "shared_search.run_search(" in code
        assert "shared_search.collect(" in code
        assert "shared_search.share_panel(" in code
        assert "model.calculate_classification_metrics(" in code
        assert "model.calculate_selection_overlap(" in code
        assert "assert_checkout(ROOT_DIR, repo_commit)" in code
        assert "if ready:" in code


def test_notebook13_searches_every_panel_independently():
    """The split workers together must perform the same eight independent jobs."""
    import pandas as pd
    from hydrosight.modeling import shared_search as shared

    path, = NOTEBOOK_DIRECTORY.glob("13_*.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    setup = next(s for s in code if "def prepare_experiment" in s)
    loop = next(s for s in code if "shared_search.run_search(" in s)
    keys = ["cell_id", "reference_date"]
    base = [f"x{i}" for i in range(19)]
    spatial = ["neighbor_breaks_last_12m", "neighbor_breaks_last_60m"]
    diameter = "infra_diameter_weighted_mean"
    columns = keys + ["target_6m"] + base + spatial + [diameter]
    panel = pd.DataFrame([[1] * len(columns)], columns=columns)
    panel["reference_date"] = pd.Timestamp("2023-07-01")
    calls = {}

    def prepare(frame, version, extra_features):
        assert version == "V2"
        assert frame.columns.tolist() == keys + ["target_6m"] + base + extra_features
        return {5: {1: frame}, 9: {1: frame.target_6m}}

    def run_search(folder, name, folds, signature, n_iter, device, allow_fit):
        assert name not in calls and n_iter == 50
        calls[name] = folds[5][1].columns[3:].tolist()

    scope = dict(panel=panel, diameter=diameter, pd=pd, folder=None, signature="test",
                 N_ITER=50, device="cpu", ALLOW_FIT=True,
                 shared_search=SimpleNamespace(PANELS=shared.PANELS, SPATIAL=shared.SPATIAL,
                                               run_search=run_search),
                 model=SimpleNamespace(prepare_temporal_folds=prepare),
                 config=SimpleNamespace(ROW_KEY=keys, EXCLUDED_COLUMNS=keys + ["target_6m"]))
    exec(setup.split("reference = prepare_experiment")[0], scope)
    scope.update(df_val={1: panel}, y_val={1: panel.target_6m})
    for mode in ["COLAB", "RF", "EVALUATION"]:
        scope["jobs"] = shared.MODES[mode]
        exec(loop, scope)
    expected = {"E00": base, "E13": base + spatial, "E16": base + [diameter],
                "E21": base + spatial + [diameter]}
    assert calls == {f"{family} {study}": features
                     for study, features in expected.items() for family in ("RF", "XGB")}


def test_course_notebooks_have_clean_outputs_and_ordered_sections():
    for number in range(1, 15):
        path, = NOTEBOOK_DIRECTORY.glob(f"{number:02}_*.ipynb" if number != 5 else "5_*.ipynb")
        cells = json.loads(path.read_text())["cells"]
        headings = [line for c in cells if c["cell_type"] == "markdown"
                    for line in "".join(c["source"]).splitlines() if line.startswith("## ")]
        stages = ["Objective", "Setup", "Load data", "Prepare data",
                  "Training" if number in (9, 10, 11, 13, 14) else "Analysis",
                  "Evaluation and plots", "Conclusion"]
        positions = [headings.index("## " + title) for title in stages]
        assert positions == sorted(positions), path
        for cell in cells:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == [] and cell["execution_count"] is None, path


def test_notebook14_preserves_each_classifier_panel_and_reference():
    from hydrosight.modeling import config
    from unittest.mock import Mock

    path, = NOTEBOOK_DIRECTORY.glob("14_*.ipynb")
    code = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"]
            if c["cell_type"] == "code"]
    train = Mock(return_value=({}, {}, {}))
    env = dict(original_features=[*config.NOTEBOOK13_BASE_FEATURES, *config.SPATIAL_FEATURES,
                                  config.NOTEBOOK13_DIAMETER],
               pipe_features=SimpleNamespace(columns=["inventory"]), folds=object(),
               training=SimpleNamespace(train_model=train), probabilities={})
    exec(next(s for s in code if s.startswith("without_inventory =")), env)
    helper = next(s for s in code if "def compare_features(" in s)
    exec(helper[helper.index("def compare_features("):], env)
    for name, candidate in [("forest", config.FINAL_REFERENCE), ("xgboost", config.FINAL_PRIMARY)]:
        env[name + "_sets"] = dict(env["feature_sets" if name == "forest" else "extended_sets"])
        env[name + "_sets"]["Notebook 13 reference"] = config.final_candidate_features(candidate)
    counts = {}
    for cell in code:
        for line in cell.splitlines():
            if not line.startswith("compare_features("):
                continue
            name, estimator, panels = ast.parse(line).body[0].value.args
            env[estimator.id] = object()
            train.reset_mock()
            exec(line, env)
            counts[name.value] = train.call_count
            assert [c.kwargs["features"] for c in train.call_args_list] == list(env[panels.id].values())
            assert all(c.args[0] is env[estimator.id] for c in train.call_args_list)
    assert counts == {"LightGBM": 8, "Explainable Boosting Machine": 8, "XGBoost": 9,
                      "CatBoost": 8, "Random Forest": 7, "Extra Trees": 6,
                      "Logistic Regression": 6, "Balanced Random Forest": 6}
    assert len(env["probabilities"]) == 58
