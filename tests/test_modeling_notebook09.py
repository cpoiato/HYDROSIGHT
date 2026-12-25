"""Run notebook 09 computation cells on a test-only panel without Drive or R2."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrosight import modeling as model
from hydrosight.modeling import config


class TestNotebook09(unittest.TestCase):
    def test_all_folds_required(self):
        for scores in ({1: 1}, {1: .2, 2: np.nan, 3: .1}, {1: .1, 2: .2, 3: 2}):
            with self.assertRaises(ValueError):
                model.mean_recall_top10(scores)
        self.assertAlmostEqual(model.mean_recall_top10({1: .2, 2: .5, 3: .2}), .3)

    def test_experiment(self):
        path = Path(__file__).resolve().parents[1] / "src/hydrosight/eda/notebooks/09_model_development.ipynb"
        cells = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"]
                 if c["cell_type"] == "code"]
        self.assertNotIn("average_precision", "".join(cells))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(plt.close, "all")
        root = Path(tmp.name)
        self.enterContext(patch.object(config, "CACHE_DIRS", {"V1": root / "models"}))
        self.enterContext(patch.object(config, "CPU_JOBS", 1))
        self.enterContext(patch.dict(config.RF_V1_INITIAL, n_estimators=2))
        self.enterContext(patch.dict(config.N_ITER_BY_VERSION, V1=2))
        self.enterContext(patch.object(config, "rf_param_dist", return_value={"n_estimators": [3, 4]}))
        dates = pd.date_range(config.DEVELOPMENT_START, config.DEVELOPMENT_END, freq="MS")
        panel = pd.MultiIndex.from_product(
            [dates, range(config.EXPECTED_SECTORS)], names=[config.REFERENCE_DATE, config.SECTOR_ID]
        ).to_frame(index=False)
        panel[config.TARGET] = (panel.cell_id % 17 == 0).astype(int)
        for window in config.V1_WINDOWS:
            panel[f"breaks_last_{window}m"] = (panel.cell_id % 7 == 0).astype(int)
        for column in config.WEATHER_GROUP:
            panel[column] = 0
        panel.to_parquet(root / "features.parquet", index=False)
        report = {"features": {"status": "PASS", "rows": len(panel), "columns": len(panel.columns)}}
        (root / "validation_report.json").write_text(json.dumps(report))
        env = dict(FEATURE_DIR=root, ROOT_DIR=root, repo_commit="fixture", display=Mock())
        first = next(i for i, source in enumerate(cells) if source.startswith("import json"))
        with patch("hydrosight.eda.notebook_runtime.assert_checkout") as verify_checkout:
            for source in cells[first:]:
                if "overlap_pct =" in source:
                    self.enterContext(patch.object(model, "run_ablation_study",
                                                   side_effect=AssertionError("Unexpected cache search")))
                    self.enterContext(patch("sklearn.ensemble.RandomForestClassifier.fit",
                                            side_effect=AssertionError("Unexpected diagnostic fit")))
                exec(compile(source, str(path), "exec"), env)
            verify_checkout.assert_called_once_with(root, "fixture")
        self.assertEqual(env["overlap_pct"].shape, (3, 3))
        self.assertEqual(env["score_summary"].shape[0], 6)
        self.assertEqual(env["tie_summary"].shape[0], 9)
        self.assertEqual(set(env["importance"]["feature"]), set(env["x_val"][1].columns))
        table = env["ablation_table"]
        self.assertEqual(list(table.index), ["Full RF", "History only (masked)", "Weather only (masked)"])
        self.assertAlmostEqual(table.loc["Full RF", "Mean (%)"], 100 * env["optimized_mean"])
        self.assertAlmostEqual(table.loc["Full RF", "Change vs full (pp)"], 0)
        for label, results in env["scenarios"].items():
            selected = model.select_top_sectors(results)
            scores = model.calculate_recall_top10(results, selected, verbose=False)
            self.assertAlmostEqual(table.loc[label, "Mean (%)"], 100 * model.mean_recall_top10(scores))
            self.assertAlmostEqual(table.loc[label, "Tied slots (%)"], model.tie_diagnostics(results)["tie_pct"].mean())
        self.assertEqual(len(env["search_results"]), 2)
        self.assertAlmostEqual(env["optimized_mean"], env["search_results"]["mean_recall"].max())
        self.assertEqual(list(env["comparison"].columns), ["Precision", "Recall", "F1", "Recall@Top10%"])
        self.assertTrue(env["comparison"].iloc[0, :3].isna().all())
        for fold, frame in env["df_val"].items():
            np.testing.assert_array_equal(env["baseline_scores"][fold], frame.breaks_last_12m)
            self.assertTrue(env["df_top10"][fold].groupby("reference_date").size().eq(252).all())
        self.assertTrue((root / "models" / config.NOTEBOOK09_CACHE).is_dir())
        with self.assertRaises(model.CacheMiss):
            model.fit_or_load(env["estimator"], env["x_train"][1], env["y_train"][1],
                              "wrong_group", version="V1", cache_group="different")
