"""Run with PYTHONPATH=src python -m unittest discover -s tests -p test_modeling_integration.py -v.

Synthetic fixtures only. No network, training or production cache access.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV

from hydrosight import modeling as m
from hydrosight.modeling import config as c


def panel(version):
    # Two eligible sectors, one ineligible grid sector and one off-grid event.
    # All other eligible sectors have no recorded breaks.
    dates = pd.date_range(c.DEVELOPMENT_START, c.DEVELOPMENT_END, freq="MS")
    events = []
    for year in range(2011, 2024):
        for month, cell, count in [(1, 0, 2), (7, 0, 2), (11, 1, 1), (1, 3000, 1)]:
            events.append((cell, pd.Timestamp(year, month, 1), count))
    history = pd.DataFrame(events, columns=[c.SECTOR_ID, "month", "break_count"])
    source = pd.concat([history.month.repeat(history.break_count),
                        pd.Series([pd.Timestamp("2022-07-01")])], ignore_index=True)
    frame = pd.MultiIndex.from_product(
        [dates, range(c.EXPECTED_SECTORS)], names=[c.REFERENCE_DATE, c.SECTOR_ID]
    ).to_frame(index=False)
    cell, month = frame[c.SECTOR_ID], frame[c.REFERENCE_DATE].dt.month
    frame[c.TARGET] = ((cell == 0) | ((cell == 1) & month.between(6, 11))).astype("int8")
    for n in c.HISTORICAL_WINDOWS[version]:
        # Direct count from the event calendar, independent of the baseline code.
        active = np.zeros(len(frame), dtype="int16")
        for offset in range(1, n + 1):
            prior = (month - offset - 1) % 12 + 1
            active += 2 * ((cell == 0) & prior.isin([1, 7])).to_numpy()
            active += ((cell == 1) & prior.eq(11)).to_numpy()
        frame[f"breaks_last_{n}m"] = active
    for name in c.WEATHER_GROUP:
        frame[name] = np.int8(0)
    if version == "V3":
        for name in c.SPATIAL_FEATURES:
            frame[name] = np.int16(0)
    return frame.sample(frac=1, random_state=42), history, source


class TestModeling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = {v: self.root / v for v in c.CACHE_DIRS}
        self.enterContext(patch.object(c, "CACHE_DIRS", paths))
        self.guards = [
            self.enterContext(patch.object(cls, "fit", side_effect=AssertionError("Fit forbidden")))
            for cls in (LogisticRegression, RandomizedSearchCV, m.training.RandomForestClassifier)
        ]
        self.guards.append(self.enterContext(patch.object(
            m.training, "_save", side_effect=AssertionError("Cache write forbidden")
        )))

    def tearDown(self):
        for guard in self.guards:
            guard.assert_not_called()

    def test_public_api(self):
        self.assertEqual(len(m.__all__), len(set(m.__all__)))
        for name in m.__all__:
            self.assertTrue(hasattr(m, name), name)
        self.assertEqual((c.SELECTION_BUDGET, c.GAP), (252, 5))

    def test_prediction_helpers(self):
        frame = pd.DataFrame({
            "cell_id": [3, 2, 1, 4], "reference_date": ["Jan", "Jan", "Feb", "Feb"],
            "target_6m": [1, 0, 1, 0], "unused": 0,
        }, index=[9, 7, 4, 2])
        scores = {1: pd.Series([0.7, 0.7, 0.9, 0.1])}
        results = m.prepare_prediction_results({1: frame}, scores)
        self.assertEqual(results[1].index.tolist(), frame.index.tolist())
        self.assertNotIn("predicted_probability", frame)
        self.assertNotIn("unused", results[1])
        self.assertEqual(results[1].predicted_probability.tolist(), scores[1].tolist())
        top = m.select_top_sectors(results, budget=1)
        self.assertEqual(set(top[1].cell_id), {1, 2})
        with patch("builtins.print") as report:
            ap = m.calculate_average_precision({1: frame.target_6m}, scores)
            report.assert_called_once_with("Fold 1 Average Precision (AP): 83.33%")
        self.assertAlmostEqual(ap[1], 5 / 6)
        for invalid in [{}, {1: [0.1]}, {1: [0, 1, 0, np.nan]}]:
            with self.assertRaises(ValueError):
                m.prepare_prediction_results({1: frame}, invalid)

    def test_cache_miss_blocks_fit(self):
        x = pd.DataFrame({"x": [1, 2]})
        y = pd.Series([0, 1])
        with self.assertRaises(m.CacheMiss):
            m.fit_or_load(LogisticRegression(), x, y, "missing", version="V2")
        self.assertFalse(any(self.root.iterdir()))

    def test_invalid_population(self):
        frame, _, _ = panel("V1")
        with self.assertRaises(ValueError):
            m.validate_dataset(frame.iloc[1:], "V1")
        with self.assertRaises(ValueError):
            m.validate_dataset(frame.assign(unexpected=1), "V1")

    def test_monthly_target_and_incomplete_folds(self):
        folds = pd.DataFrame({
            "candidate": ["B02"] * 3 + ["RF"] * 3, "fold": [1, 2, 3] * 2,
            "selected": [3024] * 6, "recall_pct": [20., 30., 40., 30., 40., 50.],
        })
        report = m.development_comparison(folds)
        self.assertTrue(report.loc["RF", "Target reached"])
        self.assertEqual(report.loc["RF", "vs target (pp)"], 0)
        self.assertEqual(report.loc["RF", "vs B02 (pp)"], 10)
        self.assertFalse(report.loc["B02", "Target reached"])
        for bad in (folds.iloc[:-1], folds.iloc[3:], folds.assign(selected=504),
                    folds.assign(recall_pct=np.nan), pd.concat([folds, folds])):
            with self.assertRaises(ValueError):
                m.development_comparison(bad)

    def test_v1(self):
        self.check_version("V1")

    def test_v2(self):
        self.check_version("V2")

    def test_v3(self):
        self.check_version("V3")

    def test_notebook_12(self):
        frame, history, _ = panel("V2")
        extras = ["breaks_since_2016", "months_since_last_break", "break_recency_score",
                  "has_prior_break", *c.SPATIAL_FEATURES,
                  "distance_to_last_nearby_break", "neighbor_sectors_with_breaks"]
        dates = frame.reference_date
        first, second = frame.cell_id.eq(0), frame.cell_id.eq(1)
        years = dates.dt.year - 2016
        frame["breaks_since_2016"] = np.select(
            [first, second],
            [4 * years + 2 * (dates.dt.month > 1) + 2 * (dates.dt.month > 7),
             years + (dates.dt.month > 11)], default=0)
        gap = np.select([first, second], [(dates.dt.month - 2) % 6 + 1,
                                          (dates.dt.month - 12) % 12 + 1], default=0)
        frame["months_since_last_break"] = gap
        frame["break_recency_score"] = np.divide(1., gap, out=np.zeros(len(gap)), where=gap > 0)
        frame["has_prior_break"] = (gap > 0).astype(int)
        for name in extras[4:]:
            frame[name] = np.int16(0)
        folds = m.prepare_temporal_folds(frame, "V2", extra_features=extras)
        self.assertEqual(folds[2].shape, (228956, 27))
        scores = m.build_baseline_scores(folds[5], history)
        original = {k: rows.drop(columns=extras) for k, rows in folds[5].items()}
        pd.testing.assert_frame_equal(scores, m.build_baseline_scores(original, history))

    def check_version(self, version):
        frame, history, source = panel(version)
        path = self.root / "features.parquet"
        future = frame.iloc[:1].assign(reference_date=pd.Timestamp(c.TEST_START))
        pd.concat([frame, future]).to_parquet(path, index=False)
        data = m.load_development_data(path)
        self.assertEqual(len(data), 228956)
        folds = m.prepare_temporal_folds(data, version)
        validation = folds[5]
        self.assertEqual(folds[2].shape, (228956, c.N_FEATURES[version]))
        self.assertEqual([len(tr) for tr, _ in folds[10]], [125800, 155992, 186184])
        for k, (tr, va) in enumerate(folds[10], 1):
            self.assertEqual(len(va), 30192)
            self.assertLessEqual(data.iloc[tr].reference_date.max() + pd.DateOffset(months=6),
                                 data.iloc[va].reference_date.min())
            pd.testing.assert_frame_equal(data.iloc[va], validation[k])

        baseline = m.build_baseline_scores(validation, history)
        self.assertEqual(len(baseline), 362304)
        b03 = baseline.query("baseline == 'B03' and cell_id == 0")
        self.assertTrue(b03.score.eq(20).all())

        # Hand-set coefficients are a test fixture, never fitted or used in production.
        estimator = LogisticRegression(**c.LOGISTIC_REFERENCE)
        folder = c.CACHE_DIRS[version]
        folder.mkdir()
        for k, x in folds[6].items():
            key = m.training._cache_key(estimator, x, folds[7][k])
            fixture = LogisticRegression(**c.LOGISTIC_REFERENCE)
            fixture.classes_ = np.array([0, 1])
            fixture.n_features_in_ = x.shape[1]
            fixture.feature_names_in_ = np.asarray(x.columns, dtype=object)
            fixture.coef_ = np.array([x.columns == "breaks_last_12m"], dtype=float)
            fixture.intercept_ = np.array([0.0])
            prefix = "" if version == "V3" else f"legacy_{k}_"
            joblib.dump({"signature": key, "estimator": fixture}, folder / f"{prefix}{key}.joblib")

        _, labels, probabilities = m.train_model(estimator, folds, "renamed", version=version)
        _, ablation = m.run_ablation_study(estimator, "LR", {"all": folds[2].columns},
                                            folds, version=version)
        _, classes, scores = m.run_ablation_study(
            estimator, "LR", {"all": folds[2].columns}, folds,
            version=version, return_predictions=True,
        )
        for k in probabilities:
            np.testing.assert_array_equal(labels[k], classes["LR - all"][k])
            np.testing.assert_array_equal(probabilities[k], scores["LR - all"][k])
            np.testing.assert_array_equal(probabilities[k], ablation["LR - all"][k])
        with self.assertRaises(m.CacheMiss):
            m.run_randomized_search(estimator, {"C": [2.0]}, "missing", folds, version=version, n_iter=1)
        loaded = m.run_randomized_search(estimator, {"C": [estimator.C]}, "saved", folds,
                                         version=version, n_iter=1)
        predictions = m.prepare_prediction_results(validation, probabilities)
        recall = m.calculate_recall_top10(predictions, m.select_top_sectors(predictions), False)
        self.assertAlmostEqual(loaded.best_score_, m.mean_recall_top10(recall))
        _, top = m.evaluate_top_configurations(loaded, estimator, folds, "top", version=version)
        sources = m.get_top_score_sources("LR", loaded, top)
        for k in probabilities:
            np.testing.assert_array_equal(probabilities[k], sources["LR Optimized"][k])
        v, scores = m.build_evaluation_inputs(validation, baseline, {"LR": probabilities})
        with self.assertRaises(ValueError):
            m.evaluate_candidates(v, scores.iloc[1:], history, source)
        ranked, monthly, summary, annual = m.evaluate_candidates(v, scores, history, source)
        # Exercise microsecond inputs even on pandas versions defaulting to ns.
        notebook_rows = {
            fold: frame.astype({c.REFERENCE_DATE: "datetime64[us]"})
            for fold, frame in validation.items()
        }
        predictions = m.prepare_prediction_results(notebook_rows, probabilities)
        top = m.select_top_sectors(predictions)
        ap = m.calculate_average_precision(folds[9], probabilities, show_report=False)
        for fold, rows in top.items():
            selected = ranked.query("candidate == 'LR' and fold == @fold and selected")
            # Notebook helpers preserve input units. The full evaluator uses ns.
            self.assertEqual(rows[c.REFERENCE_DATE].dtype, notebook_rows[fold][c.REFERENCE_DATE].dtype)
            expected = selected.rename(columns={"score": "predicted_probability"})
            pd.testing.assert_frame_equal(
                rows.astype({c.REFERENCE_DATE: "datetime64[ns]"}),
                expected[rows.columns].reset_index(drop=True)
            )
            metrics = summary.query("candidate == 'LR' and fold == @fold")
            self.assertAlmostEqual(100 * ap[fold], metrics.average_precision_pct.item())
        standalone = m.calculate_ranking_metrics(predictions, "LR")
        pd.testing.assert_frame_equal(standalone, summary.query("candidate == 'LR'").reset_index(drop=True))
        recall = m.calculate_recall_top10(predictions, top, verbose=False)
        np.testing.assert_allclose(list(recall.values()), standalone.recall_pct / 100)
        capture = m.calculate_annual_capture(predictions, history, source, "LR")
        pd.testing.assert_frame_equal(capture, annual.loc[annual.candidate == "LR", capture.columns]
                                      .reset_index(drop=True))
        self.assertEqual(len(ranked), 452880)
        self.assertEqual(len(monthly), 180)
        self.assertTrue(monthly.selected.eq(252).all())
        lr = annual.query("candidate == 'LR'")
        self.assertEqual(lr.year.tolist(), [2021, 2022, 2023])
        self.assertEqual(lr.outside_grid.tolist(), [0, 1, 0])
        self.assertTrue(lr.observed.eq(6).all())
        self.assertTrue(lr.captured.eq(5).all())
        self.assertTrue(lr.tp.eq(3).all())
        self.assertTrue(lr.selected.eq(504).all())
        np.testing.assert_allclose(lr.capture_pct, 100 * 5 / 6)
        np.testing.assert_allclose(lr.gain_vs_best_baseline_pp, 0)
        results = m.build_performance_summary(summary, annual)
        self.assertEqual(results.loc["LR", "Captured Breaks"], 15)
        report = m.development_comparison(summary)
        self.assertAlmostEqual(report.loc["LR", "Mean (%)"], 100 * loaded.best_score_)
        self.assertEqual(report.loc["B02", "vs B02 (pp)"], 0)
        with self.assertRaises(ValueError):
            m.development_comparison(annual)
        if version == "V3":
            self.check_plots(ranked, summary, annual)

    def check_plots(self, ranked, summary, annual):
        figures = [
            m.plot_annual_capture(annual), m.plot_baseline_comparison(annual, "LR"),
            m.plot_gain_vs_baseline(annual), m.plot_annual_metrics(annual),
            m.plot_fold_metrics(summary), m.plot_tie_selection(summary),
            m.plot_precision_recall(ranked, "LR", summary),
            m.plot_cumulative_gains(ranked, "LR"), m.plot_confusion_matrices(annual, "LR"),
        ]
        for fig in figures:
            fig.canvas.draw()
            plt.close(fig)
        for index in (0, 1, 3):
            for ax in figures[index].axes:
                self.assertFalse(ax.lines)
                self.assertNotIn("Target", ax.get_title())
        for ax, row in zip(figures[7].axes, summary.query("candidate == 'LR'").itertuples()):
            self.assertAlmostEqual(ax.lines[0].get_ydata()[c.SELECTION_BUDGET] * 100, row.recall_pct)


if __name__ == "__main__":
    unittest.main()
