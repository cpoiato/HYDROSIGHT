"""Operational comparison regression tests; never fit a real estimator."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from hydrosight.modeling import baselines, config, data_preparation as data, evaluation, training
from test_modeling_operational_baselines import fixture
from test_modeling_operational_calendar import panel_and_report

PRIMARY, REFERENCE = config.FINAL_PRIMARY, config.FINAL_REFERENCE
SECTOR, DATE, TARGET = config.SECTOR_ID, config.REFERENCE_DATE, config.TARGET


class TestOperationalComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar, cls.validation, cls.history = fixture()
        cls.panel, report = panel_and_report()
        # Make row alignment observable without a real estimator.
        cls.panel["breaks_last_1m"] = cls.panel[SECTOR].astype(float)
        cls.panel[TARGET] = cls.panel[SECTOR].eq(10).astype("int8")
        cls.calendar_panel = data.build_operational_calendar(cls.panel, report)

    def test_factory_reuses_frozen_parameters_and_runtime_device(self):
        xgb = Mock()
        rf = Mock()
        with patch.dict(sys.modules, {"xgboost": SimpleNamespace(XGBClassifier=xgb)}):
            with patch.object(training, "RandomForestClassifier", rf):
                self.assertIs(training.build_final_estimator(PRIMARY, device="cpu"),
                              xgb.return_value)
                self.assertIs(training.build_final_estimator(PRIMARY, device="cuda"),
                              xgb.return_value)
                self.assertIs(training.build_final_estimator(REFERENCE), rf.return_value)
        self.assertEqual(xgb.call_count, 2)
        for call, device in zip(xgb.call_args_list, ("cpu", "cuda")):
            self.assertEqual(call.kwargs, config.final_candidate_parameters(PRIMARY, device))
        rf.assert_called_once_with(**config.final_candidate_parameters(REFERENCE))
        with self.assertRaises(ValueError):
            training.build_final_estimator("Unknown")
        with self.assertRaises(ValueError):
            training.build_final_estimator(REFERENCE, device="invalid")

    def test_train_six_fresh_folds_without_cache_or_tuning(self):
        panel = self.panel.copy(deep=True)
        history = self.history.copy(deep=True)
        expected = data.prepare_operational_folds(panel, self.calendar_panel)
        templates = {PRIMARY: object(), REFERENCE: object()}
        seen = []

        def fake_fit(estimator, x, y, label):
            name, fold = label.rsplit("_fold_", 1)
            fold = int(fold)
            seen.append((name, fold))
            self.assertIs(estimator, templates[name])
            columns = list(config.final_candidate_features(name))
            self.assertEqual(len(columns), 20 if name == PRIMARY else 21)
            self.assertEqual(list(x.columns), columns)
            self.assertTrue(set(config.EXCLUDED_COLUMNS).isdisjoint(x.columns))
            pd.testing.assert_frame_equal(x, expected[6][fold][columns], check_exact=True)
            pd.testing.assert_series_equal(y, expected[7][fold], check_exact=True)
            train_end = expected[4][fold][DATE].max()
            val_start = expected[5][fold][DATE].min()
            self.assertLessEqual(train_end + pd.DateOffset(months=6), val_start)

            def predict_proba(validation):
                pd.testing.assert_frame_equal(validation, expected[8][fold][columns],
                                              check_exact=True)
                risk = validation["breaks_last_1m"].to_numpy() / 10
                if name == REFERENCE:
                    risk = 1 - risk
                # Reversed classes prove that the positive column is looked up.
                return np.column_stack((risk, 1 - risk))

            return SimpleNamespace(classes_=np.array([1, 0]), predict_proba=predict_proba)

        with patch.object(training, "build_final_estimator", side_effect=lambda name, **_: templates[name]), \
                patch.object(training, "fit_estimator", side_effect=fake_fit) as fit, \
                patch.object(training, "fit_or_load", side_effect=AssertionError("Cache forbidden")), \
                patch.object(training, "_cache_key", side_effect=AssertionError("Cache forbidden")), \
                patch.object(training, "_save", side_effect=AssertionError("Cache forbidden")), \
                patch.object(training, "run_randomized_search", side_effect=AssertionError("Tuning forbidden")):
            ranked, monthly, folds, summary = training.compare_operational_candidates(
                panel, history, self.calendar_panel, n_bootstrap=100)
        self.assertEqual(fit.call_count, 6)
        self.assertEqual(seen, [(name, fold) for name in (PRIMARY, REFERENCE) for fold in (1, 2, 3)])
        self.assertEqual(len(ranked), 8 * 36 * 11)
        self.assertEqual(len(monthly), 288)
        self.assertEqual(len(folds), 24)
        self.assertEqual(len(summary), 8)
        self.assertTrue(monthly.selected.eq(2).all())
        self.assertTrue(folds.selected.eq(24).all())
        self.assertEqual(summary.set_index("candidate").loc[PRIMARY, "mean_recall_pct"], 100)
        self.assertEqual(summary.set_index("candidate").loc[REFERENCE, "mean_recall_pct"], 0)
        pd.testing.assert_frame_equal(panel, self.panel, check_exact=True)
        pd.testing.assert_frame_equal(history, self.history, check_exact=True)

    def test_six_baselines_unchanged_and_best_reference_excludes_models(self):
        # The oracle below is deliberately synthetic and used only to stress the
        # metric implementation. It is never supplied to a real model or pipeline.
        probabilities = {
            PRIMARY: {fold: frame[TARGET].to_numpy(dtype=float)
                      for fold, frame in self.validation.items()},
            REFERENCE: {fold: np.zeros(len(frame)) for fold, frame in self.validation.items()},
        }
        baseline = evaluation.evaluate_operational_baselines(
            self.validation, self.history, self.calendar, n_bootstrap=100)
        combined = evaluation.evaluate_operational_candidates(
            self.validation, self.history, self.calendar, probabilities, n_bootstrap=100)
        rules = set(baselines.COMPARISON_RULES)
        for before, after in zip(baseline, combined):
            pd.testing.assert_frame_equal(
                before.reset_index(drop=True),
                after.loc[after.candidate.isin(rules)].reset_index(drop=True),
                check_exact=True,
            )
        reference = baseline[3].iloc[0]["candidate"]
        summary = combined[3].set_index("candidate")
        self.assertTrue(summary.best_baseline.eq(reference).all())
        self.assertEqual(combined[3].iloc[0]["candidate"], PRIMARY)
        self.assertGreater(summary.loc[PRIMARY, "gain_vs_best_baseline_pp"], 0)
        self.assertAlmostEqual(summary.loc[PRIMARY, "gain_vs_best_baseline_pp"],
            summary.loc[PRIMARY, "mean_recall_pct"] - summary.loc[reference, "mean_recall_pct"])
        self.assertEqual(summary.loc[reference, "gain_ci_low_pp"], 0)
        self.assertEqual(summary.loc[reference, "gain_ci_high_pp"], 0)

    def test_identical_baseline_ranking_has_zero_paired_gain(self):
        scores = baselines.build_operational_baseline_scores(
            self.validation, self.history, self.calendar)
        _, _, _, original = evaluation.evaluate_operational_baselines(
            self.validation, self.history, self.calendar, n_bootstrap=100)
        best = original.iloc[0]["candidate"]
        sources = {}
        for fold, frame in self.validation.items():
            subset = scores.loc[scores.baseline.eq(best) & scores.fold.eq(fold)]
            values = frame[list(config.ROW_KEY)].merge(
                subset[[*config.ROW_KEY, "score"]], on=list(config.ROW_KEY),
                validate="one_to_one")["score"].to_numpy()
            sources[fold] = values / max(1, values.max())
        _, _, _, summary = evaluation.evaluate_operational_candidates(
            self.validation, self.history, self.calendar,
            {PRIMARY: sources, REFERENCE: sources}, n_bootstrap=100)
        for name in (PRIMARY, REFERENCE):
            row = summary.set_index("candidate").loc[name]
            self.assertEqual(row.gain_vs_best_baseline_pp, 0)
            self.assertEqual(row.gain_ci_low_pp, 0)
            self.assertEqual(row.gain_ci_high_pp, 0)

    def test_reject_incomplete_or_invalid_model_probabilities(self):
        scores = {fold: np.zeros(len(frame)) for fold, frame in self.validation.items()}
        for invalid in (
            {PRIMARY: scores},
            {PRIMARY: scores, REFERENCE: scores, "extra": scores},
            {PRIMARY: scores, REFERENCE: {1: scores[1]}},
            {PRIMARY: {**scores, 1: scores[1][:-1]}, REFERENCE: scores},
            {PRIMARY: {**scores, 1: scores[1] + 1.1}, REFERENCE: scores},
            {PRIMARY: {**scores, 1: scores[1] + np.nan}, REFERENCE: scores},
        ):
            with self.subTest(), self.assertRaises(ValueError):
                evaluation.evaluate_operational_candidates(
                    self.validation, self.history, self.calendar, invalid, n_bootstrap=10)

    def test_single_class_training_is_rejected_before_fit(self):
        with patch.object(training, "build_final_estimator") as build, \
                patch.object(training, "fit_estimator") as fit:
            with self.assertRaisesRegex(ValueError, "both binary classes"):
                training.compare_operational_candidates(
                    self.panel.assign(**{TARGET: 0}), self.history, self.calendar_panel)
        build.assert_not_called()
        fit.assert_not_called()

    def test_invalid_estimator_outputs_are_rejected(self):
        for classes, vector in (([0, 2], [0.5, 0.5]), ([0, 1], [1.1, -0.1]),
                                ([0, 1], [0.5]), ([0, 1], [np.nan, 0.5])):
            with self.subTest(classes=classes, vector=vector):
                fake = SimpleNamespace(classes_=classes,
                    predict_proba=lambda x: np.tile(vector, (len(x), 1)))
                with patch.object(training, "build_final_estimator"), \
                        patch.object(training, "fit_estimator", return_value=fake):
                    with self.assertRaisesRegex(ValueError, "binary model classes|invalid predicted probabilities"):
                        training.compare_operational_candidates(
                            self.panel, self.history, self.calendar_panel, n_bootstrap=10)


if __name__ == "__main__":
    unittest.main()
