"""Selection policy regression tests. No estimator is fitted."""

from dataclasses import replace
import unittest

import pandas as pd

from hydrosight.modeling import baselines, config, evaluation
from test_modeling_operational_calendar import panel_and_report
from hydrosight.modeling.data_preparation import build_operational_calendar

XGB, RF = config.FINAL_PRIMARY, config.FINAL_REFERENCE


def evidence(calendar, *, xgb=(42, 42, 42), rf=(41, 41, 41),
             baseline=39, xgb_ci=1, rf_ci=0.5):
    scores = {name: (baseline - i,) * 3 for i, name in enumerate(baselines.COMPARISON_RULES)}
    scores.update({XGB: xgb, RF: rf})
    folds = pd.DataFrame([
        {"candidate": name, "fold": fold, "recall_pct": score,
         "selected": calendar.selection_budget * calendar.cv_params["test_size"],
         "bootstrap_valid": 2000}
        for name, values in scores.items() for fold, score in enumerate(values, 1)
    ])
    summary = folds.groupby("candidate", as_index=False).recall_pct.mean().rename(
        columns={"recall_pct": "mean_recall_pct"})
    summary["gain_vs_best_baseline_pp"] = summary.mean_recall_pct - baseline
    summary["best_baseline"] = "B01"
    summary["recall_ci_low_pct"] = summary.mean_recall_pct - 4
    summary["recall_ci_high_pct"] = summary.mean_recall_pct + 4
    summary["gain_ci_low_pp"] = summary.gain_vs_best_baseline_pp - 2
    summary["gain_ci_high_pp"] = summary.gain_vs_best_baseline_pp + 2
    summary.loc[summary.candidate.eq(XGB), "gain_ci_low_pp"] = xgb_ci
    summary.loc[summary.candidate.eq(RF), "gain_ci_low_pp"] = rf_ci
    summary.loc[summary.candidate.eq("B01"), ["gain_ci_low_pp", "gain_ci_high_pp"]] = 0
    summary["bootstrap_valid"] = 2000
    return summary, folds


class TestCandidateSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provisional = build_operational_calendar(*panel_and_report())
        cls.confirmed = replace(cls.provisional, coverage_status="confirmed")

    def select(self, calendar=None, **kwargs):
        calendar = calendar or self.confirmed
        summary, folds = evidence(calendar, **kwargs)
        return evaluation.select_operational_candidate(summary, folds, calendar)

    def test_all_gates_can_pass_without_approval(self):
        result = self.select()
        self.assertEqual(result["eligible_candidate"], XGB)
        self.assertEqual(result["best_observed_candidate"], XGB)
        self.assertEqual(result["best_baseline"], "B01")
        self.assertFalse(result["production_approved"])
        self.assertTrue(all(result["candidates"][XGB]["checks"].values()))

    def test_five_independent_gates(self):
        cases = [
            ("mean_recall", self.confirmed, {"xgb": (39, 39, 39), "baseline": 38}),
            ("positive_gain", self.confirmed, {"baseline": 42}),
            ("fold_stability", self.confirmed, {"xgb": (39, 44, 44)}),
            ("positive_gain_ci", self.confirmed, {"xgb_ci": 0}),
            ("confirmed_coverage", self.provisional, {}),
        ]
        for gate, calendar, kwargs in cases:
            with self.subTest(gate=gate):
                result = self.select(calendar, **kwargs)
                self.assertFalse(result["candidates"][XGB]["checks"][gate])
                self.assertFalse(result["candidates"][XGB]["eligible"])

    def test_threshold_inclusive_and_gain_strict(self):
        result = self.select(xgb=(40, 40, 40), rf=(39, 39, 39), xgb_ci=0.01)
        self.assertEqual(result["eligible_candidate"], XGB)
        self.assertTrue(result["candidates"][XGB]["checks"]["fold_stability"])
        result = self.select(xgb=(40, 40, 40), baseline=40)
        self.assertFalse(result["candidates"][XGB]["checks"]["positive_gain"])

    def test_best_observed_not_necessarily_eligible(self):
        result = self.select(xgb=(39, 46, 46))
        self.assertEqual(result["best_observed_ml"], XGB)
        self.assertEqual(result["eligible_candidate"], RF)
        result = self.select(xgb=(42, 42, 42), rf=(42, 42, 42))
        self.assertEqual(result["eligible_candidate"], RF)

    def test_observed_operational_pattern_blocks_both(self):
        result = self.select(self.provisional, xgb=(36.4496, 40.2323, 41.4804),
                             rf=(41.5966, 40.4435, 42.1788), baseline=40.2507,
                             xgb_ci=-5.2454, rf_ci=-3.0631)
        self.assertEqual(result["best_observed_ml"], RF)
        self.assertIsNone(result["eligible_candidate"])
        self.assertEqual(result["candidates"][RF]["failed_checks"],
                         ["positive_gain_ci", "confirmed_coverage"])
        self.assertEqual(len(result["candidates"][XGB]["failed_checks"]), 5)

    def test_invalid_evidence_fails_closed(self):
        summary, folds = evidence(self.confirmed)
        for a, b in [
            (summary.iloc[:-1], folds),
            (summary, folds.iloc[:-1]),
            (summary.assign(best_baseline=XGB), folds),
            (summary.assign(gain_vs_best_baseline_pp=0), folds),
            (summary.assign(gain_ci_low_pp=100), folds),
            (summary, folds.assign(selected=0)),
            (summary.assign(bootstrap_valid=0), folds),
        ]:
            with self.subTest():
                with self.assertRaises(ValueError):
                    evaluation.select_operational_candidate(a, b, self.confirmed)
