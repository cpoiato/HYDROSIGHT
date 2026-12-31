"""Six-rule operational regression tests using synthetic data only."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hydrosight.modeling import baselines, config, data_preparation as data, evaluation

SECTOR, DATE, TARGET = config.SECTOR_ID, config.REFERENCE_DATE, config.TARGET


def fixture():
    calendar = data.OperationalCalendar(
        first_reference=pd.Timestamp("2016-01-01"),
        last_valid_reference=pd.Timestamp("2026-02-01"),
        observation_end_month=pd.Timestamp("2026-07-01"),
        last_observed_month=pd.Timestamp("2026-08-01"),
        source_snapshot_utc="20261024T153107Z",
        coverage_status="provisional",
        cutoff_policy="min(snapshot_month_minus_one, last_observed_month_minus_one)",
        horizon_months=6, sector_count=11,
    )
    rows = pd.MultiIndex.from_product(
        [calendar.months, range(11)], names=[DATE, SECTOR],
    ).to_frame(index=False)
    history = pd.DataFrame([
        (sector, pd.Timestamp(year, month, 1), count)
        for year in range(2016, 2027)
        for sector, month, count in [(0, 1, 2), (1, 7, 1), (2, 3, 1)]
    ], columns=[SECTOR, "month", "break_count"])
    history = history.loc[history.month.le(calendar.observation_end_month)].copy()
    # Exact targets from the synthetic event history, independent of the ranking.
    rows[TARGET] = [
        int(((history[SECTOR] == cell) & history.month.between(
            date, date + pd.DateOffset(months=6), inclusive="left")).any())
        for date, cell in rows.itertuples(index=False, name=None)
    ]
    for column in (*config.NOTEBOOK13_BASE_FEATURES, *config.SPATIAL_FEATURES):
        rows[column] = 0
    for n in (12, 60):
        rows[f"breaks_last_{n}m"] = [
            int(history.loc[(history[SECTOR] == cell) & history.month.between(
                date - pd.DateOffset(months=n), date, inclusive="left"), "break_count"].sum())
            for date, cell in rows[[DATE, SECTOR]].itertuples(index=False, name=None)
        ]
    rows[config.NOTEBOOK13_DIAMETER] = 100.0
    return calendar, data.prepare_operational_folds(rows, calendar)[5], history


class TestOperationalBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar, cls.validation, cls.history = fixture()

    def test_decay_boundaries_future_events_and_no_history(self):
        reference = pd.Timestamp("2025-01-01")
        events = [(0, reference - pd.DateOffset(months=lag), count)
                  for lag, count in [(1, 2), (13, 4), (60, 3), (61, 999), (0, 999), (-1, 999)]]
        history = pd.DataFrame(events, columns=[SECTOR, "month", "break_count"])
        rows = pd.DataFrame({SECTOR: range(11), DATE: reference, TARGET: 0})
        scores = baselines.build_operational_baseline_scores({1: rows}, history, self.calendar)
        table = scores.pivot(index=SECTOR, columns="baseline", values="score")
        self.assertAlmostEqual(table.loc[0, "B05"], 2 + 4 * 48 / 60 + 3 / 60)
        self.assertAlmostEqual(table.loc[0, "B06"], 2 + 4 / 2 + 3 * 2**(-59 / 12))
        self.assertEqual(table.loc[0, "B03"], 9)
        self.assertEqual(table.loc[0, "B04"], 1)
        self.assertTrue(table.loc[1:].eq(0).all().all())
        flipped = baselines.build_operational_baseline_scores(
            {1: rows.assign(**{TARGET: 1})}, history, self.calendar)
        pd.testing.assert_series_equal(scores.score, flipped.score, check_exact=True)

    def test_linear_decay_preserves_cutoff_tie(self):
        reference = pd.Timestamp("2021-01-01")
        events = [(sector, reference - pd.DateOffset(months=lag), 1)
                  for sector, lag in [(0, 5), (1, 60), (1, 45), (1, 22)]]
        history = pd.DataFrame(events, columns=[SECTOR, "month", "break_count"])
        rows = pd.DataFrame({SECTOR: range(11), DATE: reference, TARGET: 0})
        scores = baselines.build_operational_baseline_scores({1: rows}, history, self.calendar)
        linear = scores.loc[scores.baseline.eq("B05")].set_index(SECTOR).score
        self.assertEqual(linear[0], 56 / 60)
        self.assertEqual(linear[1], linear[0])

    def test_historical_four_rules_preserve_values(self):
        with patch.object(config, "EXPECTED_SECTORS", 11):
            historical = baselines.build_baseline_scores(self.validation, self.history)
        operational = baselines.build_operational_baseline_scores(
            self.validation, self.history, self.calendar)
        self.assertEqual(tuple(config.BASELINE_IDS), ("B01", "B02", "B03", "B04"))
        pd.testing.assert_frame_equal(historical.reset_index(drop=True),
            operational.loc[operational.baseline.isin(config.BASELINE_IDS)].reset_index(drop=True),
            check_exact=True)

    def test_full_comparison_and_reproducibility(self):
        inputs = {k: v.copy(deep=True) for k, v in self.validation.items()}
        history = self.history.copy(deep=True)
        # Operational ranking must not depend on the historical sector count/budget.
        with patch.multiple(config, EXPECTED_SECTORS=1, SELECTION_BUDGET=1,
                            DEVELOPMENT_END="1900-01-01"):
            ranked, monthly, folds, summary = evaluation.evaluate_operational_baselines(
                inputs, history, self.calendar, n_bootstrap=100)
        self.assertEqual(len(ranked), 6 * 36 * 11)
        self.assertEqual(len(monthly), 216)
        self.assertEqual(len(folds), 18)
        self.assertEqual(len(summary), 6)
        self.assertTrue(monthly.selected.eq(2).all())
        self.assertTrue(folds.selected.eq(24).all())
        self.assertTrue(monthly.groupby(DATE).candidate.nunique().eq(6).all())
        np.testing.assert_allclose(
            summary.set_index("candidate").mean_recall_pct.sort_index(),
            folds.groupby("candidate").recall_pct.mean(), rtol=0, atol=1e-12)
        self.assertTrue(folds.recall_ci_low_pct.between(0, 100).all())
        self.assertTrue(folds.recall_ci_high_pct.ge(folds.recall_ci_low_pct).all())
        self.assertTrue(folds.bootstrap_valid.between(1, 100).all())
        self.assertEqual(summary.iloc[0].gain_vs_best_baseline_pp, 0)
        self.assertEqual(summary.iloc[0].gain_ci_low_pp, 0)
        self.assertEqual(summary.iloc[0].gain_ci_high_pp, 0)
        for _, group in ranked.groupby(["candidate", DATE]):
            expected = group.sort_values(["score", SECTOR], ascending=[False, True]).head(2)
            self.assertEqual(group.loc[group.selected, SECTOR].tolist(), expected[SECTOR].tolist())
        shuffled = {k: v.sample(frac=1, random_state=123) for k, v in inputs.items()}
        _, _, other_folds, other_summary = evaluation.evaluate_operational_baselines(
            shuffled, history, self.calendar, n_bootstrap=100)
        pd.testing.assert_frame_equal(folds, other_folds, check_exact=True)
        pd.testing.assert_frame_equal(summary, other_summary, check_exact=True)
        for k in inputs:
            pd.testing.assert_frame_equal(inputs[k], self.validation[k], check_exact=True)
        pd.testing.assert_frame_equal(history, self.history, check_exact=True)

    def test_paired_bootstrap_matches_explicit_cluster_resampling(self):
        # Different targets and selections by fold. Shared draws are essential.
        records = []
        for rule in ("A", "B"):
            for fold in (1, 2, 3):
                for cell in range(4):
                    for month in range(2):
                        records.append({"candidate": rule, "fold": fold, SECTOR: cell,
                            TARGET: int(cell != fold or month == 1),
                            "selected": cell == (fold - 1 if rule == "A" else fold)})
        ranked = pd.DataFrame(records)
        def recalls(frame):
            tp = frame.assign(hit=frame.selected & frame[TARGET].eq(1)).groupby(
                ["candidate", "fold"]).hit.sum()
            total = frame.groupby(["candidate", "fold"])[TARGET].sum()
            return 100 * tp / total.replace(0, np.nan)
        points = recalls(ranked).rename("recall_pct").reset_index()
        folds, summary = evaluation._sector_bootstrap(ranked, points, n_bootstrap=50, seed=7)
        rng = np.random.default_rng(7)
        draws = []
        for counts in rng.multinomial(4, [0.25] * 4, size=50):
            sample = pd.concat([ranked.loc[ranked[SECTOR].eq(cell)]
                                for cell in np.repeat(np.arange(4), counts)])
            draws.append(recalls(sample))
        values = pd.DataFrame(draws)
        for row in folds.itertuples():
            low, high = np.percentile(values[(row.candidate, row.fold)].dropna(), [2.5, 97.5])
            np.testing.assert_allclose([row.recall_ci_low_pct, row.recall_ci_high_pct], [low, high])
        means = {rule: values[rule].mean(axis=1, skipna=False) for rule in ("A", "B")}
        best = summary.iloc[0].candidate
        for row in summary.itertuples():
            expected = np.percentile(means[row.candidate].dropna(), [2.5, 97.5])
            np.testing.assert_allclose([row.recall_ci_low_pct, row.recall_ci_high_pct], expected)
            expected = np.percentile((means[row.candidate] - means[best]).dropna(), [2.5, 97.5])
            np.testing.assert_allclose([row.gain_ci_low_pp, row.gain_ci_high_pp], expected)

    def test_reject_missing_or_wrong_fold_and_invalid_population(self):
        for invalid in (
            {1: self.validation[1], 2: self.validation[2]},
            {1: self.validation[2], 2: self.validation[1], 3: self.validation[3]},
            {**self.validation, 1: self.validation[1].iloc[1:]},
        ):
            with self.subTest(case=list(invalid)), self.assertRaises(ValueError):
                evaluation.evaluate_operational_baselines(
                    invalid, self.history, self.calendar, n_bootstrap=10)

    def test_reject_multiple_times_in_the_same_sector_month(self):
        extra = self.history.iloc[:1].copy()
        extra["month"] += pd.Timedelta(hours=12)
        history = pd.concat([self.history, extra], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Invalid monthly break counts"):
            baselines.build_operational_baseline_scores(self.validation, history, self.calendar)

    def test_undefined_fold_rejected(self):
        invalid = {**self.validation, 1: self.validation[1].assign(**{TARGET: 0})}
        with self.assertRaisesRegex(ValueError, "no positives"):
            evaluation.evaluate_operational_baselines(invalid, self.history, self.calendar, n_bootstrap=10)


if __name__ == "__main__":
    unittest.main()
