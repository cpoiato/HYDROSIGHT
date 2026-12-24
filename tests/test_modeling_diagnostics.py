"""Notebook diagnostics on small, deterministic fixtures only."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from hydrosight import modeling as m


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        # Two months, all scores tied. IDs 0 through 251 win each tie.
        self.frame = pd.DataFrame({
            "cell_id": np.tile(np.arange(2516), 2),
            "reference_date": pd.date_range("2021-01-01", periods=2, freq="MS").repeat(2516),
            "target_6m": 0, "predicted_probability": .3,
        })
        self.frame.loc[[0, 251, 252, 2516], "target_6m"] = 1
        self.results = {1: self.frame}
        self.top = m.select_top_sectors(self.results)

    def test_budget_and_rates(self):
        with patch("builtins.print") as report:
            self.assertEqual(m.calculate_recall_top10(self.results, self.top), {1: .75})
            report.assert_any_call("Captured positives: 3")
        self.assertAlmostEqual(m.calculate_precision_top10(self.results, self.top, False)[1], 3 / 504)
        self.assertAlmostEqual(m.calculate_f1_top10(self.results, self.top, False)[1], 6 / 508)
        self.assertEqual(m.calculate_monthly_metrics(self.results).tp.tolist(), [2, 1])
        self.assertEqual(m.tie_diagnostics(self.results).tie_pct.tolist(), [100, 100])
        np.testing.assert_allclose(m.calculate_cumulative_gains(self.frame, [0, .1, 1]), [0, .75, 1])
        self.assertEqual(m.calculate_selection_overlap(self.top, self.top), {1: 1.0})

    def test_bad_selection_and_no_positives(self):
        wrong = self.top[1].copy()
        wrong.loc[0, "cell_id"] = 252
        for invalid in [{}, {1: wrong}, {1: self.top[1].iloc[1:]}]:
            with self.assertRaises(ValueError):
                m.calculate_recall_top10(self.results, invalid)
        empty = {1: self.frame.assign(target_6m=0)}
        self.assertTrue(np.isnan(m.calculate_recall_top10(empty, m.select_top_sectors(empty), False)[1]))
        with self.assertRaises(ValueError):
            m.calculate_cumulative_gains(self.frame, [1.1])

    def test_classification_and_plots(self):
        target = {1: np.array([1, 1, 0, 0])}
        pred = {1: np.array([1, 0, 0, 0])}
        prob = {1: np.array([.9, .3, .2, .1])}
        summary = m.summarize_model_metrics(target, pred, prob, {1: .75})
        self.assertEqual(summary["Recall"], .5)
        self.assertEqual(summary["Recall@Top10%"], .75)
        self.assertEqual(m.probability_diagnostics(target, prob).unique.item(), 4)
        frame = self.frame.assign(breaks_last_12m=0)
        self.assertEqual(m.history_diagnostics({1: frame}).positives_without_history.item(), 4)
        for fig in [m.plot_classification_matrices(target, pred),
                    m.plot_precision_recall(self.results, "RF"),
                    m.plot_cumulative_gains(self.results, "RF")]:
            fig.canvas.draw()
            plt.close(fig)
        x = pd.DataFrame({"a": target[1], "b": 0})
        tree = DecisionTreeClassifier(random_state=42).fit(x, target[1])
        importance = m.calculate_permutation_importance({1: tree}, {1: x}, target)
        self.assertEqual(importance.iloc[-1].feature, "a")

    def test_event_loaders(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.csv"
            path.write_text("cell_id,month,break_count\n1,2021-01-01,2\n1,2024-01-01,1\n")
            self.assertEqual(m.load_break_history(path).break_count.tolist(), [2])
            path = Path(folder) / "events.jsonl"
            path.write_text('{"break_date":"2023-12-31"}\n{"break_date":"2024-01-01"}\n')
            self.assertEqual(m.load_source_dates(path).tolist(), [pd.Timestamp("2023-12-31")])
