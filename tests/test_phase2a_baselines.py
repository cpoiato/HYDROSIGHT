"""Offline regression tests of the exact evaluator cell used in Notebook 11."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import unittest

NOTEBOOK = Path(__file__).resolve().parents[1] / "src/hydrosight/eda/notebooks/11_statistical_baseline_benchmark.ipynb"

def evaluator():
    notebook = json.loads(NOTEBOOK.read_text())
    cells = [c for c in notebook["cells"] if "phase2a-evaluator" in c["metadata"].get("tags", [])]
    assert len(cells) == 1
    context = {}
    exec(compile("".join(cells[0]["source"]), str(NOTEBOOK), "exec"), context)
    return context


def history(*records):
    data = pd.DataFrame(records, columns=["cell_id", "month", "break_count"])
    data["month"] = pd.to_datetime(data.month)
    return data


def rows(ref, labels=(1, 0, 0, 1)):
    return pd.DataFrame({"cell_id": ["A", "B", "C", "D"], "reference_date": pd.Timestamp(ref),
                         "target_6m": labels, "breaks_last_12m": [1, 0, 0, 0],
                         "breaks_last_60m": [1, 0, 0, 0]})


def check_recency_strict_cutoffs_and_expanding_history(evaluator):
    h = history(("A", "2022-12-01", 1), ("A", "2023-01-01", 8),
                ("B", "2011-01-01", 2), ("C", "2010-12-01", 1),
                ("D", "2023-02-01", 4))
    score = evaluator["baseline_scores"](rows("2023-01-01"), h, pd.Timestamp("2023-01-01"))
    pivot = score.pivot(index="cell_id", columns="candidate", values="score")
    assert pivot.B01.tolist() == [1, 0, 0, 0]
    assert pivot.B02.tolist() == [1, 0, 0, 0]
    assert pivot.B03.tolist() == [1, 0, 0, 0]
    assert pivot.B04.tolist() == [1, 1/144, 0, 0]
    changed = h.copy()
    changed.loc[changed.month.ge("2023-01-01"), "break_count"] *= 100
    pd.testing.assert_frame_equal(score, evaluator["baseline_scores"](
        rows("2023-01-01"), changed, pd.Timestamp("2023-01-01")))


def check_tie_order_and_ambiguous_slots(evaluator):
    r = rows("2023-01-01").iloc[::-1]
    scores = r[["cell_id", "reference_date"]].assign(candidate="test", score=0.)
    rank, ties = evaluator["rank_reference"](scores, r, 2)
    assert rank.loc[rank.selected, "cell_id"].tolist() == ["A", "B"]
    assert ties == 2
    scores["score"] = scores.cell_id.map({"A": 2., "B": 1., "C": 1., "D": 0.})
    rank, ties = evaluator["rank_reference"](scores, r, 2)
    assert ties == 1
    assert rank.loc[rank.selected, "cell_id"].tolist() == ["A", "B"]
    scores["score"] = scores.cell_id.map({"A": 2., "B": 2., "C": 1., "D": 0.})
    assert evaluator["rank_reference"](scores, r, 2)[1] == 0


def check_invalid_score_contract(evaluator, bad):
    r = rows("2023-01-01")
    scores = r[["cell_id", "reference_date"]].assign(candidate="test", score=0.)
    if bad == "duplicate":
        scores.loc[1, "cell_id"] = "A"
    elif bad == "unknown":
        scores.loc[1, "cell_id"] = "Z"
    elif bad == "missing":
        scores = scores.iloc[:-1]
    else:
        scores.loc[1, "score"] = np.inf
    with unittest.TestCase().assertRaises(ValueError):
        evaluator["rank_reference"](scores, r, 2)


def check_semester_capture_multiple_events_and_excluded_sectors(evaluator):
    h = history(("A", "2023-01-01", 3), ("D", "2023-06-01", 1),
                ("X", "2023-06-01", 2), ("B", "2023-07-01", 5),
                ("X", "2023-12-01", 1), ("A", "2024-01-01", 90))
    r1, r2 = rows("2023-01-01"), rows("2023-07-01", (0, 1, 0, 0))
    result = []
    for r, source_total in [(r1, 7), (r2, 8)]:
        scores = r[["cell_id", "reference_date"]].assign(candidate="test", score=0.)
        _, metrics = evaluator["evaluate_reference"](scores, r, h, 2, source_total)
        result.append(metrics)
    assert result[0]["captured"] == 3 and result[0]["observed"] == 6
    assert result[1]["captured"] == 5 and result[1]["observed"] == 6
    assert np.isclose(result[0]["coverage"], 4/6)
    annual = evaluator["annual_metrics"](pd.DataFrame(result), h).iloc[0]
    assert annual.captured == 8 and annual.observed == 12 and annual.outside_grid == 3
    assert np.isclose(annual.capture, 8/12)
    assert np.isclose(annual.precision, 2/4)
    assert np.isclose(annual.recall, 2/3)
    assert np.isclose(annual.f1, 4/7)
    with unittest.TestCase().assertRaisesRegex(ValueError, "exactly two"):
        evaluator["annual_metrics"](pd.DataFrame(result[:1]), h)


def check_zero_denominator_and_unreconciled_source(evaluator):
    r = rows("2023-01-01", (0, 0, 0, 0))
    scores = r[["cell_id", "reference_date"]].assign(candidate="test", score=0.)
    h = history(("A", "2022-01-01", 1))
    _, metrics = evaluator["evaluate_reference"](scores, r, h, 2, 0)
    assert np.isnan(metrics["capture"]) and np.isnan(metrics["coverage"])
    assert np.isnan(metrics["recall"]) and np.isnan(metrics["average_precision"])
    with unittest.TestCase().assertRaisesRegex(ValueError, "Unreconciled"):
        evaluator["evaluate_reference"](scores, r, h, 2, -1)


def check_approved_folds_and_purge(evaluator):
    folds = evaluator["validation_folds"](pd.date_range("2016-01-01", "2023-07-01", freq="MS"))
    assert [len(train) for _, train, _ in folds] == [50, 62, 74]
    assert all(len(val) == 12 for _, _, val in folds)
    assert all(evaluator["horizon_end"](train[-1]) <= val[0] for _, train, val in folds)
    with unittest.TestCase().assertRaises(ValueError):
        evaluator["validation_folds"](pd.date_range("2016-01-01", "2023-08-01", freq="MS"))


def check_history_validation(evaluator):
    with unittest.TestCase().assertRaisesRegex(ValueError, "Duplicate"):
        evaluator["validate_history"](history(("A", "2022-01-01", 1), ("A", "2022-01-01", 2)))
    with unittest.TestCase().assertRaisesRegex(ValueError, "Invalid observed"):
        evaluator["validate_history"](history(("A", "2022-01-01", -1)))
    with unittest.TestCase().assertRaisesRegex(ValueError, "outside"):
        evaluator["validate_history"](history(("A", "2024-01-01", 1)))


def check_notebook_code_is_valid_and_unexecuted():
    notebook = json.loads(NOTEBOOK.read_text())
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), str(NOTEBOOK), "exec")
            assert c["execution_count"] is None and c["outputs"] == []

class Phase2ABaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = evaluator()

    def test_recency(self):
        check_recency_strict_cutoffs_and_expanding_history(self.e)

    def test_tie_order(self):
        check_tie_order_and_ambiguous_slots(self.e)

    def test_invalid_scores(self):
        for bad in ("duplicate", "unknown", "missing", "infinite"):
            with self.subTest(bad=bad):
                check_invalid_score_contract(self.e, bad)

    def test_annual_capture(self):
        check_semester_capture_multiple_events_and_excluded_sectors(self.e)

    def test_zero_denominators(self):
        check_zero_denominator_and_unreconciled_source(self.e)

    def test_folds(self):
        check_approved_folds_and_purge(self.e)

    def test_history(self):
        check_history_validation(self.e)

    def test_canonical_feature_and_label_reconciliation(self):
        # Small fixture, used only in this automated test.
        context = dict(self.e)
        context["SECTORS"] = 2
        from types import FunctionType
        validate = FunctionType(self.e["validate_features"].__code__, context)
        dates = pd.date_range("2016-01-01", "2023-07-01", freq="MS")
        fixture = pd.MultiIndex.from_product([["A", "B"], dates],
                     names=["cell_id", "reference_date"]).to_frame(index=False)
        fixture["breaks_last_12m"] = 0
        fixture["breaks_last_60m"] = 0
        fixture["target_6m"] = 0
        # One recorded event in January 2023; relevant prior and future windows are disjoint.
        a = fixture.cell_id.eq("A")
        fixture.loc[a & fixture.reference_date.gt("2023-01-01"), ["breaks_last_12m", "breaks_last_60m"]] = 2
        fixture.loc[a & fixture.reference_date.between("2022-08-01", "2023-01-01"), "target_6m"] = 1
        h = history(("A", "2023-01-01", 2))
        population = pd.Index(["A", "B"], name="cell_id")
        validate(fixture, h, population)
        corrupted = fixture.copy()
        corrupted.loc[a & corrupted.reference_date.eq("2023-01-01"), "breaks_last_12m"] = 2
        with self.assertRaisesRegex(ValueError, "predictor mismatch"):
            validate(corrupted, h, population)

    def test_notebook(self):
        check_notebook_code_is_valid_and_unexecuted()
