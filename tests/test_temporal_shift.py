"""Regression tests for the retrospective study, independent of cached predictions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import diagnose_temporal_shift as fit
    import summarize_temporal_shift as report
finally:
    sys.path.pop(0)


def test_inner_labels_mature_before_every_outer_start():
    dates = fit.windows("2026-02-01")
    assert dates[0] == pd.Timestamp("2023-03-01")
    for start in dates:
        early, late = fit.inner_dates(start)
        assert fit.year_end(early) + pd.DateOffset(months=1) == late
        assert fit.year_end(late) + pd.DateOffset(months=fit.c.FORECAST_HORIZON) == start


def test_decomposition_recovers_unweighted_recall_with_unequal_fold_sizes():
    rows = pd.DataFrame({"fold": [1, 1, 2, 3, 3, 3, 3], fit.TARGET: [1] * 6 + [0],
                         "selected": [0, 1, 1, 1, 1, 0, 1],
                         "breaks_last_60m": [0, 1, 2, 4, 5, 3, 0]})
    result = report.decompose(rows.assign(group=report.segment(rows)))
    assert result.share.sum() == pytest.approx(100)
    assert result.captured.sum() == pytest.approx(100 * (0.5 + 1 + 2 / 3) / 3)
    assert result.loc["0", "captured"] == 0


def test_matched_draws_preserve_identical_results():
    counts = (np.array([[1, 2], [2, 3]]), np.array([[0, 1], [2, 2]]))
    draws = report.intervals({"before": counts, "after": counts}, draws=201)
    np.testing.assert_array_equal(draws["before"], draws["after"])


def test_missing_selected_predictions_cannot_fall_back_to_incumbent(tmp_path):
    with pytest.raises(FileNotFoundError):
        report.load_ranked(None, tmp_path, fit.c.FINAL_PRIMARY, fit.windows("2026-02-01"), "-selected")
