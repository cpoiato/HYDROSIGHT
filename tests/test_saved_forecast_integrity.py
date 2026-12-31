"""Saved monthly forecast integrity without model files or fitting."""
import pandas as pd
import pytest

from hydrosight.modeling import config, operational


@pytest.fixture
def forecast():
    ids = pd.RangeIndex(config.EXPECTED_SECTORS)
    # One higher score, then a tie settled by ascending sector ID.
    rank = (ids + 1) % len(ids) + 1
    return pd.DataFrame(dict(
        cell_id=ids, reference_date=pd.Timestamp("2020-01-01"),
        candidate=config.FINAL_PRIMARY, model_sha256="0" * 64,
        predicted_probability=[.1] * (len(ids) - 1) + [.9],
        rank=rank, selected=rank <= config.SELECTION_BUDGET,
    ))


@pytest.mark.parametrize("field", ["rank", "selected"])
def test_missing_ranking_field(forecast, field):
    with pytest.raises(ValueError, match="ranking"):
        operational.review_performance(forecast.drop(columns=field), None, confirmed_through=None)


@pytest.mark.parametrize("defect", ["constant", "swap", "score", "sector", "flag", "time"])
def test_invalid_saved_batch_before_coverage(forecast, defect):
    if defect == "constant":
        forecast["rank"] = 1
    elif defect == "swap":
        forecast.loc[[0, 1], "rank"] = [3, 2]  # Both remain selected.
    elif defect == "score":
        forecast.loc[0, "predicted_probability"] = .95
    elif defect == "sector":
        forecast.loc[1, "cell_id"] = 0
    elif defect == "flag":
        forecast.loc[251, "selected"] = True
    else:
        forecast["reference_date"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="ranking|selection|prediction batch"):
        operational.review_performance(forecast, None, confirmed_through=None)


def test_saved_order_independent_of_index_and_outcome_order(forecast):
    outcomes = forecast[list(config.ROW_KEY)].assign(target_6m=forecast.cell_id.isin([250, 251]))
    reversed_rows = forecast.iloc[::-1].copy()
    reversed_rows.index = [0] * len(forecast)
    result = operational.review_performance(reversed_rows, outcomes, confirmed_through="2020-06-30")
    assert result == dict(status="measured", recall_pct=50., retraining_review=False)


def test_mature_outcomes_cannot_mask_corrupt_ranks(forecast):
    outcomes = forecast[list(config.ROW_KEY)].assign(target_6m=1)
    with pytest.raises(ValueError, match="ranking"):
        operational.review_performance(forecast.assign(rank=1), outcomes,
                                       confirmed_through="2020-06-30")


@pytest.mark.parametrize("coverage", [None, "2020-06-30"])
@pytest.mark.parametrize("kind", ["boolean", "complex", "text", "numeric"])
def test_saved_probability_type(forecast, coverage, kind):
    # Preserve every rank and flag so only the score representation changes.
    scores = forecast.predicted_probability
    forecast["predicted_probability"] = {
        "boolean": scores.gt(.5),
        "complex": scores + .2j,
        "text": scores.astype(str),
        "numeric": scores.astype("Float64"),
    }[kind]
    labels = forecast[list(config.ROW_KEY)].assign(target_6m=forecast.cell_id.eq(0))
    if kind != "numeric":
        with pytest.raises(ValueError, match="prediction batch"):
            operational.review_performance(forecast, labels, confirmed_through=coverage)
        return
    result = operational.review_performance(forecast, labels, confirmed_through=coverage)
    assert result == dict(status="measured" if coverage else "pending_coverage",
                          recall_pct=100. if coverage else None, retraining_review=False)
