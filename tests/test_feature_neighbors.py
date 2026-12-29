"""Regression tests for the two approved neighborhood predictors."""
import pandas as pd
import pytest

from hydrosight.features.feature_engineering import (
    NEIGHBOR_COLUMNS,
    append_neighbor_features,
    build_neighbor_features,
)


def test_neighbors_match_independent_past_only_counts():
    grid = pd.DataFrame({"cell_id": [
        "CELL_500_500", "CELL_1000_500", "CELL_1000_1000", "CELL_1500_500",
        "CELL_5000_5000",
    ]})
    history = pd.DataFrame({
        "cell_id": [
            "CELL_1000_500", "CELL_1000_500", "CELL_1000_1000",
            "CELL_500_500", "CELL_1500_500", "CELL_1000_500",
            "CELL_1000_500", "CELL_1000_500",
        ],
        "month": pd.to_datetime([
            "2010-12-01", "2011-01-01", "2015-01-01", "2015-12-01",
            "2015-12-01", "2015-12-01", "2016-01-01", "2024-01-01",
        ]),
        "break_count": [100, 2, 3, 99, 99, 4, 100, 6],
    })
    targets = pd.MultiIndex.from_product(
        [["CELL_500_500", "CELL_5000_5000"], pd.date_range("2016-01-01", "2025-01-01", freq="MS")],
        names=["cell_id", "reference_date"],
    ).to_frame(index=False)
    targets["target_6m"] = 0
    original_history = history.copy(deep=True)
    actual = build_neighbor_features(history, targets, grid)
    for row in actual.itertuples(index=False):
        x, y = map(int, row.cell_id.split("_")[1:])
        adjacent = []
        for cell in grid["cell_id"]:
            cx, cy = map(int, cell.split("_")[1:])
            if cell != row.cell_id and max(abs(cx - x), abs(cy - y)) <= 500:
                adjacent.append(cell)
        for window in (12, 60):
            expected = history.loc[
                history["cell_id"].isin(adjacent)
                & history["month"].ge(row.reference_date - pd.DateOffset(months=window))
                & history["month"].lt(row.reference_date),
                "break_count",
            ].sum()
            assert getattr(row, f"neighbor_breaks_last_{window}m") == expected
    first = actual.loc[actual["cell_id"].eq("CELL_500_500")].iloc[0]
    assert first["neighbor_breaks_last_12m"] == 7
    assert first["neighbor_breaks_last_60m"] == 9
    assert actual.loc[actual["cell_id"].eq("CELL_5000_5000"), list(NEIGHBOR_COLUMNS)].eq(0).all().all()
    pd.testing.assert_frame_equal(history, original_history)
    base = targets.assign(existing_feature=1)
    result = append_neighbor_features(base, actual)
    assert result.columns.tolist() == base.columns.tolist() + list(NEIGHBOR_COLUMNS)
    pd.testing.assert_frame_equal(result[base.columns], base, check_exact=True)


def test_no_neighbors():
    grid = pd.DataFrame({"cell_id": ["CELL_500_500"]})
    history = pd.DataFrame({
        "cell_id": ["CELL_500_500"],
        "month": pd.to_datetime(["2020-12-01"]),
        "break_count": [5],
    })
    targets = pd.DataFrame({
        "cell_id": ["CELL_500_500"],
        "reference_date": pd.to_datetime(["2021-01-01"]),
        "target_6m": [0],
    })
    actual = build_neighbor_features(history, targets, grid)
    assert actual[list(NEIGHBOR_COLUMNS)].eq(0).all().all()


def test_merge_rejects_missing_or_duplicate_keys():
    base = pd.DataFrame({
        "cell_id": ["A", "B"],
        "reference_date": pd.to_datetime(["2024-01-01"] * 2),
        "target_6m": [1, 0],
    })
    neighbors = base.drop(columns="target_6m").assign(
        neighbor_breaks_last_12m=0, neighbor_breaks_last_60m=0
    )
    with pytest.raises(ValueError, match="row count differs"):
        append_neighbor_features(base, neighbors.iloc[:1])
    with pytest.raises(ValueError, match="Missing neighbor feature matches"):
        append_neighbor_features(base, neighbors.assign(cell_id=["A", "C"]))
    with pytest.raises(pd.errors.MergeError):
        append_neighbor_features(base, neighbors.assign(cell_id=["A", "A"]))


def test_neighbor_lag_excludes_pre_2000_events():
    grid = pd.DataFrame({"cell_id": ["CELL_500_500", "CELL_1000_500"]})
    history = pd.DataFrame({
        "cell_id": ["CELL_1000_500"] * 2,
        "month": pd.to_datetime(["1999-12-01", "2000-01-01"]),
        "break_count": [100, 2],
    })
    targets = pd.DataFrame({
        "cell_id": ["CELL_500_500"],
        "reference_date": pd.to_datetime(["2000-02-01"]),
        "target_6m": [0],
    })
    actual = build_neighbor_features(history, targets, grid)
    assert actual[list(NEIGHBOR_COLUMNS)].iloc[0].tolist() == [2, 2]
