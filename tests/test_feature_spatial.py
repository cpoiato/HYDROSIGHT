"""Canonical sector population tests; synthetic records exist only in tests."""
import ast
import inspect
from unittest.mock import patch

import pandas as pd
import pytest

from hydrosight.features import feature_engineering as features


@pytest.fixture
def sectors():
    return pd.DataFrame({
        "cell_id": ["B", "C", "A"],
        "pipe_length_m": [0.0, 0.01, 150.0],
        "observed_breaks_2016_2025": [100, 0, 1],
    })


@pytest.fixture
def grid():
    return pd.DataFrame({"cell_id": ["A", "B", "C"]})


def test_only_positive_length_selects_sectors(sectors, grid):
    original = sectors.copy(deep=True)
    assert features.select_pipe_sectors(sectors, grid) == {"A", "C"}
    pd.testing.assert_frame_equal(sectors, original)


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf"), "bad"])
def test_invalid_lengths_rejected(sectors, grid, invalid):
    sectors["pipe_length_m"] = sectors["pipe_length_m"].astype(object)
    sectors.loc[0, "pipe_length_m"] = invalid
    with pytest.raises(ValueError):
        features.select_pipe_sectors(sectors, grid)


@pytest.mark.parametrize("ids", [["B", "B", "A"], ["B", "D", "A"], ["B", None, "A"]])
def test_invalid_identifiers_rejected(sectors, grid, ids):
    sectors["cell_id"] = ids
    with pytest.raises(ValueError):
        features.select_pipe_sectors(sectors, grid)


def test_empty_pipe_population_rejected(sectors, grid):
    sectors["pipe_length_m"] = 0
    with pytest.raises(ValueError, match="No sectors"):
        features.select_pipe_sectors(sectors, grid)


def test_main_uses_same_population_for_baseline_and_temporal_targets(sectors, grid):
    history = pd.DataFrame({
        "cell_id": ["A", "B", "C"],
        "month": pd.to_datetime(["2024-01-01"] * 3),
        "break_count": [1, 2, 3],
    })
    targets = pd.DataFrame({
        "cell_id": ["A", "B", "C"],
        "reference_date": pd.to_datetime(["2024-01-01"] * 3),
        "target_6m": [1, 0, 1],
    })

    def load(dataset):
        assert dataset in {"hospitals", "schools", "weather"}, dataset
        return pd.DataFrame()

    with (
        patch.object(features, "load_spatial_grid", return_value=grid),
        patch.object(features, "load_sector_summary", return_value=sectors) as read_summary,
        patch.object(features, "load_processed_data", side_effect=load),
        patch.object(features, "assign_hospitals_to_grid"),
        patch.object(features, "assign_schools_to_grid"),
        patch.object(features, "aggregate_weather_features") as weather,
        patch.object(features, "print_weather_summary"),
        patch.object(features.pd, "read_csv", return_value=history),
        patch.object(features, "print_historical_baseline") as baseline,
        patch.object(features, "build_target_variable", return_value=targets),
        patch.object(features, "build_temporal_features", wraps=features.build_temporal_features) as temporal,
    ):
        result = features.main()

    read_summary.assert_called_once_with()
    assert result["pipe_sector_ids"] == {"A", "C"}
    pd.testing.assert_frame_equal(result["target"], targets.loc[[0, 2]])
    assert result["temporal_checks"]["rows"] == 2
    assert baseline.call_args.args[1] == {"A", "C"}
    selected_targets = temporal.call_args.args[1]
    pd.testing.assert_frame_equal(selected_targets, targets.loc[[0, 2]])
    weather.assert_called_once()
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(weather.call_args.args[1]),
        pd.DatetimeIndex(selected_targets["reference_date"].unique()),
    )


def test_feature_module_does_not_recompute_pipe_geometry():
    tree = ast.parse(inspect.getsource(features))
    prohibited = {"assign_pipes_to_grid", "aggregate_pipe_features"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not prohibited.intersection(alias.name for alias in node.names)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else None
            )
            assert name not in prohibited
