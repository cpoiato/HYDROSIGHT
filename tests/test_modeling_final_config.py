"""Frozen candidate contracts and historical Notebook 13 compatibility."""
from unittest.mock import Mock

import pandas as pd
import pytest

from hydrosight.modeling import config, final_validation, shared_search

# Exact feature_names_in_ from the original saved estimators, not an inferred set.
BASE = (
    "breaks_last_1m", "breaks_last_3m", "breaks_last_6m", "breaks_last_12m",
    "temp_mean_last_30d", "temp_mean_missing_days_last_30d",
    "temp_min_last_30d", "temp_min_missing_days_last_30d",
    "temp_max_last_30d", "temp_max_missing_days_last_30d",
    "freeze_thaw_days_last_30d", "freeze_thaw_missing_days_last_30d",
    "precip_mm_last_30d", "precip_missing_days_last_30d",
    "snow_cm_last_30d", "snow_missing_days_last_30d",
    "breaks_last_24m", "breaks_last_36m", "breaks_last_60m",
)
DIAMETER = "infra_diameter_weighted_mean"
NEIGHBORS = ("neighbor_breaks_last_12m", "neighbor_breaks_last_60m")


def test_frozen_feature_order():
    assert config.final_candidate_features("XGB E16") == (*BASE, DIAMETER)
    assert config.final_candidate_features("RF E13") == (*BASE, *NEIGHBORS)
    assert config.N_FEATURES == {"V1": 16, "V2": 19, "V3": 21, "V4": 23}
    assert final_validation.PRIMARY == "XGB E16"
    assert final_validation.REFERENCE == "RF E13"
    with pytest.raises(ValueError, match="Unknown final candidate"):
        config.final_candidate_features("XGB E21")


def test_exact_xgb_parameters_and_runtime_device():
    expected = {
        "objective": "binary:logistic", "eval_metric": "aucpr",
        "tree_method": "hist", "scale_pos_weight": 1, "random_state": 42,
        "n_estimators": 100, "max_depth": 3, "learning_rate": 0.01,
        "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.6,
        "gamma": 0, "reg_alpha": 0, "reg_lambda": 1,
        "enable_categorical": True,
    }
    gpu = config.final_candidate_parameters("XGB E16", "cuda")
    assert gpu == {**expected, "device": "cuda", "n_jobs": 1}
    gpu["max_depth"] = 99
    assert config.final_candidate_parameters("XGB E16") == {
        **expected, "device": "cpu", "n_jobs": -1,
    }


def test_exact_rf_parameters_are_copied():
    expected = {
        "n_estimators": 100, "max_depth": 5, "min_samples_leaf": 20,
        "min_samples_split": 10, "max_features": 8, "class_weight": "balanced",
        "random_state": 42, "n_jobs": -1,
    }
    params = config.final_candidate_parameters("RF E13")
    assert params == expected
    params["n_estimators"] = 1
    assert config.final_candidate_parameters("RF E13") == expected
    with pytest.raises(ValueError, match="Unknown final candidate"):
        config.final_candidate_parameters("RF E21")


def test_historical_exchange_signature_and_aliases():
    assert shared_search.PANELS == {
        "E00": [], "E13": list(NEIGHBORS), "E16": [DIAMETER],
        "E21": [*NEIGHBORS, DIAMETER],
    }
    assert shared_search.PANELS is config.NOTEBOOK13_PANELS
    assert shared_search.SPATIAL is config.NOTEBOOK13_SPATIAL
    assert shared_search.DIAMETER == DIAMETER
    assert shared_search.JOBS == tuple(
        f"{family} {study}"
        for study in ("E00", "E13", "E16", "E21")
        for family in ("RF", "XGB")
    )
    # Captured from the unmodified audited protocol for this fixed input.
    assert shared_search.protocol("step44-regression-panel", 50) == (
        "e40c56687d6e5965e9e3145f97d8844c5b7c340379e12cb097e46853db50ef93"
    )


@pytest.mark.parametrize("base", [BASE, tuple(reversed(BASE))])
def test_historical_refit_preserves_panel_order_and_passed_search_params(monkeypatch, base):
    # Mock the fit/cache boundary: no estimator fit, no file cache, no holdout.
    panel = pd.DataFrame(
        [["A", pd.Timestamp("2016-01-01"), 1, *range(22)]],
        columns=[*config.EXCLUDED_COLUMNS, *base, *NEIGHBORS, DIAMETER],
        index=[17],
    )
    validate = Mock()
    xgb, rf = Mock(), Mock()
    settings = Mock(side_effect=[(xgb, {}), (rf, {})])
    cached = Mock(side_effect=["xgb-cache", "rf-cache"])
    monkeypatch.setattr(final_validation.data_preparation, "validate_dataset", validate)
    monkeypatch.setattr(shared_search, "search_settings", settings)
    monkeypatch.setattr(final_validation.training, "fit_or_load", cached)
    # The historical function must accept the already verified NPZ parameters.
    params = {"XGB E16": {"max_depth": 4}, "RF E13": {"max_depth": 10}}
    assert final_validation.refit(panel, params, "cuda", False) == {
        "XGB E16": "xgb-cache", "RF E13": "rf-cache",
    }
    validate.assert_called_once_with(panel, "V3", extra_features=[DIAMETER])
    assert [c.args for c in settings.call_args_list] == [
        ("XGB", 20, "cuda"), ("RF", 21, "cuda"),
    ]
    xgb.set_params.assert_called_once_with(**params["XGB E16"])
    rf.set_params.assert_called_once_with(**params["RF E13"])
    for call, name, estimator, columns in zip(
        cached.call_args_list, params, (xgb, rf),
        ((*base, DIAMETER), (*base, *NEIGHBORS)),
    ):
        assert call.args[0] is estimator
        pd.testing.assert_frame_equal(call.args[1], panel[list(columns)], check_exact=True)
        pd.testing.assert_series_equal(call.args[2], panel[config.TARGET], check_exact=True)
        assert call.args[3] == name
        assert call.kwargs == {"version": "V3", "allow_fit": False, "cache_group": "nb13_final"}
