import pandas as pd
import pytest

from hydrosight.features.feature_engineering_v4 import build_v4
from hydrosight.modeling import config, data_preparation


def test_disjoint_windows_and_cutoff():
    origin = pd.Timestamp("2016-01-01")
    panel = pd.DataFrame({"cell_id": ["B", "A"], "reference_date": origin,
                          "breaks_last_60m": [0, 2], "infra_diameter_weighted_mean": 120})
    original = panel.copy()
    history = pd.DataFrame({"cell_id": "A", "break_count": 1,
                            "month": [origin - pd.DateOffset(months=k)
                                      for k in (193, 192, 121, 120, 61, 60, 1, 0, -1)]})
    v4 = build_v4(panel, history)
    pd.testing.assert_frame_equal(panel, original)
    assert "infra_diameter_weighted_mean" not in v4
    assert v4.breaks_61_120m.tolist() == [0, 2]
    assert v4.breaks_121_192m.tolist() == [0, 2]
    with pytest.raises(ValueError, match="Insufficient"):
        build_v4(panel.assign(reference_date=pd.Timestamp("2015-12-01")), history)
    with pytest.raises(ValueError, match="cover"):
        build_v4(panel, history[history.month > "2000-01-01"])
    with pytest.raises(ValueError, match="five-year"):
        build_v4(panel.assign(breaks_last_60m=0), history)


def test_version_contract(monkeypatch):
    monkeypatch.setattr(config, "EXPECTED_SECTORS", 1)
    months = pd.date_range(config.DEVELOPMENT_START, config.DEVELOPMENT_END, freq="MS")
    frame = pd.DataFrame({"reference_date": months, "target_6m": 0, "cell_id": "A"})
    for column in [*(f"breaks_last_{m}m" for m in config.HISTORICAL_WINDOWS["V3"]),
                   *config.WEATHER_GROUP, *config.SPATIAL_FEATURES]:
        frame[column] = 0
    data_preparation.validate_dataset(frame, "V3")
    assert config.N_FEATURES["V3"] == 21
    for column in config.V4_BLOCKS:
        frame[column] = 0
    for model, count in (("CatBoost", 23), ("Logistic Regression", 22), ("Explainable Boosting Machine", 23)):
        cols = data_preparation.v4_predictors(frame, model)
        assert len(cols) == count
        assert ("breaks_121_192m" in cols) == (count == 23)
    with pytest.raises(ValueError, match="historical"):
        data_preparation.validate_dataset(frame.assign(breaks_61_120m=-1), "V4")
    with pytest.raises(ValueError, match="mismatch"):
        data_preparation.validate_dataset(frame.assign(infra_diameter_weighted_mean=1), "V4")
