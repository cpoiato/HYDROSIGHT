"""Small, isolated fixtures for the opt-in Notebook 13 holdout."""
import json
from pathlib import Path

import pandas as pd
import pytest

from hydrosight import modeling as model
from hydrosight.modeling import config, data_preparation, final_validation as final, shared_search


def test_complete_forecasts_only(tmp_path):
    months = data_preparation.holdout_months()
    assert list(months) == list(pd.date_range("2024-01", "2025-07", freq="MS"))
    assert shared_search.MODES["FINAL"] == ()
    dates = pd.Series(pd.to_datetime(["2023-12-31", "2025-12-31", "2026-01-01"]))
    path = tmp_path / "water.jsonl"
    dates.to_frame("break_date").to_json(path, orient="records", lines=True, date_format="iso")
    assert len(model.load_source_dates(path)) == 1
    assert len(model.load_source_dates(path, through=config.TEST_END)) == 2


def test_notebook_holdout(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    monkeypatch.setattr(config, "EXPECTED_SECTORS", 260)
    monkeypatch.setitem(config.CACHE_DIRS, "V3", tmp_path / "cache")
    dates = pd.date_range("2016-01", "2026-02", freq="MS")
    frame = pd.MultiIndex.from_product([range(260), dates], names=config.ROW_KEY).to_frame(index=False)
    frame["target_6m"] = frame.cell_id.eq(0).astype(int)
    for months in config.V2_WINDOWS:
        frame[f"breaks_last_{months}m"] = frame.target_6m * months
    for column in (*config.WEATHER_GROUP, *config.SPATIAL_FEATURES):
        frame[column] = 0
    frame.to_parquet(tmp_path / "features.parquet")
    panel = model.load_development_data(tmp_path / "features.parquet")
    panel[shared_search.DIAMETER] = panel.cell_id + 1
    history = pd.DataFrame({"month": dates, "cell_id": 0, "break_count": 1})
    for sub in ("break_history", "preprocessed"):
        (tmp_path / sub).mkdir()
    history.to_csv(tmp_path / "break_history/breaks_by_sector_month.csv", index=False)
    history.month.to_frame("break_date").to_json(tmp_path / "preprocessed/water_breaks.jsonl",
                                                lines=True, orient="records", date_format="iso")
    parameters = {name: {"n_estimators": 2} for name in (final.PRIMARY, final.REFERENCE)}
    scope = dict(model=model, parameters=parameters, device="cpu", RUN_MODE="FINAL", ready=True,
                 panel=panel, config=config, features=tmp_path, pipeline=tmp_path, ALLOW_FIT=True,
                 display=lambda x: None, ROOT_DIR=tmp_path, repo_commit="", assert_checkout=lambda *a: None)
    import matplotlib.pyplot as plt
    scope["plt"] = plt
    path, = (Path(__file__).parents[1] / "src/hydrosight/eda/notebooks").glob("13_*.ipynb")
    for cell in json.loads(path.read_text())["cells"]:
        if cell["metadata"].get("id", "").startswith("nb13-final-") and cell["cell_type"] == "code":
            exec("".join(cell["source"]), scope)
    assert scope["test"].shape[0] == 19 * 260
    assert scope["test_monthly"].shape[0] == 19 * 6
    assert scope["test_annual"].shape[0] == 12
    assert scope["test_annual"].observed.eq(12).all()
    assert scope["recall"]["B01"] == 100
    for name, scores in scope["test_scores"].items():
        result = scope["test"].assign(score=scores[1])
        top = result.sort_values(["score", "cell_id"], ascending=[False, True])
        hits = top.groupby("reference_date").head(252).target_6m.sum()
        assert scope["recall"][name] == pytest.approx(100 * hits / 19)
    assert scope["test_history"].month.max() == pd.Timestamp("2025-12-01")
    models = final.refit(panel, parameters, "cpu", False)
    assert [m.n_features_in_ for m in models.values()] == [20, 21]
    assert shared_search.DIAMETER not in models[final.REFERENCE].feature_names_in_
    assert len(list((tmp_path / "cache/nb13_final").glob("*.joblib"))) == 2
    with pytest.raises(ValueError):
        final.refit(pd.concat([panel, scope["test"]]), parameters, "cpu", False)
    frame.loc[frame.reference_date != "2024-01-01"].to_parquet(tmp_path / "missing.parquet")
    with pytest.raises(ValueError, match="exact development sectors"):
        final.load_test(tmp_path / "missing.parquet", panel)
