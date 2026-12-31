"""Synthetic contract tests only. No notebook data or monitoring measurements."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import config, operational, training

NAME = config.OPERATIONAL_CATBOOST
FEATURES = list(config.final_candidate_features(NAME))


def test_frozen_catboost():
    assert len(FEATURES) == 23
    assert FEATURES[-2:] == ["breaks_61_120m", "breaks_121_192m"]
    assert not any("diameter" in column for column in FEATURES)
    with pytest.raises(ValueError, match="CPU"):
        training.build_final_estimator(NAME, device="cuda")


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    pytest.importorskip("catboost")
    path = tmp_path_factory.mktemp("cat") / "test.cbm"
    features = pd.DataFrame(0, index=range(40), columns=FEATURES)
    features[FEATURES[0]] = np.arange(len(features)) % 2
    model = training.fit_estimator(training.build_final_estimator(NAME, n_jobs=1),
                                   features, features[FEATURES[0]].to_numpy())
    model.save_model(str(path))
    return path


def test_native_order(artifact, monkeypatch):
    raw = artifact.read_bytes()
    model = operational.load_catboost(raw)
    assert model.tree_count_ == 500 and model.feature_names_ == FEATURES
    monkeypatch.setattr(config, "V4_BLOCKS", config.V4_BLOCKS[::-1])
    with pytest.raises(ValueError, match="predictor order"):
        operational.load_catboost(raw)


def test_forecast_and_maturity(artifact, monkeypatch):
    # Bypass the out-of-scope distance computation for this fixture only.
    monkeypatch.setattr(operational, "_score_distance", lambda *_: 0.0)
    ids = np.arange(2516)
    panel = pd.DataFrame(0, index=ids, columns=FEATURES[::-1])
    panel["cell_id"] = ids[::-1]
    panel["reference_date"] = pd.Timestamp("2030-01-01")
    approval = dict(candidate=NAME, model_sha256="0" * 64)
    def forecast():
        return operational.predict_approved(
            panel, artifact, approval=approval, reference_scores=pd.Series(0., index=ids),
            drift_limit=0.5)[0]

    with pytest.raises(ValueError, match="approval"):
        forecast()
    approval["production_approved"] = True
    with pytest.raises(ValueError, match="artifact"):
        forecast()
    approval["model_sha256"] = sha256(artifact.read_bytes()).hexdigest()
    panel[FEATURES[0]] = np.inf
    with pytest.raises(ValueError, match="finite"):
        forecast()
    panel[FEATURES[0]] = 0
    ranked = forecast()
    assert ranked.loc[ranked.selected, "cell_id"].tolist() == list(range(252))
    assert ranked.predicted_probability.between(0, 1).all()
    for hits in (39, 40):
        outcomes = panel[list(config.ROW_KEY)].copy()
        outcomes[config.TARGET] = ((outcomes.cell_id < hits) | (outcomes.cell_id >= 2516 - (100 - hits))).astype(int)
        review = operational.review_performance
        assert review(ranked, outcomes, confirmed_through="2030-06-29")["status"] == "pending_coverage"
        report = review(ranked, outcomes, confirmed_through="2030-06-30")
        assert report["recall_pct"] == hits
        assert report["retraining_review"] == (hits < 40)


def test_native_package(artifact, tmp_path):
    flavor = pytest.importorskip("mlflow.catboost")
    output = tmp_path / "model"
    digest = sha256(artifact.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest"):
        operational.package_catboost(artifact, output, expected_sha256="0" * 64)
    assert not output.exists()
    operational.package_catboost(artifact, output, expected_sha256=digest)
    assert (output / "catboost.cbm").read_bytes() == artifact.read_bytes()
    assert flavor.load_model(str(output)).feature_names_ == FEATURES
    with pytest.raises(FileExistsError):
        operational.package_catboost(artifact, output, expected_sha256=digest)


@pytest.fixture
def snapshot():
    from hydrosight.modeling.data_preparation import OperationalCalendar

    calendar = OperationalCalendar(
        first_reference=pd.Timestamp("2016-01-01"),
        last_valid_reference=pd.Timestamp("2029-07-01"),
        observation_end_month=pd.Timestamp("2029-12-01"),
        last_observed_month=pd.Timestamp("2030-01-01"),
        source_snapshot_utc="20300120T120000Z", coverage_status="provisional",
        cutoff_policy="min(snapshot_month_minus_one, last_observed_month_minus_one)",
        horizon_months=6, sector_count=2516,
    )
    grid = pd.DataFrame({"cell_id": [f"CELL_{500*i}_0" for i in range(2517)]})
    sectors = grid.assign(pipe_length_m=10, installation_year=1950)
    sectors.loc[1, "pipe_length_m"] = 0
    reference = pd.Timestamp("2030-01-01")
    history = pd.DataFrame([
        (grid.cell_id[0], reference - pd.DateOffset(months=lag), count)
        for lag, count in [(193, 80), (192, 2), (121, 3), (120, 4), (61, 5),
                           (60, 6), (1, 1), (0, 99)]
    ] + [(grid.cell_id[1], pd.Timestamp("2029-12-01"), 7),
         (grid.cell_id[0], pd.Timestamp("1999-12-01"), 500)],
        columns=["cell_id", "month", "break_count"])
    weather = pd.DataFrame({"date": pd.date_range("2029-12-01", "2030-01-01"),
                            "precip_mm": 1., "snow_cm": 0.})
    for column, value in [("temp_mean_c", 1.), ("temp_min_c", -1.), ("temp_max_c", 3.)]:
        weather[column] = value
        weather[column + "_available_date"] = weather.date
    weather.loc[30, "temp_mean_c"] = 100.
    weather.loc[30, "temp_mean_c_available_date"] = reference
    weather.loc[31, "precip_mm"] = 200.
    return dict(calendar=calendar, history=history, weather=weather, sectors=sectors,
                grid=grid, expected_ids=set(sectors.loc[sectors.pipe_length_m > 0, "cell_id"]))


def test_unlabeled_month_to_approved_forecast(snapshot, artifact, monkeypatch, tmp_path):
    import json
    import geopandas as gpd
    from test_modeling_operational_calendar import panel_and_report
    from hydrosight.features import feature_engineering as features
    from hydrosight.modeling.data_preparation import load_catboost_forecast

    pipeline = tmp_path / "data/pipeline"
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    for folder in ("feature_engineering", "break_history", "preprocessed", "spatial_relationships"):
        (pipeline / folder).mkdir(parents=True)
    monkeypatch.setattr(features, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(features, "OUTPUT_DIR", processed)
    monkeypatch.setattr(features, "PIPELINE_DIR", pipeline / "preprocessed")
    grid = snapshot["grid"]
    gpd.GeoDataFrame(grid, geometry=gpd.points_from_xy(grid.index, grid.index),
                     crs="EPSG:3400").to_file(processed / "spatial_grid.geojson", driver="GeoJSON")
    snapshot["sectors"].to_json(pipeline / "spatial_relationships/sector_summary.jsonl",
                                orient="records", lines=True)
    snapshot["weather"].to_json(pipeline / "preprocessed/weather.jsonl", orient="records",
                                lines=True, date_format="iso")
    snapshot["history"].to_csv(pipeline / "break_history/breaks_by_sector_month.csv", index=False)
    mature, report = panel_and_report(start="2024-01", end="2029-07", sector_count=2516)
    mature["cell_id"] = mature.cell_id.map(dict(enumerate(sorted(snapshot["expected_ids"]))))
    mature.to_parquet(pipeline / "feature_engineering/features.parquet", index=False)
    (pipeline / "feature_engineering/validation_report.json").write_text(json.dumps(report))
    panel = load_catboost_forecast()
    assert list(panel) == [*config.ROW_KEY, *FEATURES]
    assert panel.shape == (2516, 25) and panel.reference_date.eq("2030-01-01").all()
    assert "CELL_500_0" not in set(panel.cell_id)
    row = panel.set_index("cell_id").loc["CELL_0_0"]
    assert [row[f"breaks_last_{n}m"] for n in (1, 3, 6, 12, 24, 36, 60)] == [1]*6 + [7]
    assert (row.breaks_61_120m, row.breaks_121_192m) == (9, 5)
    assert row.neighbor_breaks_last_12m == row.neighbor_breaks_last_60m == 7
    assert (row.temp_mean_last_30d, row.temp_mean_missing_days_last_30d) == (1., 1)
    assert row.precip_mm_last_30d == 30
    assert len(snapshot["history"]) == 10 and snapshot["history"].break_count.max() == 500

    monkeypatch.setattr(operational, "_score_distance", lambda *_: 0.0)
    ranked, _ = operational.predict_approved(
        panel, artifact, approval=dict(candidate=NAME, production_approved=True,
                                      model_sha256=sha256(artifact.read_bytes()).hexdigest()),
        reference_scores=pd.Series(0., index=panel.cell_id), drift_limit=0.5)
    assert ranked.selected.sum() == 252 and ranked.iloc[0].cell_id == "CELL_0_0"
    assert config.TARGET not in ranked


def test_reject_misaligned_snapshot(snapshot):
    from hydrosight.modeling.data_preparation import prepare_catboost_forecast

    with pytest.raises(ValueError, match="population"):
        prepare_catboost_forecast(**{**snapshot, "expected_ids": snapshot["expected_ids"] - {"CELL_0_0"} | {"CELL_500_0"}})
    with pytest.raises(ValueError, match="last observed"):
        prepare_catboost_forecast(**{**snapshot, "history": snapshot["history"].query("break_count != 99")})
    with pytest.raises(ValueError, match="weather"):
        prepare_catboost_forecast(**{**snapshot, "weather": snapshot["weather"].assign(temp_mean_c=np.nan,
                                                                                    temp_mean_c_available_date=pd.NaT)})
    with pytest.raises(ValueError, match="population"):
        prepare_catboost_forecast(**{**snapshot, "sectors": snapshot["sectors"].assign(pipe_length_m=1)})


@pytest.mark.parametrize("lag", [1, 121])
def test_reject_intraday_history_before_monthly_joins(snapshot, lag):
    from hydrosight.modeling.data_preparation import prepare_catboost_forecast

    history = snapshot["history"]
    month = snapshot["calendar"].last_observed_month - pd.DateOffset(months=lag)
    history.loc[history.month.eq(month), "month"] += pd.Timedelta(hours=12)
    with pytest.raises(ValueError, match="Invalid monthly break counts"):
        prepare_catboost_forecast(**snapshot)
