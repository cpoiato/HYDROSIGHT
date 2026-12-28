"""Scientific invariants for the exploratory infrastructure notebook."""
import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import infrastructure_study as study


def test_history_boundaries_and_future_invariance():
    months = pd.date_range("2006-01-01", "2016-02-01", freq="MS")
    history = pd.DataFrame({"month": months, "cell_id": "A", "break_count": 0})
    history.loc[[0, 59, 60, 119, 120, 121], "break_count"] = [1, 2, 4, 8, 16, 32]
    panel = pd.DataFrame({"reference_date": [months[120]], "cell_id": ["A"], "breaks_last_60m": [12]})
    assert study.remote_history(panel, history).item() == 3
    history.loc[120:, "break_count"] = 200
    assert study.remote_history(panel, history).item() == 3
    with pytest.raises(ValueError, match="Insufficient"):
        study.remote_history(panel, history.iloc[1:])


def test_intersection_weighting_excludes_point_contacts():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box, LineString
    cells = gpd.GeoDataFrame({"cell_id": ["A"]}, geometry=[box(0, 0, 10, 10)], crs=32611)
    pairs = gpd.GeoDataFrame({"cell_id": ["A"] * 3, "year": [1960, 2000, 1900],
                              "diam": [100, 300, 50], "globalid": ["a", "b", "c"],
                              "material": ["CI", "PVC", "AC"]}, geometry=[
        LineString([(-12, 1), (2, 1)]), LineString([(0, 4), (8, 4)]),
        LineString([(-2, 0), (0, 0)])], crs=32611)
    result = study.pipe_features(pairs, cells).loc["A"]
    assert result.segments == 2
    assert result.share_CI == pytest.approx(.2)
    assert result.diameter_check == pytest.approx(260)
    assert result.age_at_2016 == pytest.approx(24)
    assert result.oldest_age_at_2016 == 56


def test_history_only_panels_have_no_inventory_or_target():
    canonical = [*study.c.NOTEBOOK13_BASE_FEATURES, *study.c.SPATIAL_FEATURES,
                 study.c.NOTEBOOK13_DIAMETER]
    panels = study.history_panels({"C22": canonical})
    assert len(panels["H21"]) == 21
    assert panels["H120"] == panels["H21"] + ["breaks_61_120m"]
    assert not set(panels["H120"]).intersection([study.TARGET, study.c.NOTEBOOK13_DIAMETER])


def test_cohorts_do_not_conflate_zero_and_one():
    frame = pd.DataFrame({"breaks_last_60m": [0, 0, 1, 2], "breaks_61_120m": [0, 1, 0, 0]})
    groups = study.cohorts(frame)
    assert groups["zero"].sum() == 2
    assert groups["zero_ten_years"].sum() == 1
    assert groups["sparse"].sum() == 3
    assert (groups["sparse"] ^ groups["recurrent"]).all()


def test_correlated_draws_preserve_identical_predictions():
    cases = pd.DataFrame({"fold": np.repeat([1, 2, 3], 4), "cell_id": list("abcd") * 3,
                          "breaks_last_60m": [0, 1, 2, 3] * 3, "breaks_61_120m": 0})
    hits = pd.DataFrame({"A": [1, 0, 0, 1] * 3, "B": [1, 0, 0, 1] * 3})
    assert study.paired(cases, hits, "A", "B", draws=100).eq(0).all().all()


def test_twenty_year_extension_excludes_the_most_recent_decade():
    months = pd.date_range("1996-01-01", "2016-01-01", freq="MS")
    history = pd.DataFrame({"month": months, "cell_id": "A", "break_count": 0})
    history.loc[[0, 119, 120, 180, 240], "break_count"] = [1, 2, 4, 8, 16]
    panel = pd.DataFrame({"reference_date": [months[-1]], "cell_id": ["A"], "breaks_last_60m": [8]})
    assert study.remote_history(panel, history, horizon=240).item() == 3
    assert study.remote_history(panel, history).item() == 4
