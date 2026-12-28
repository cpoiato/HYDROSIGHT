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


def test_cutoff_is_by_event_year_and_keeps_january_2000():
    history = pd.DataFrame({"month": pd.to_datetime(["1956-01-01", "1999-12-01", "2000-01-01",
                                                      "2000-02-01", "2001-01-01"]),
                            "break_count": [555, 999, 1, 2, 3]})
    assert study.eligible_history(history).break_count.tolist() == [1, 2, 3]
    assert len(history) == 5


def test_sixteen_year_extension_is_disjoint_and_never_uses_excluded_events():
    months = pd.date_range("1999-12-01", "2016-02-01", freq="MS")
    history = pd.DataFrame({"month": months, "cell_id": "A", "break_count": 0})
    history.loc[[0, 1, 72, 73, 132, 133, 193], "break_count"] = [1000, 1, 2, 4, 8, 16, 32]
    panel = pd.DataFrame({"reference_date": [months[193], months[194]], "cell_id": "A",
                          "breaks_last_60m": [16, 32]})
    for rows in (history, history.iloc[1:]):
        np.testing.assert_array_equal(study.remote_history(panel, rows, horizon=192), [3, 6])
        np.testing.assert_array_equal(study.remote_history(panel, rows), [12, 24])


@pytest.mark.parametrize("reference, horizon", [("2016-01", 240), ("2015-12", 192), ("2009-12", 120)])
def test_no_zero_padding_before_2000(reference, horizon):
    months = pd.date_range("1996-01", "2016-01", freq="MS")
    history = pd.DataFrame({"month": months, "cell_id": "A", "break_count": 0})
    panel = pd.DataFrame({"reference_date": [pd.Timestamp(reference)], "cell_id": "A",
                          "breaks_last_60m": 0})
    with pytest.raises(ValueError, match="excluded pre-2000"):
        study.remote_history(panel, history, horizon=horizon)
