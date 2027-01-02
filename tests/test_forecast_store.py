"""Synthetic tests of the canonical monthly-forecast storage input contract."""
from dataclasses import replace
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hydrosight.application import forecast_store as store


def make_inputs(n=11):
    ids = [f"CELL_{i:04d}" for i in range(n + 1)]
    grid = gpd.GeoDataFrame({"cell_id": ids}, geometry=[
        box(-114 + i * .00001, 51, -114 + (i + 1) * .00001, 51.001)
        for i in range(n + 1)], crs=4326)
    sectors = pd.DataFrame({"cell_id": ids, "pipe_length_m": [10.] * n + [0.]})
    scores = pd.DataFrame({"cell_id": ids[:-1], "reference_date": pd.Timestamp("2027-01-01"),
                           "score": np.full(n, .8)})
    provenance = store.Provenance(date(2027, 1, 1), "fixture-catboost", 1,
                                  "a"*64, "b"*64, "c"*64, "d"*16, "e"*64, "f"*40)
    return provenance, scores, sectors, grid


def test_complete_month_and_deterministic_ties():
    provenance, scores, sectors, grid = make_inputs(2516)
    rows, budget, payload = store._prepare(provenance, scores, sectors, grid)
    assert len(rows) == 2516 and budget == 252
    assert sum(r[3] for r in rows) == 252
    assert [r[0] for r in rows] == sorted(scores.cell_id)
    assert [r[2] for r in rows] == list(range(1, 2517))
    assert store._prepare(provenance, scores.iloc[::-1], sectors.iloc[::-1], grid.iloc[::-1]) == (
        rows, budget, payload)
    revised = scores.copy()
    revised.loc[100, "score"] = .9
    updated, _, digest = store._prepare(provenance, revised, sectors, grid)
    assert updated[0][0] == scores.loc[100, "cell_id"] and digest != payload


@pytest.mark.parametrize("change", [
    lambda rows: rows.iloc[:-1],
    lambda rows: pd.concat([rows, rows.iloc[:1]]),
    lambda rows: rows.assign(cell_id=lambda f: ["OTHER"] + f.cell_id.tolist()[1:]),
    lambda rows: rows.assign(reference_date=pd.Timestamp("2027-01-02")),
    lambda rows: rows.assign(reference_date=pd.Timestamp("2027-02-01")),
    lambda rows: rows.assign(score=np.nan),
    lambda rows: rows.assign(score=np.inf),
    lambda rows: rows.assign(score=-.01),
    lambda rows: rows.assign(score=1.01),
    lambda rows: rows.assign(score="0.5"),
    lambda rows: rows.assign(score=True),
    lambda rows: rows.assign(target_6m=1),
])
def test_bad_scores_fail_closed(change):
    provenance, scores, sectors, grid = make_inputs()
    with pytest.raises(ValueError):
        store._prepare(provenance, change(scores), sectors, grid)


def test_grid_and_eligibility_validation():
    provenance, scores, sectors, grid = make_inputs()
    with pytest.raises(ValueError):
        store._prepare(provenance, scores, sectors, grid.to_crs(32611))
    invalid = grid.copy()
    invalid.loc[0, "geometry"] = None
    with pytest.raises(ValueError):
        store._prepare(provenance, scores, sectors, invalid)
    with pytest.raises(ValueError):
        store._prepare(provenance, scores, sectors.iloc[:-1], grid)
    with pytest.raises(ValueError):
        store._prepare(provenance, scores, sectors.assign(pipe_length_m=0.), grid)


@pytest.mark.parametrize("field,invalid", [
    ("reference_month", date(2027, 1, 2)), ("model_version", True),
    ("model_version", 0), ("model_name", ""), ("model_sha256", "missing"),
    ("manifest_sha256", "0"*63), ("snapshot_sha256", "x"*64),
    ("grid_sha256", "0"*63), ("grid_version", "not-a-version"),
    ("processing_revision", "main"),
])
def test_provenance_refuses_ambiguous_identity(field, invalid):
    provenance, *_ = make_inputs()
    with pytest.raises(ValueError):
        replace(provenance, **{field: invalid})


def test_identity_is_input_bound_not_output_bound():
    p, *_ = make_inputs()
    assert p.batch_id == replace(p).batch_id
    assert p.batch_id != replace(p, snapshot_sha256="0"*64).batch_id
    assert p.batch_id != replace(p, model_version=2).batch_id
    assert p.batch_id != replace(p, reference_month=date(2027, 2, 1)).batch_id


def test_explicit_database_required():
    with pytest.raises(ValueError, match="explicit"):
        with store._transaction(""):
            pytest.fail("Unexpected connection")
