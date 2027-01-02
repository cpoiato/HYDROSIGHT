"""Real disposable PostgreSQL/PostGIS checks, explicitly invoked by isolated CI."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from threading import Barrier

import psycopg2
from psycopg2.extensions import make_dsn
import pytest

from hydrosight.application import forecast_store as store
from test_forecast_store import make_inputs


def test_atomic_forecast_history():
    # Only the dedicated disposable CI container has this hostname and database.
    assert os.environ["HYDROSIGHT_FORECAST_FIXTURE"] == "1"
    assert os.environ["PGHOST"] == "db" and os.environ["PGDATABASE"] == store.DATABASE
    dsn = make_dsn(host="db", dbname=store.DATABASE, user=os.environ["PGUSER"])
    with pytest.raises(ValueError, match="non-application"):
        store.initialize(make_dsn(dsn, dbname="postgres"))
    store.initialize(dsn)
    store.initialize(dsn)
    with store._transaction(dsn) as cur:
        cur.execute("SELECT public.PostGIS_Version() AS version")
        assert cur.fetchone()["version"].startswith("3.")
    p, scores, sectors, grid = make_inputs(2516)
    args = (p, scores, sectors, grid)
    barrier = Barrier(2)

    def concurrent_write():
        barrier.wait(timeout=10)
        return store.persist_batch(dsn, *args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(concurrent_write)
        other = pool.submit(concurrent_write)
        initial = future.result(timeout=60)
        assert other.result(timeout=60) == initial
    assert initial["revision"] == 1 and initial["selection_budget"] == 252
    saved = store.read_batch(dsn, p.batch_id)
    assert len(saved["sectors"]) == 2516
    assert saved["sectors"][0]["geometry"]["type"] == "MultiPolygon"
    assert sum(r["selected"] for r in saved["sectors"]) == 252

    revised = scores.copy()
    revised.loc[500, "score"] = .99
    with pytest.raises(ValueError, match="conflicts"):
        store.persist_batch(dsn, p, revised, sectors, grid)
    p2 = replace(p, snapshot_sha256="0"*64)
    with pytest.raises(ValueError, match="predecessor"):
        store.persist_batch(dsn, p2, revised, sectors, grid)

    # Inject a real database failure at the header (after all sector inserts).
    with store._transaction(dsn) as cur:
        cur.execute("""CREATE FUNCTION forecast_store.fixture_fail() RETURNS trigger
                       LANGUAGE plpgsql AS $$ BEGIN
                         RAISE EXCEPTION 'fixture header failure';
                       END; $$;
                       CREATE TRIGGER fixture_fail BEFORE INSERT ON forecast_store.batch
                       FOR EACH ROW EXECUTE FUNCTION forecast_store.fixture_fail()""")
    with pytest.raises(psycopg2.Error, match="fixture header failure"):
        store.persist_batch(dsn, p2, revised, sectors, grid, expected_previous=p.batch_id)
    assert store.read_batch(dsn, p2.batch_id) is None
    assert store.read_batch(dsn, p.batch_id) == saved
    with store._transaction(dsn) as cur:
        cur.execute("SELECT count(*) AS n FROM forecast_store.sector_forecast")
        assert cur.fetchone()["n"] == 2516
        cur.execute("DROP TRIGGER fixture_fail ON forecast_store.batch")
        cur.execute("DROP FUNCTION forecast_store.fixture_fail()")

    update = store.persist_batch(dsn, p2, revised, sectors, grid, expected_previous=p.batch_id)
    assert update["revision"] == 2 and update["previous_batch_id"] == p.batch_id
    assert store.read_batch(dsn, p2.batch_id)["sectors"][0]["cell_id"] == revised.loc[500, "cell_id"]
    assert store.persist_batch(dsn, *args) == initial
    assert store.read_batch(dsn, p.batch_id) == saved
    p3 = replace(p, model_version=2)
    with pytest.raises(ValueError, match="predecessor"):
        store.persist_batch(dsn, p3, revised, sectors, grid, expected_previous=p.batch_id)
    with pytest.raises(psycopg2.Error, match="immutable"):
        with store._transaction(dsn) as cur:
            cur.execute("UPDATE forecast_store.batch SET revision=3 WHERE batch_id=%s", (p.batch_id,))
    with pytest.raises(psycopg2.Error, match="sealed"):
        with store._transaction(dsn) as cur:
            cur.execute("""INSERT INTO forecast_store.sector_forecast
                       SELECT batch_id, 'EXTRA', score, 2517, false, geometry
                       FROM forecast_store.sector_forecast WHERE batch_id=%s AND rank=1""",
                        (p.batch_id,))
    # Header SQL itself must refuse a partial batch, not just the Python gate.
    with pytest.raises(psycopg2.Error, match="Incomplete"):
        with store._transaction(dsn) as cur:
            cur.execute("""INSERT INTO forecast_store.batch
            SELECT %s, '2027-02-01'::date, horizon_months, 1, NULL,
                model_name, model_version, model_sha256, manifest_sha256, snapshot_sha256,
                grid_version, grid_sha256, processing_revision, sector_count, selection_budget,
                payload_sha256, score_meaning, clock_timestamp()
            FROM forecast_store.batch WHERE batch_id=%s""", ("9"*64, p.batch_id))
    assert store.read_batch(dsn, "9"*64) is None
    with store._transaction(dsn) as cur:
        cur.execute("SELECT count(*) AS n FROM forecast_store.batch")
        assert cur.fetchone()["n"] == 2
