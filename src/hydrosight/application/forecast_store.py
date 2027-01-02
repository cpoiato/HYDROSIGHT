"""Persist precomputed monthly forecasts; no model loading, inference or activation."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re

import numpy as np
import pandas as pd
from shapely import to_wkb
from shapely.geometry import MultiPolygon

from hydrosight.features.feature_engineering import select_pipe_sectors
from hydrosight.modeling import config, evaluation


DATABASE = "hydrosight_application"
SCORE_MEANING = "uncalibrated_six_month_break_probability"
SCHEMA = Path(__file__).with_name("forecast_schema.sql")


@dataclass(frozen=True)
class Provenance:
    reference_month: date
    model_name: str
    model_version: int
    model_sha256: str
    manifest_sha256: str
    snapshot_sha256: str
    grid_version: str
    grid_sha256: str
    processing_revision: str

    def __post_init__(self):
        if (type(self.reference_month) is not date or self.reference_month.day != 1
                or not isinstance(self.model_name, str) or not self.model_name.strip()
                or type(self.model_version) is not int or self.model_version < 1):
            raise ValueError("Expected a month start and explicit registered model version.")
        for name, size in (("model_sha256", 64), ("manifest_sha256", 64),
                           ("snapshot_sha256", 64), ("grid_version", 16),
                           ("grid_sha256", 64), ("processing_revision", 40)):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
                raise ValueError(f"Invalid {name}.")

    @property
    def batch_id(self):
        return _digest({**asdict(self), "reference_month": self.reference_month.isoformat(),
                        "horizon_months": config.FORECAST_HORIZON})


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _prepare(provenance, scores, sectors, grid):
    """Rank complete canonical pipe sectors and retain their WGS84 polygons."""
    if type(provenance) is not Provenance:
        raise ValueError("Expected validated batch provenance.")
    if (not scores.columns.is_unique
            or set(scores.columns) != {*config.ROW_KEY, "score"}):
        raise ValueError("Expected only sector, reference date and score.")
    eligible = select_pipe_sectors(sectors, grid)
    ids = scores[config.SECTOR_ID]
    if (not ids.is_unique or not all(isinstance(x, str) and x for x in ids)
            or set(ids) != eligible):
        raise ValueError("Scores must contain exactly the eligible sector keys.")
    dates = scores[config.REFERENCE_DATE]
    if (not pd.api.types.is_datetime64_dtype(dates)
            or not dates.eq(pd.Timestamp(provenance.reference_month)).all()):
        raise ValueError("Expected the exact reference month start.")
    values = scores["score"]
    if (pd.api.types.infer_dtype(values) not in {"integer", "floating"}
            or not np.isfinite(values.to_numpy(dtype=float)).all()
            or not values.between(0, 1).all()):
        raise ValueError("Expected finite model probabilities in [0, 1].")
    if grid.crs is None or grid.crs.to_epsg() != 4326:
        raise ValueError("Expected the canonical WGS84 grid.")
    shapes = grid.set_index(config.SECTOR_ID).geometry
    budget = ceil(config.TOP_PERCENTAGE * len(eligible))
    ranked = evaluation._rank_rows(scores, [config.REFERENCE_DATE], budget, "score",
                                   expected_sectors=len(eligible))
    rows = []
    for row in ranked.itertuples(index=False):
        shape = shapes[row.cell_id]
        if (shape is None or shape.is_empty or not shape.is_valid or shape.has_z
                or shape.geom_type not in {"Polygon", "MultiPolygon"}
                or not np.isfinite(shape.bounds).all()):
            raise ValueError("Expected valid, nonempty two-dimensional sector polygons.")
        if shape.geom_type == "Polygon":
            shape = MultiPolygon([shape])
        wkb = to_wkb(shape, byte_order=1, output_dimension=2)
        rows.append((row.cell_id, float(row.score), int(row.rank), bool(row.selected), wkb))
    payload = _digest([[cell, score.hex(), rank, selected, wkb.hex()]
                       for cell, score, rank, selected, wkb in rows])
    return rows, budget, payload


@contextmanager
def _transaction(dsn, *, readonly=False):
    """Own the connection and transaction; libpq credentials stay outside the code."""
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("An explicit application database DSN is required.")
    import psycopg2
    from psycopg2.extensions import parse_dsn
    from psycopg2.extras import RealDictCursor

    if parse_dsn(dsn).get("dbname") != DATABASE:
        raise ValueError("Refusing non-application database.")
    with closing(psycopg2.connect(dsn, connect_timeout=5)) as conn, conn:
        conn.set_session(isolation_level="READ COMMITTED", readonly=readonly)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT current_database() AS name")
            if cur.fetchone()["name"] != DATABASE:
                raise ValueError("Refusing non-application database.")
            yield cur


def initialize(dsn):
    """Explicit, transactional first installation; no implicit migration on writes."""
    with _transaction(dsn) as cur:
        cur.execute("SELECT pg_advisory_xact_lock(214073601, 0)")
        cur.execute("SELECT to_regnamespace('forecast_store') AS schema")
        if cur.fetchone()["schema"] is None:
            cur.execute(SCHEMA.read_text())
        _check_schema(cur)


def _check_schema(cur):
    cur.execute("SELECT version FROM forecast_store.schema_version")
    if [r["version"] for r in cur.fetchall()] != [1]:
        raise ValueError("Unsupported forecast schema.")


def persist_batch(dsn, provenance, scores, sectors, grid, *, expected_previous=None):
    """Append an immutable batch; retries never replace the as-issued history.

    The caller must first validate source and model approval. Storage is not an
    approval or activation gate. Use an explicit prior batch ID for corrections.
    """
    import psycopg2
    from psycopg2.extras import execute_values

    rows, budget, payload = _prepare(provenance, scores, sectors, grid)
    batch_id = provenance.batch_id
    with _transaction(dsn) as cur:
        _check_schema(cur)
        month = provenance.reference_month
        cur.execute("SELECT pg_advisory_xact_lock(214073601, %s)",
                    (month.year * 100 + month.month,))
        cur.execute("SELECT * FROM forecast_store.batch WHERE batch_id = %s", (batch_id,))
        existing = cur.fetchone()
        if existing is not None:
            if (existing["payload_sha256"] != payload
                    or existing["previous_batch_id"] != expected_previous):
                raise ValueError("Batch identity conflicts with existing output or predecessor.")
            return dict(existing)
        cur.execute("""SELECT batch_id, revision FROM forecast_store.batch
                       WHERE reference_month = %s ORDER BY revision DESC LIMIT 1""", (month,))
        previous = cur.fetchone()
        if (previous["batch_id"] if previous else None) != expected_previous:
            raise ValueError("Stale or missing expected predecessor; review the current revision.")
        revision = previous["revision"] + 1 if previous else 1
        execute_values(cur, """INSERT INTO forecast_store.sector_forecast
            (batch_id, cell_id, score, rank, selected, geometry) VALUES %s""",
            [(batch_id, cell, score, rank, selected, psycopg2.Binary(wkb))
             for cell, score, rank, selected, wkb in rows],
            template="(%s,%s,%s,%s,%s,public.ST_GeomFromWKB(%s,4326))")
        metadata = {**asdict(provenance), "batch_id": batch_id,
                    "horizon_months": config.FORECAST_HORIZON, "revision": revision,
                    "previous_batch_id": expected_previous, "sector_count": len(rows),
                    "selection_budget": budget, "payload_sha256": payload,
                    "score_meaning": SCORE_MEANING}
        cols = tuple(metadata)
        # Column names come solely from the fixed dataclass and constants above.
        cur.execute(f"INSERT INTO forecast_store.batch ({','.join(cols)}) VALUES "
                    f"({','.join(['%s'] * len(cols))}) RETURNING *", tuple(metadata.values()))
        return dict(cur.fetchone())


def read_batch(dsn, batch_id):
    """Read a single sealed batch, never recomputing scores or selecting a model."""
    with _transaction(dsn, readonly=True) as cur:
        _check_schema(cur)
        cur.execute("SELECT * FROM forecast_store.batch WHERE batch_id = %s", (batch_id,))
        header = cur.fetchone()
        if header is None:
            return None
        cur.execute("""SELECT cell_id, score, rank, selected,
                              public.ST_AsGeoJSON(geometry, 15, 0)::json AS geometry
                       FROM forecast_store.sector_forecast
                       WHERE batch_id = %s ORDER BY rank""", (batch_id,))
        rows = cur.fetchall()
        if len(rows) != header["sector_count"]:
            raise ValueError("Stored forecast is incomplete.")
        return {"batch": dict(header), "sectors": [dict(r) for r in rows]}
