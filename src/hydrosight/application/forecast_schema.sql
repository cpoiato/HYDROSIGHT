-- Install only in the explicitly selected application database, never MLflow.
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE SCHEMA IF NOT EXISTS forecast_store;
CREATE TABLE forecast_store.schema_version (
    version integer PRIMARY KEY CHECK (version = 1)
);
INSERT INTO forecast_store.schema_version VALUES (1);

CREATE TABLE forecast_store.batch (
    batch_id text PRIMARY KEY CHECK (batch_id ~ '^[0-9a-f]{64}$'),
    reference_month date NOT NULL CHECK (EXTRACT(DAY FROM reference_month) = 1),
    horizon_months integer NOT NULL CHECK (horizon_months = 6),
    revision integer NOT NULL CHECK (revision > 0),
    previous_batch_id text UNIQUE REFERENCES forecast_store.batch(batch_id),
    model_name text NOT NULL CHECK (model_name <> ''),
    model_version bigint NOT NULL CHECK (model_version > 0),
    model_sha256 text NOT NULL CHECK (model_sha256 ~ '^[0-9a-f]{64}$'),
    manifest_sha256 text NOT NULL CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    snapshot_sha256 text NOT NULL CHECK (snapshot_sha256 ~ '^[0-9a-f]{64}$'),
    grid_version text NOT NULL CHECK (grid_version ~ '^[0-9a-f]{16}$'),
    grid_sha256 text NOT NULL CHECK (grid_sha256 ~ '^[0-9a-f]{64}$'),
    processing_revision text NOT NULL CHECK (processing_revision ~ '^[0-9a-f]{40}$'),
    sector_count integer NOT NULL CHECK (sector_count > 0),
    selection_budget integer NOT NULL CHECK (selection_budget = (sector_count + 9) / 10),
    payload_sha256 text NOT NULL CHECK (payload_sha256 ~ '^[0-9a-f]{64}$'),
    score_meaning text NOT NULL CHECK (score_meaning = 'uncalibrated_six_month_break_probability'),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (reference_month, revision),
    CHECK ((revision = 1) = (previous_batch_id IS NULL))
);

-- Geometry is the as-issued geometry, so historical maps need no mutable grid join.
CREATE TABLE forecast_store.sector_forecast (
    batch_id text NOT NULL REFERENCES forecast_store.batch(batch_id) DEFERRABLE INITIALLY DEFERRED,
    cell_id text COLLATE "C" NOT NULL CHECK (cell_id <> ''),
    score double precision NOT NULL CHECK (score >= 0 AND score <= 1),
    rank integer NOT NULL CHECK (rank > 0),
    selected boolean NOT NULL,
    geometry public.geometry(MultiPolygon, 4326) NOT NULL
        CHECK (NOT public.ST_IsEmpty(geometry) AND public.ST_IsValid(geometry)),
    PRIMARY KEY (batch_id, cell_id),
    UNIQUE (batch_id, rank)
);
CREATE INDEX forecast_sector_history_idx ON forecast_store.sector_forecast (cell_id, batch_id);
CREATE INDEX forecast_geometry_idx ON forecast_store.sector_forecast USING gist (geometry);

-- Seal a batch by inserting its header last, after all sector rows.
CREATE FUNCTION forecast_store.reject_sealed_row() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM forecast_store.batch WHERE batch_id = NEW.batch_id) THEN
        RAISE EXCEPTION 'Cannot add rows to a sealed forecast batch';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER reject_sealed_row BEFORE INSERT ON forecast_store.sector_forecast
FOR EACH ROW EXECUTE FUNCTION forecast_store.reject_sealed_row();

CREATE FUNCTION forecast_store.verify_batch() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF (SELECT count(*) FROM forecast_store.sector_forecast WHERE batch_id = NEW.batch_id)
         <> NEW.sector_count OR EXISTS (
        SELECT 1 FROM (
            SELECT rank, selected,
                   row_number() OVER (ORDER BY score DESC, cell_id ASC) AS expected_rank
            FROM forecast_store.sector_forecast WHERE batch_id = NEW.batch_id
        ) AS ranked
        WHERE rank <> expected_rank OR selected <> (rank <= NEW.selection_budget)
    ) THEN
        RAISE EXCEPTION 'Incomplete or incorrectly ranked forecast batch';
    END IF;
    IF NEW.revision > 1 AND NOT EXISTS (
        SELECT 1 FROM forecast_store.batch predecessor
        WHERE predecessor.batch_id = NEW.previous_batch_id
          AND predecessor.reference_month = NEW.reference_month
          AND predecessor.revision = NEW.revision - 1
    ) THEN
        RAISE EXCEPTION 'Invalid forecast predecessor';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER verify_batch BEFORE INSERT ON forecast_store.batch
FOR EACH ROW EXECUTE FUNCTION forecast_store.verify_batch();

CREATE FUNCTION forecast_store.reject_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Issued forecast history is immutable';
END;
$$;
CREATE TRIGGER immutable_batch BEFORE UPDATE OR DELETE ON forecast_store.batch
FOR EACH ROW EXECUTE FUNCTION forecast_store.reject_mutation();
CREATE TRIGGER immutable_forecast BEFORE UPDATE OR DELETE ON forecast_store.sector_forecast
FOR EACH ROW EXECUTE FUNCTION forecast_store.reject_mutation();
