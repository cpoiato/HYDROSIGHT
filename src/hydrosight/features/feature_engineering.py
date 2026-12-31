from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape
from hydrosight.preprocessing.spatial_relationships import DIAMETER

import numpy as np



PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
PIPES_DIR = OUTPUT_DIR / "pipes"
WATER_DIR = OUTPUT_DIR / "water"
WEATHER_DIR = OUTPUT_DIR / "weather"
HOSPITALS_DIR = OUTPUT_DIR / "hospitals"
SCHOOLS_DIR = OUTPUT_DIR / "schools"

PIPELINE_DIR = PROJECT_ROOT / "data" / "pipeline" / "preprocessed"
FEATURE_OUTPUT_DIR = (PROJECT_ROOT / "data" / "pipeline" / "feature_engineering")

BREAK_HISTORY_FLOOR = pd.Timestamp("2000-01-01")
HISTORICAL_WINDOWS = (1, 3, 6, 12, 24, 36, 60)
TEMPORAL_COLUMNS = tuple(f"breaks_last_{window}m" for window in HISTORICAL_WINDOWS)
EXTENDED_TEMPORAL_COLUMNS = tuple(
    column for window, column in zip(HISTORICAL_WINDOWS, TEMPORAL_COLUMNS) if window > 12
)

NEIGHBOR_COLUMNS = ("neighbor_breaks_last_12m", "neighbor_breaks_last_60m")


def load_processed_data(dataset_name: str) -> pd.DataFrame:
    """Load a DVC-managed processed dataset."""
    file_path = PIPELINE_DIR / f"{dataset_name}.jsonl"

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_json(file_path, lines=True)


def load_spatial_grid() -> gpd.GeoDataFrame:
    """Load the existing Calgary spatial grid."""
    grid_path = OUTPUT_DIR / "spatial_grid.geojson"
    return gpd.read_file(grid_path)



def select_pipe_sectors(df_sectors: pd.DataFrame, grid: pd.DataFrame) -> set[str]:
    """Select eligible sectors from the canonical DVC summary, never from a new spatial join."""
    if not {"cell_id", "pipe_length_m"}.issubset(df_sectors.columns):
        raise ValueError("Sector summary is missing required columns.")
    for frame in (df_sectors, grid):
        ids = frame["cell_id"]
        if ids.isna().any() or not ids.is_unique:
            raise ValueError("Invalid or duplicate sector identifiers.")
    if set(df_sectors["cell_id"]) != set(grid["cell_id"]):
        raise ValueError("Sector summary does not match the active grid.")

    lengths = pd.to_numeric(df_sectors["pipe_length_m"], errors="raise")
    if lengths.isna().any() or not np.isfinite(lengths).all() or lengths.lt(0).any():
        raise ValueError("Invalid pipe lengths in the sector summary.")
    selected = set(df_sectors.loc[lengths.gt(0), "cell_id"])
    if not selected:
        raise ValueError("No sectors with positive pipe length.")
    return selected


def load_sector_summary() -> pd.DataFrame:
    """Load the persisted spatial relationships output."""
    return pd.read_json(
        PROJECT_ROOT / "data/pipeline/spatial_relationships/sector_summary.jsonl",
        lines=True,
    )


def extract_geometry(value):
    if isinstance(value, str):
        value = json.loads(value)
    if value.get("type") == "Feature":
        value = value["geometry"]

    return shape(value)

def _assign_services_to_grid(
    services: pd.DataFrame, grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Intersect cleaned current service records with the active grid.

    The reset index identifies a source record within this snapshot only.
    A boundary intersection may legitimately match more than one cell.
    """
    if services.empty:
        raise ValueError("No essential service records in the cleaned snapshot.")
    if grid.crs is None or grid["cell_id"].isna().any() or not grid["cell_id"].is_unique:
        raise ValueError("Invalid active grid.")
    records = services.reset_index(drop=True).copy()
    locations = gpd.GeoDataFrame(
        records,
        geometry=records["features"].apply(extract_geometry),
        crs="EPSG:4326",
    ).to_crs(grid.crs)
    if locations.geometry.isna().any() or locations.geometry.is_empty.any() or not locations.geometry.is_valid.all():
        raise ValueError("Invalid essential service geometry.")
    assigned = gpd.sjoin(
        locations, grid[["cell_id", "geometry"]],
        how="left", predicate="intersects",
    )
    if set(assigned.index) != set(locations.index):
        raise ValueError("Essential service assignment lost source records.")
    return assigned


def assign_hospitals_to_grid(
    df_hospitals: pd.DataFrame, grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    return _assign_services_to_grid(df_hospitals, grid)


def assign_schools_to_grid(
    df_schools: pd.DataFrame, grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    return _assign_services_to_grid(df_schools, grid)


def aggregate_weather_features(
    df_weather: pd.DataFrame, reference_dates
) -> pd.DataFrame:
    """Build point-in-time weather features for the previous 30 calendar days.

    The window is [reference_date - 30 days, reference_date).
    Temperature estimates may only be used after their dependency date.
    Missing calendar days and unavailable measurements count as missing;
    precipitation and snowfall totals sum observed values only.
    """
    temperature = {
        "temp_mean_c": ("temp_mean_last_30d", "mean"),
        "temp_min_c": ("temp_min_last_30d", "min"),
        "temp_max_c": ("temp_max_last_30d", "max"),
    }
    measurements = [*temperature, "precip_mm", "snow_cm"]
    availability = [f"{column}_available_date" for column in temperature]
    required = {"date", *measurements, *availability}
    if not required.issubset(df_weather.columns):
        raise ValueError(f"Missing weather columns: {sorted(required - set(df_weather.columns))}")

    weather = df_weather[["date", *measurements, *availability]].copy()
    weather["date"] = pd.to_datetime(weather["date"], errors="raise")
    dates = weather["date"]
    if (
        weather.empty or dates.isna().any() or not dates.is_unique
        or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all()
    ):
        raise ValueError("Expected unique, non-null daily weather dates.")
    if "station_id" in df_weather and df_weather["station_id"].nunique(dropna=False) != 1:
        raise ValueError("Expected a single weather station.")

    for column in measurements:
        weather[column] = pd.to_numeric(weather[column], errors="raise")
        if not np.isfinite(weather[column].dropna()).all():
            raise ValueError(f"Non-finite weather measurement: {column}")
    for column in temperature:
        key = f"{column}_available_date"
        weather[key] = pd.to_datetime(weather[key], errors="raise")
        if (
            weather[key].dt.tz is not None
            or not weather[key].dropna().eq(weather[key].dropna().dt.normalize()).all()
            or not weather[key].isna().equals(weather[column].isna())
            or weather[key].lt(dates).any()
        ):
            raise ValueError(f"Invalid temperature availability: {key}")

    references = pd.DatetimeIndex(pd.to_datetime(reference_dates, errors="raise"))
    if (
        references.empty or references.hasnans or references.tz is not None
        or not (references == references.normalize()).all()
    ):
        raise ValueError("Expected non-null daily reference dates.")
    references = references.unique().sort_values()
    weather = weather.set_index("date").sort_index()
    rows = []

    for reference in references:
        calendar = pd.date_range(
            reference - pd.Timedelta(days=30), periods=30, freq="D"
        )
        window = weather.reindex(calendar)
        row = {"reference_date": reference}

        for column, (feature, operation) in temperature.items():
            usable = window[column].where(
                window[f"{column}_available_date"].lt(reference)
            )
            row[feature] = getattr(usable, operation)()
            row[f"{column.removesuffix('_c')}_missing_days_last_30d"] = int(usable.isna().sum())
            window[column] = usable

        paired = window["temp_min_c"].notna() & window["temp_max_c"].notna()
        row["freeze_thaw_days_last_30d"] = (
            int((paired & window["temp_min_c"].lt(0) & window["temp_max_c"].gt(0)).sum())
            if paired.any() else np.nan
        )
        row["freeze_thaw_missing_days_last_30d"] = int((~paired).sum())

        for column, prefix in (("precip_mm", "precip"), ("snow_cm", "snow")):
            row[f"{column}_last_30d"] = window[column].sum(min_count=1)
            row[f"{prefix}_missing_days_last_30d"] = int(window[column].isna().sum())

        rows.append(row)

    return pd.DataFrame(rows)


def print_weather_summary(weather_features: pd.DataFrame) -> None:
    print("\n=== Previous 30-day weather features ===")
    print("Reference dates:", len(weather_features))
    print("First reference:", weather_features["reference_date"].min())
    print("Last reference:", weather_features["reference_date"].max())
    missing_columns = [
        column for column in weather_features if column.endswith("_missing_days_last_30d")
    ]
    print("Reference windows with missing or unavailable measurements:")
    print(weather_features[missing_columns].gt(0).sum().to_string())
    print("Missing aggregate values:")
    print(weather_features.isna().sum().to_string())


def aggregate_geographic_features(
    df_sectors: pd.DataFrame,
    hospitals: gpd.GeoDataFrame,
    schools: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Build current geographic context, NOT historical occurrence predictors.

    Pipe length comes from the locked spatial summary. Count each cleaned
    service record at most once per intersected sector; a facility on a
    boundary can contribute to several sectors. Preserve outside-grid counts.
    """
    # Precondition: select_pipe_sectors has validated this canonical summary
    # against the active grid. Do not repeat sector selection or its validation.
    context = df_sectors[["cell_id", "pipe_length_m"]].copy()
    context["pipe_length_m"] = pd.to_numeric(context["pipe_length_m"], errors="raise")

    context = context.sort_values("cell_id").reset_index(drop=True)
    diagnostics = {}
    for name, assigned in (("hospital", hospitals), ("school", schools)):
        records = pd.DataFrame({"source_row": assigned.index, "cell_id": assigned["cell_id"].to_numpy()})
        if records.empty:
            raise ValueError(f"No {name} assignment records.")
        pairs = records.dropna(subset=["cell_id"]).drop_duplicates()
        if not pairs["cell_id"].isin(context["cell_id"]).all():
            raise ValueError(f"Unknown sector in {name} assignments.")
        per_record = pairs.groupby("source_row")["cell_id"].nunique()
        counts = pairs.groupby("cell_id")["source_row"].nunique()
        context[f"{name}_count"] = context["cell_id"].map(counts).fillna(0).astype("int64")
        assigned_records = len(per_record)
        source_records = records["source_row"].nunique()
        diagnostics[name] = {
            "source_records": int(source_records),
            "assigned_records": int(assigned_records),
            "unassigned_records": int(source_records - assigned_records),
            "multi_sector_records": int(per_record.gt(1).sum()),
            "sector_memberships": int(len(pairs)),
            "sectors_with_service": int(counts.size),
        }
    return context, diagnostics

def build_temporal_features(df_break_history: pd.DataFrame,
    df_target:pd.DataFrame) -> pd.DataFrame:
    df_break_history = df_break_history.loc[df_break_history["month"].ge(BREAK_HISTORY_FLOOR)]
    first_reference = df_target["reference_date"].min()
    last_reference = df_target["reference_date"].max()
    start_month = first_reference - pd.DateOffset(months=max(HISTORICAL_WINDOWS))
    months = pd.date_range(start_month, last_reference, freq="MS")
    cell_ids = df_target["cell_id"].unique()
    df_cells_months = pd.MultiIndex.from_product([cell_ids, months], names=["cell_id","month"]).to_frame(index=False)
    df_cells_months = df_cells_months.merge(df_break_history,on=["cell_id", "month"],how="left",validate="one_to_one")
    df_cells_months = df_cells_months.sort_values(["cell_id","month"]).reset_index(drop=True)
    df_cells_months["break_count"] = df_cells_months["break_count"].fillna(0).astype(int)
    grouped = df_cells_months.groupby("cell_id")["break_count"]

    for window in HISTORICAL_WINDOWS:
        column = f"breaks_last_{window}m"

        df_cells_months[column] = grouped.transform(
            lambda s: s.shift(1).rolling(window).sum()
        ).fillna(0).astype(int)
    df_cells_months = df_cells_months.rename(columns={"month": "reference_date"})
    df_cells_months = df_cells_months.merge(df_target, on=["cell_id", "reference_date"], how="inner", validate="one_to_one")
    df_cells_months = df_cells_months.loc[df_cells_months["reference_date"] >= first_reference,
        [
            "cell_id",
            "reference_date",
            *TEMPORAL_COLUMNS
        ]
    ].copy()

    return df_cells_months


def build_neighbor_features(
    df_break_history: pd.DataFrame,
    df_target_model: pd.DataFrame,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """Count past breaks in the eight adjacent 500 m grid cells."""
    cell_ids = pd.Index(grid["cell_id"], name="cell_id")
    if cell_ids.hasnans or not cell_ids.is_unique:
        raise ValueError("Invalid spatial sector identifiers.")

    coordinates = cell_ids.to_series().str.extract(r"^CELL_([0-9]+)_([0-9]+)$")
    if coordinates.isna().any().any():
        raise ValueError("Invalid grid coordinates.")
    coordinates = coordinates.astype(int)
    coordinates.columns = ["x", "y"]
    grid_size = 500
    if coordinates.duplicated().any() or not coordinates.mod(grid_size).eq(0).all().all():
        raise ValueError("Invalid 500 m grid coordinates.")

    lookup = {
        (row.x, row.y): cell_id
        for cell_id, row in coordinates.iterrows()
    }

    # Only model sectors receive features, but all grid sectors can be neighbors.
    rows = []
    for cell_id in df_target_model["cell_id"].unique():
        x, y = coordinates.loc[cell_id]
        for dx in (-grid_size, 0, grid_size):
            for dy in (-grid_size, 0, grid_size):
                if dx == 0 and dy == 0:
                    continue
                neighbor_id = lookup.get((x + dx, y + dy))
                if neighbor_id is not None:
                    rows.append((cell_id, neighbor_id))

    neighbors = pd.DataFrame(rows, columns=["cell_id", "neighbor_id"])

    # Aggregate only modeling-eligible observed counts before rolling.
    df_break_history = df_break_history.loc[df_break_history["month"].ge(BREAK_HISTORY_FLOOR)]
    neighbor_history = (
        neighbors.merge(
            df_break_history.rename(columns={"cell_id": "neighbor_id"}),
            on="neighbor_id",
            how="inner",
        )
        .groupby(["cell_id", "month"], as_index=False)["break_count"]
        .sum()
    )

    temporal = build_temporal_features(neighbor_history, df_target_model)
    return temporal[["cell_id", "reference_date", "breaks_last_12m", "breaks_last_60m"]].rename(
        columns={
            "breaks_last_12m": NEIGHBOR_COLUMNS[0],
            "breaks_last_60m": NEIGHBOR_COLUMNS[1],
        }
    )


def build_target_variable(
    df_grid: pd.DataFrame,
    df_break_history: pd.DataFrame,
    horizon_months: int = 6,
    *,
    observation_metadata: dict | None = None,
) -> pd.DataFrame:
    """Build monthly binary targets from observed water main breaks.

    Optionally collect the exact observation metadata separately from the frame.
    """

    study_start = pd.Period("2016-01", freq="M")

    if horizon_months < 1:
        raise ValueError("Prediction horizon must be positive.")

    # Prepare the canonical break history
    history = df_break_history[
        ["cell_id", "month", "break_count"]
    ].copy()

    if history.empty:
        raise ValueError("Break history is empty.")

    history["month"] = (
        pd.to_datetime(history["month"])
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    history = history.loc[history["month"].ge(BREAK_HISTORY_FLOOR)]

    history["break_count"] = pd.to_numeric(
        history["break_count"],
        errors="raise",
    )

    if (
        history["cell_id"].isna().any()
        or history["break_count"].isna().any()
        or (history["break_count"] < 0).any()
        or (history["break_count"] % 1 != 0).any()
    ):
        raise ValueError("Invalid break history records.")

    if history.duplicated(["cell_id", "month"]).any():
        raise ValueError("Duplicate sector-month records.")

    history["break_count"] = history["break_count"].astype("int64")

    # The observation cutoff is provisional, not certified source coverage.
    cutoff_metadata = {} if observation_metadata is not None else None
    observation_end = calculate_last_available_month(
        history, observation_metadata=cutoff_metadata
    )

    # Calculate the last reference month with a full future horizon
    last_reference_month = (
        observation_end - (horizon_months - 1)
    )

    if last_reference_month < study_start:
        raise ValueError("Insufficient historical observation period.")

    # Get all spatial sectors
    if (
        df_grid["cell_id"].isna().any()
        or not df_grid["cell_id"].is_unique
    ):
        raise ValueError("Invalid spatial sector identifiers.")

    sector_ids = df_grid["cell_id"].unique()

    if not history["cell_id"].isin(sector_ids).all():
        raise ValueError("Break history contains unknown sectors.")

    # Generate all monthly dates through the observation cutoff
    months = pd.date_range(
        start=study_start.to_timestamp(),
        end=observation_end.to_timestamp(),
        freq="MS",
    )

    # Create one row per sector and month
    df_target = pd.MultiIndex.from_product(
        [sector_ids, months],
        names=["cell_id", "reference_date"],
    ).to_frame(index=False)

    # Join recorded monthly breaks
    df_target = df_target.merge(
        history.rename(columns={"month": "reference_date"}),
        on=["cell_id", "reference_date"],
        how="left",
        validate="one_to_one",
    )

    # No matching record means zero observed breaks in that month
    df_target["break_count"] = (
        df_target["break_count"]
        .fillna(0)
        .astype("int64")
    )

    df_target = df_target.sort_values(
        ["cell_id", "reference_date"]
    ).reset_index(drop=True)

    # Calculate breaks in the current and following months
    grouped = df_target.groupby(
        "cell_id",
        sort=False,
    )["break_count"]

    future_breaks = pd.Series(
        0,
        index=df_target.index,
        dtype="int64",
    )

    for offset in range(horizon_months):
        future_breaks += grouped.shift(
            -offset,
            fill_value=0,
        )

    # Assign binary targets: 1 = break, 0 = no recorded break
    target_column = f"target_{horizon_months}m"

    df_target[target_column] = (
        future_breaks > 0
    ).astype("int8")

    # Keep only complete future observation windows
    df_target = df_target.loc[
        df_target["reference_date"]
        <= last_reference_month.to_timestamp(),
        ["cell_id", "reference_date", target_column],
    ].reset_index(drop=True)

    print("Observation cutoff:", observation_end)
    print("Last valid reference:", last_reference_month)
    print("Total observations:", len(df_target))
    print(df_target[target_column].value_counts())

    if observation_metadata is not None:
        observation_metadata.update(
            cutoff_metadata,
            horizon_months=horizon_months,
            last_valid_reference=str(last_reference_month),
        )

    return df_target


def calculate_last_available_month(
    df_break_history: pd.DataFrame,
    *,
    observation_metadata: dict | None = None,
) -> pd.Period:
    """Calculate a conservative provisional observation cutoff.

    Optionally record its inputs and result without resolving the source again.
    """

    from hydrosight.source_snapshots import locked_water_break_snapshot

    source = locked_water_break_snapshot(PROJECT_ROOT)
    snapshot_date = pd.to_datetime(
        source.snapshot_utc,
        format="%Y%m%dT%H%M%SZ",
        utc=True,
    )

    snapshot_month = (
        snapshot_date.tz_localize(None).to_period("M")
    )

    # Identify the latest month containing a recorded break
    history_months = pd.to_datetime(
        df_break_history["month"],
        errors="raise",
    )

    if history_months.empty:
        raise ValueError("Break history is empty.")

    last_observed_month = history_months.max().to_period("M")

    # Exclude the snapshot's ongoing month and
    # the last month with a recorded event
    last_available_month = min(
        snapshot_month - 1,
        last_observed_month - 1,
    )

    if observation_metadata is not None:
        observation_metadata.update(
            source_snapshot_utc=source.snapshot_utc,
            last_observed_month=str(last_observed_month),
            observation_end_month=str(last_available_month),
            coverage_status="provisional",
            cutoff_policy="min(snapshot_month_minus_one, last_observed_month_minus_one)",
        )

    return last_available_month


def build_feature_dataframe(
    df_target_model: pd.DataFrame,
    df_temporal_features: pd.DataFrame,
    df_weather_features: pd.DataFrame,
) -> pd.DataFrame:
    """Consolidate historical predictors and targets into a single dataset."""

    # Merge target and temporal features
    df_target_temporal = df_target_model.merge(
        df_temporal_features,
        on=["cell_id", "reference_date"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if df_target_temporal["_merge"].ne("both").any():
        raise ValueError("Missing temporal feature matches.")

    df_target_temporal = df_target_temporal.drop(
        columns=["_merge"]
    )

    # Merge weather features by reference date
    df_feature = df_target_temporal.merge(
        df_weather_features,
        on="reference_date",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if df_feature["_merge"].ne("both").any():
        raise ValueError("Missing weather feature matches.")

    df_feature = df_feature.drop(columns=["_merge"])

    # Preserve the original predictor order and append the experimentally validated windows.
    return df_feature.loc[:, [
        column for column in df_feature.columns if column not in EXTENDED_TEMPORAL_COLUMNS
    ] + list(EXTENDED_TEMPORAL_COLUMNS)]


def append_neighbor_features(
    df_feature: pd.DataFrame,
    df_neighbor_features: pd.DataFrame,
) -> pd.DataFrame:
    """Append only the approved predictors; preserve the existing dataset."""
    if len(df_neighbor_features) != len(df_feature):
        raise ValueError("Neighbor feature row count differs.")

    result = df_feature.merge(
        df_neighbor_features[["cell_id", "reference_date", *NEIGHBOR_COLUMNS]],
        on=["cell_id", "reference_date"],
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if result["_merge"].ne("both").any():
        raise ValueError("Missing neighbor feature matches.")
    return result.drop(columns="_merge")
def load_sector_diameter() -> pd.DataFrame:
    """Load the canonical historical pipe diameter artifact."""
    return pd.read_parquet(
        PROJECT_ROOT
        / "data/pipeline/spatial_relationships/sector_diameter.parquet"
    )


def append_diameter_feature(
    df_feature: pd.DataFrame,
    df_diameter: pd.DataFrame,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """Append the approved static predictor without recomputing geometry."""
    if not df_diameter.columns.is_unique:
        raise ValueError("Duplicate diameter column names.")

    if set(df_diameter.columns) != {"cell_id", DIAMETER}:
        raise ValueError("Invalid sector diameter schema.")

    ids = df_diameter["cell_id"]

    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Invalid or duplicate diameter sector identifiers.")

    if set(ids) != set(grid["cell_id"]):
        raise ValueError("Sector diameter does not match the active grid.")

    if DIAMETER in df_feature.columns:
        raise ValueError("Diameter feature already exists.")

    result = df_feature.merge(
        df_diameter,
        on="cell_id",
        how="left",
        validate="many_to_one",
        indicator=True,
        sort=False,
    )

    if result["_merge"].ne("both").any():
        raise ValueError("Missing diameter feature matches.")

    return result.drop(columns="_merge")

def validate_feature_dataframe(
    df_feature: pd.DataFrame,
    df_target_model: pd.DataFrame,
) -> dict:
    """Validate the consolidated historical feature dataset."""

    identifier_columns = [
        "cell_id",
        "reference_date",
    ]

    target_columns = [
        "target_6m",
    ]

    temporal_columns = list(TEMPORAL_COLUMNS)

    weather_measurements = [
        "temp_mean_last_30d",
        "temp_min_last_30d",
        "temp_max_last_30d",
        "freeze_thaw_days_last_30d",
        "precip_mm_last_30d",
        "snow_cm_last_30d",
    ]

    weather_missing_columns = [
        "temp_mean_missing_days_last_30d",
        "temp_min_missing_days_last_30d",
        "temp_max_missing_days_last_30d",
        "freeze_thaw_missing_days_last_30d",
        "precip_missing_days_last_30d",
        "snow_missing_days_last_30d",
    ]

    weather_columns = (
        weather_measurements + weather_missing_columns
    )

    expected_columns = set(
        identifier_columns
        + target_columns
        + temporal_columns
        + weather_columns
        + list(NEIGHBOR_COLUMNS)
        + [DIAMETER]
    )

    # -------------------------------------------------
    # 1. Structural validation
    # -------------------------------------------------

    if df_feature.empty:
        raise ValueError("Feature dataframe is empty.")

    if not df_feature.columns.is_unique:
        raise ValueError("Duplicate column names detected.")

    actual_columns = set(df_feature.columns)

    missing_columns = expected_columns - actual_columns
    unexpected_columns = actual_columns - expected_columns

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {sorted(missing_columns)}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected feature columns: "
            f"{sorted(unexpected_columns)}"
        )

    if len(df_feature) != len(df_target_model):
        raise ValueError(
            "Feature row count differs from target row count."
        )

    # -------------------------------------------------
    # 2. Identifier validation
    # -------------------------------------------------

    if df_feature[identifier_columns].isna().any().any():
        raise ValueError("Missing feature identifiers.")

    if df_feature.duplicated(identifier_columns).any():
        raise ValueError("Duplicate sector-reference keys.")

    reference_dates = df_feature["reference_date"]

    if not pd.api.types.is_datetime64_any_dtype(
        reference_dates
    ):
        raise ValueError("Invalid reference date type.")

    if reference_dates.dt.tz is not None:
        raise ValueError("Unexpected reference date timezone.")

    if not reference_dates.dt.is_month_start.all():
        raise ValueError(
            "Reference dates must be the first day of a month."
        )

    if not reference_dates.eq(
        reference_dates.dt.normalize()
    ).all():
        raise ValueError("Reference dates must be normalized.")

    # -------------------------------------------------
    # 3. Target validation
    # -------------------------------------------------

    targets = df_feature["target_6m"]

    if not pd.api.types.is_integer_dtype(targets):
        raise ValueError("Target must use an integer dtype.")

    if targets.isna().any():
        raise ValueError("Missing target values.")

    if not targets.isin([0, 1]).all():
        raise ValueError("Target values must be binary.")

    comparison_columns = (
        identifier_columns + target_columns
    )

    original_target = (
        df_target_model[comparison_columns]
        .sort_values(identifier_columns)
        .reset_index(drop=True)
    )

    consolidated_target = (
        df_feature[comparison_columns]
        .sort_values(identifier_columns)
        .reset_index(drop=True)
    )

    if not original_target.equals(consolidated_target):
        raise ValueError(
            "Original target records were modified."
        )

    # -------------------------------------------------
    # 4. Temporal feature validation
    # -------------------------------------------------

    temporal = df_feature[temporal_columns]

    for column in temporal_columns:
        if not pd.api.types.is_integer_dtype(
            temporal[column]
        ):
            raise ValueError(
                f"Invalid temporal feature dtype: {column}"
            )

    if temporal.isna().any().any():
        raise ValueError("Missing temporal feature values.")

    if temporal.lt(0).any().any():
        raise ValueError("Negative temporal feature values.")

    invalid_windows = temporal.diff(axis=1).lt(0).any(axis=1)

    if invalid_windows.any():
        raise ValueError(
            "Inconsistent cumulative temporal windows."
        )

    # Neighbor counts are separate from the local temporal windows.
    neighbor = df_feature[list(NEIGHBOR_COLUMNS)]
    for column in NEIGHBOR_COLUMNS:
        if not pd.api.types.is_integer_dtype(neighbor[column]):
            raise ValueError(f"Invalid neighbor feature dtype: {column}")
    if neighbor.isna().any().any():
        raise ValueError("Missing neighbor feature values.")
    if neighbor.lt(0).any().any():
        raise ValueError("Negative neighbor feature values.")
    if neighbor[NEIGHBOR_COLUMNS[0]].gt(neighbor[NEIGHBOR_COLUMNS[1]]).any():
        raise ValueError("Inconsistent neighbor windows.")

    # Validate the static historical infrastructure predictor.
    diameter = df_feature[DIAMETER]

    if (
        not pd.api.types.is_numeric_dtype(diameter)
        or pd.api.types.is_bool_dtype(diameter)
        or pd.api.types.is_complex_dtype(diameter)
    ):
        raise ValueError("Invalid diameter feature dtype.")

    if diameter.isna().any():
        raise ValueError("Missing diameter feature values.")

    if not np.isfinite(diameter.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite diameter feature values.")

    if diameter.lt(0).any():
        raise ValueError("Negative diameter feature values.")

    if (
        df_feature.groupby("cell_id")[DIAMETER]
        .nunique(dropna=False)
        .gt(1)
        .any()
    ):
        raise ValueError("Inconsistent diameter values across reference dates.")
    # -------------------------------------------------
    # 5. Weather feature validation
    # -------------------------------------------------

    for column in weather_columns:
        values = df_feature[column]

        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)
        ):
            raise ValueError(
                f"Invalid weather feature dtype: {column}"
            )

        if not np.isfinite(
            values.dropna().to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Non-finite weather values: {column}"
            )

    missing_days = df_feature[weather_missing_columns]

    if missing_days.isna().any().any():
        raise ValueError("Missing weather quality indicators.")

    if (
        missing_days.lt(0).any().any()
        or missing_days.gt(30).any().any()
    ):
        raise ValueError(
            "Weather missing-day counts must be between 0 and 30."
        )

    if missing_days.mod(1).ne(0).any().any():
        raise ValueError(
            "Weather missing-day counts must be integers."
        )

    non_negative_weather = [
        "freeze_thaw_days_last_30d",
        "precip_mm_last_30d",
        "snow_cm_last_30d",
    ]

    for column in non_negative_weather:
        if df_feature[column].dropna().lt(0).any():
            raise ValueError(
                f"Negative weather measurement: {column}"
            )

    freeze_thaw = df_feature[
        "freeze_thaw_days_last_30d"
    ]

    available_freeze_thaw_days = (
        30 - df_feature[
            "freeze_thaw_missing_days_last_30d"
        ]
    )

    if freeze_thaw.dropna().mod(1).ne(0).any():
        raise ValueError(
            "Freeze-thaw counts must be integers."
        )

    if freeze_thaw.gt(available_freeze_thaw_days).any():
        raise ValueError(
            "Freeze-thaw counts exceed available days."
        )

    # -------------------------------------------------
    # 6. Weather availability consistency
    # -------------------------------------------------

    for measurement, missing_column in zip(
        weather_measurements,
        weather_missing_columns,
    ):
        fully_missing = df_feature[missing_column].eq(30)

        if not df_feature[measurement].isna().equals(
            fully_missing
        ):
            raise ValueError(
                f"Inconsistent weather availability: {measurement}"
            )

    # Weather features must be identical across sectors
    # sharing the same reference date.
    weather_variations = (
        df_feature.groupby("reference_date")[weather_columns]
        .nunique(dropna=False)
    )

    if weather_variations.gt(1).any().any():
        raise ValueError(
            "Inconsistent weather features across sectors."
        )

    # -------------------------------------------------
    # 7. Validation report
    # -------------------------------------------------

    return {
        "status": "PASS",
        "rows": len(df_feature),
        "columns": len(df_feature.columns),
        "predictor_columns": (
            len(expected_columns)
            - len(identifier_columns)
            - len(target_columns)
        ),
        "unique_sectors": int(
            df_feature["cell_id"].nunique()
        ),
        "reference_dates": int(reference_dates.nunique()),
        "first_reference": reference_dates.min().isoformat(),
        "last_reference": reference_dates.max().isoformat(),
        "duplicate_keys": 0,
        "target_positive": int(targets.eq(1).sum()),
        "target_negative": int(targets.eq(0).sum()),
        "target_positive_rate": float(targets.mean()),
        "temporal_missing_values": int(
            temporal.isna().sum().sum()
        ),
        "weather_missing_values": {
            column: int(df_feature[column].isna().sum())
            for column in weather_measurements
        },
    }




def save_feature_dataframe(
    df_feature: pd.DataFrame,
    geographic_context: pd.DataFrame,
    feature_checks: dict,
    geographic_checks: dict,
    output_dir: Path = FEATURE_OUTPUT_DIR,
    *,
    target_observation: dict | None = None,
) -> dict[str, Path]:
    """Persist validated feature engineering artifacts."""

    if feature_checks.get("status") != "PASS":
        raise ValueError(
            "Only validated feature datasets can be persisted."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_path = output_dir / "features.parquet"

    geographic_path = (
        output_dir / "geographic_context.parquet"
    )

    report_path = (
        output_dir / "validation_report.json"
    )

    validation_report = {
        "features": feature_checks,
        "geographic_context": geographic_checks,
    }
    if target_observation:
        validation_report["target_observation"] = target_observation

    df_feature.to_parquet(
        feature_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    geographic_context.to_parquet(
        geographic_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    report_path.write_text(
        json.dumps(
            validation_report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    return {
        "features": feature_path,
        "geographic_context": geographic_path,
        "validation_report": report_path,
    }





def print_historical_baseline(
    breaks_in_period: pd.DataFrame,
    pipe_cells: set[str],
) -> dict:
    history = breaks_in_period.loc[breaks_in_period["month"].dt.year.between(2016, 2023)]
    historical_counts = history.groupby("cell_id")["break_count"].sum()

    sector_ranking = (
        historical_counts
        .reindex(pd.Index(sorted(pipe_cells), name="cell_id"), fill_value=0)
        .reset_index()
        .sort_values(["break_count", "cell_id"], ascending=[False, True])
    )

    top_sector_count = ceil(len(sector_ranking) * 0.10)
    priority_cells = sector_ranking.head(top_sector_count)["cell_id"]

    print("\n=== Historical baseline: top 10% of sectors ===")
    print(f"Priority sectors: {top_sector_count:,} (ranked using breaks from 2016–2023)")
    print()
    print(f"{'Test year':<10} {'Captured breaks':>16} {'Total breaks':>13} {'Capture rate':>13}")

    years = []
    for year in (2024, 2025):
        year_breaks = breaks_in_period.loc[breaks_in_period["month"].dt.year.eq(year)]
        total = year_breaks["break_count"].sum()
        captured = year_breaks.loc[
            year_breaks["cell_id"].isin(priority_cells), "break_count"
        ].sum()

        rate = float(captured / total) if total else None
        displayed_rate = f"{rate:.1%}" if rate is not None else "N/A"
        print(f"{year:<10} {captured:>16,} {total:>13,} {displayed_rate:>13}")
        years.append({
            "year": year, "captured_breaks": int(captured),
            "observed_breaks": int(total), "capture_rate": rate,
        })

    return {"priority_sectors": top_sector_count, "years": years}



def main(output_dir: Path = FEATURE_OUTPUT_DIR) -> dict:
    """Build, validate and persist features; return results for verification."""
    grid = load_spatial_grid()

    gdf_hospitals_grid = assign_hospitals_to_grid(
        load_processed_data("hospitals"), grid
    )

    gdf_schools_grid = assign_schools_to_grid(
        load_processed_data("schools"), grid
    )

    df_weather = load_processed_data("weather")

    # Use the same approved sector population for the baseline and model.
    df_sectors = load_sector_summary()
    pipe_sector_ids = select_pipe_sectors(df_sectors, grid)
    geographic, geographic_checks = aggregate_geographic_features(
        df_sectors, gdf_hospitals_grid, gdf_schools_grid
    )
    print("\n=== CURRENT GEOGRAPHIC CONTEXT (not ML predictors) ===")
    print(json.dumps(geographic_checks, indent=2))

    # Load canonical break history from DVC
    df_break_history = pd.read_csv(
        PROJECT_ROOT
        / "data/pipeline/break_history/breaks_by_sector_month.csv",
        parse_dates=["month"]
    )

    df_break_history = df_break_history.loc[df_break_history["month"].ge(BREAK_HISTORY_FLOOR)]
    breaks_in_period = df_break_history.loc[
        df_break_history["month"].dt.year.between(2016, 2025)
    ]

    baseline = print_historical_baseline(breaks_in_period, pipe_sector_ids)


    target_observation = {}
    df_target = build_target_variable(
        grid, df_break_history, observation_metadata=target_observation
    )

    print("Unique sectors:", df_target["cell_id"].nunique())

    print(
        df_target.groupby(
            df_target["reference_date"].dt.year
        )["target_6m"].agg(
            observations="size",
            positive_targets="sum",
            positive_rate="mean"
        )
    )

    # Compare targets by pipe presence
    df_analysis = df_target.assign(
        has_pipe=df_target["cell_id"].isin(pipe_sector_ids)
    )

    summary = df_analysis.groupby("has_pipe").agg(
        sectors=("cell_id", "nunique"),
        observations=("target_6m", "size"),
        positive_targets=("target_6m", "sum"),
        positive_rate=("target_6m", "mean")
    )

    print(summary)

    # Select model targets for sectors with water infrastructure
    df_target_model = df_target.loc[
        df_target["cell_id"].isin(pipe_sector_ids)
    ].copy()

    print("\n=== MODEL TARGET SUMMARY ===")
    print("Sectors:", df_target_model["cell_id"].nunique())
    print("Observations:", len(df_target_model))
    print(df_target_model["target_6m"].value_counts())

    df_weather_features = aggregate_weather_features(
        df_weather, df_target_model["reference_date"].unique()
    )
    print_weather_summary(df_weather_features)

    df_temporal_features = build_temporal_features(df_break_history,df_target_model)
    temporal_columns = list(TEMPORAL_COLUMNS)
    windows = df_temporal_features[temporal_columns]
    temporal_checks = {
        "rows": len(df_temporal_features),
        "duplicate_keys": int(df_temporal_features.duplicated(["cell_id", "reference_date"]).sum()),
        "missing_values": int(windows.isna().sum().sum()),
        "negative_values": int(windows.lt(0).sum().sum()),
        "invalid_windows": int(windows.diff(axis=1).lt(0).any(axis=1).sum()),
    }
    print("\n=== TEMPORAL FEATURES VALIDATION ===")
    print(windows.describe())
    print(json.dumps(temporal_checks, indent=2))
    print("First observed break:", df_break_history["month"].min())
    print("First model reference:", df_target_model["reference_date"].min())

    df_feature = build_feature_dataframe(df_target_model, df_temporal_features, df_weather_features)
    df_neighbor_features = build_neighbor_features(df_break_history, df_target_model, grid)
    df_feature = append_neighbor_features(df_feature, df_neighbor_features)
    df_feature = append_diameter_feature(
        df_feature,
        load_sector_diameter(),
        grid,
    )

    feature_checks = validate_feature_dataframe(
        df_feature,
        df_target_model,
    )

    print("\n=== FEATURE DATAFRAME VALIDATION ===")
    print(json.dumps(feature_checks, indent=2))
    saved_files = save_feature_dataframe(
        df_feature=df_feature,
        geographic_context=geographic,
        feature_checks=feature_checks,
        geographic_checks=geographic_checks,
        output_dir=output_dir,
        target_observation=target_observation,
    )

    print("\n=== FEATURE ENGINEERING OUTPUTS ===")

    for name, path in saved_files.items():
        print(f"{name}: {path}")

    return {
        "grid_sectors": len(grid),
        "pipe_sector_ids": pipe_sector_ids,
        "baseline": baseline,
        "target": df_target_model,
        "target_observation": target_observation,
        "temporal": df_temporal_features,
        "temporal_checks": temporal_checks,
        "weather": df_weather_features,
        "weather_input": df_weather,
        "geographic_context": geographic,
        "geographic_checks": geographic_checks,
        "features": df_feature,
        "feature_checks": feature_checks,
    }




if __name__ == "__main__":
    main()
