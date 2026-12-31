"""Validate HYDROSIGHT panels and build historical or operational monthly folds."""

import json
from collections import namedtuple
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from . import config


def load_development_data(feature_path):
    """Read only development references from the versioned features.parquet."""
    return pd.read_parquet(
        feature_path,
        filters=[
            (config.REFERENCE_DATE, ">=", pd.Timestamp(config.DEVELOPMENT_START)),
            (config.REFERENCE_DATE, "<=", pd.Timestamp(config.DEVELOPMENT_END)),
        ],
    )


def validate_dataset(df_feature, version=None, *, extra_features=()):
    """Check the development panel and return its sorted monthly calendar.

    Pass the base version and explicitly list any experimental predictors.
    When omitted, the version is inferred from the base predictor count.
    """
    return _validate_dataset(
        df_feature, version, extra_features=extra_features,
        months=pd.date_range(config.DEVELOPMENT_START, config.DEVELOPMENT_END, freq="MS"),
        expected_sectors=config.EXPECTED_SECTORS,
    )


def _validate_dataset(df_feature, version=None, *, extra_features=(), months, expected_sectors):
    """Shared panel validation; the caller supplies the calendar and population."""
    if not df_feature.columns.is_unique:
        raise ValueError("Duplicate column names.")

    missing = set(config.EXCLUDED_COLUMNS) - set(df_feature.columns)
    if missing:
        raise ValueError(f"Missing identifiers or target: {sorted(missing)}")

    predictors = set(df_feature.columns) - set(config.EXCLUDED_COLUMNS)
    extras = set(extra_features)
    if version is None:
        count = len(predictors - extras)
        version = next((v for v, n in config.N_FEATURES.items() if n == count), None)
    if version not in config.N_FEATURES:
        raise ValueError("Unknown dataset version. Check the version and extra_features.")

    windows = config.HISTORICAL_WINDOWS[version]
    expected = {f"breaks_last_{m}m" for m in windows}
    expected.update(config.WEATHER_GROUP)
    if version in ("V3", "V4"):
        expected.update(config.SPATIAL_FEATURES)
    if version == "V4":
        expected.update(config.V4_BLOCKS)

    if extras.intersection(expected) or extras.intersection(config.EXCLUDED_COLUMNS):
        raise ValueError("Experimental predictors must be new columns.")
    expected.update(extras)
    if predictors != expected:
        raise ValueError(
            f"{version} predictor mismatch. Missing: {sorted(expected - predictors)}. "
            f"Unexpected: {sorted(predictors - expected)}."
        )

    if version == "V4":
        for name in config.V4_BLOCKS:
            values = df_feature[name]
            if not pd.api.types.is_integer_dtype(values) or values.isna().any() or values.lt(0).any():
                raise ValueError(f"Invalid historical counts in {name}.")

    keys = list(config.ROW_KEY)
    if df_feature[keys].isna().any().any() or df_feature.duplicated(keys).any():
        raise ValueError("Sector and reference date pairs must be complete and unique.")
    if not df_feature[config.TARGET].isin([0, 1]).all():
        raise ValueError("The target must contain only 0 and 1.")

    dates = df_feature[config.REFERENCE_DATE]
    calendar = dates.drop_duplicates().sort_values().reset_index(drop=True)
    if not calendar.isin(months).all() or len(calendar) != len(months):
        raise ValueError("Expected every development month start and no other dates.")

    if (df_feature[config.SECTOR_ID].nunique() != expected_sectors
            or not dates.value_counts().eq(expected_sectors).all()):
        raise ValueError("Every reference month must contain the same eligible sectors.")

    if set(config.SPATIAL_FEATURES).issubset(predictors):
        short, long = config.SPATIAL_FEATURES
        counts = df_feature[[short, long]]
        if (counts.isna().any().any()
                or not all(pd.api.types.is_integer_dtype(t) for t in counts.dtypes)
                or (counts[short] < 0).any()
                or (counts[short] > counts[long]).any()):
            raise ValueError("Invalid neighboring break counts.")

    return calendar.to_frame()


# Preserve tuple unpacking and indices used by historical notebooks.
TemporalFolds = namedtuple("TemporalFolds", (
    "months development x_development y_development train validation "
    "x_train y_train x_val y_val cv_folds validation_months"
))


def prepare_temporal_folds(df_feature, version=None, *, extra_features=()):
    """Return the twelve notebook outputs in their original order.

    CV indices are positions in x_development. Fold tables retain the input
    index and row order so predictions remain aligned with sector records.
    """
    df_development = validate_dataset(df_feature, version, extra_features=extra_features)
    return _prepare_temporal_folds(
        df_feature, df_development, cv_params=config.CV_PARAMS, horizon_months=config.FORECAST_HORIZON,
    )


def _prepare_temporal_folds(df_feature, df_development, *, cv_params, horizon_months):
    """Construct the same fold contract for either calendar without sorting input rows."""
    df_development_data = df_feature.reset_index(drop=True)
    dates = df_development_data[config.REFERENCE_DATE]
    months = df_development[config.REFERENCE_DATE]

    def split_xy(frame):
        return frame.drop(columns=list(config.EXCLUDED_COLUMNS)), frame[config.TARGET]

    x_development, y_development = split_xy(df_development_data)
    df_train, df_val = {}, {}
    x_train, y_train = {}, {}
    x_val, y_val = {}, {}
    validation_months = {}
    cv_folds = []

    split = TimeSeriesSplit(**cv_params)
    horizon = pd.DateOffset(months=horizon_months)
    for fold, (train_idx, val_idx) in enumerate(split.split(months), start=1):
        train_dates = months.iloc[train_idx]
        val_dates = months.iloc[val_idx]
        if train_dates.max() + horizon > val_dates.min():
            raise ValueError(f"Fold {fold}: training and validation targets overlap.")

        train_rows = np.flatnonzero(dates.isin(train_dates))
        val_rows = np.flatnonzero(dates.isin(val_dates))
        cv_folds.append((train_rows, val_rows))
        validation_months[fold] = val_dates

        df_train[fold] = df_feature.iloc[train_rows]
        df_val[fold] = df_feature.iloc[val_rows]
        x_train[fold], y_train[fold] = split_xy(df_train[fold])
        x_val[fold], y_val[fold] = split_xy(df_val[fold])

    return TemporalFolds(
        df_development, df_development_data, x_development, y_development,
        df_train, df_val, x_train, y_train, x_val, y_val,
        cv_folds, validation_months,
    )


@dataclass(frozen=True)
class OperationalCalendar:
    """Validated reference bounds from the canonical feature artifacts."""

    first_reference: pd.Timestamp
    last_valid_reference: pd.Timestamp
    observation_end_month: pd.Timestamp
    last_observed_month: pd.Timestamp
    source_snapshot_utc: str
    coverage_status: str
    cutoff_policy: str
    horizon_months: int
    sector_count: int

    @property
    def months(self):
        return pd.date_range(self.first_reference, self.last_valid_reference, freq="MS")

    @property
    def cv_params(self):
        # Keep the existing scientific split policy, not its historical dates.
        return {**config.CV_PARAMS, "gap": self.horizon_months - 1}

    @property
    def selection_budget(self):
        return ceil(self.sector_count * config.TOP_PERCENTAGE)


def _report_month(value, name):
    """Parse the exact YYYY-MM format used by target_observation."""
    try:
        if not isinstance(value, str):
            raise ValueError
        month = pd.Period(value, freq="M")
        if str(month) != value:
            raise ValueError
        return month.to_timestamp()
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Invalid target observation month: {name}.") from None


def build_operational_calendar(df_feature, validation_report):
    """Validate the canonical V3 panel against the persisted observation metadata.

    This does not resolve a new snapshot or calculate a new cutoff. The
    feature-engineering report is the authority; the panel must match it.
    Historical holdout dates are not an operational independent test.
    """
    if not isinstance(validation_report, dict):
        raise ValueError("Expected a feature validation report.")
    report = validation_report.get("features")
    observation = validation_report.get("target_observation")
    if not isinstance(report, dict) or report.get("status") != "PASS":
        raise ValueError("A passing feature validation report is required.")
    if not isinstance(observation, dict):
        raise ValueError("Target observation metadata is required.")

    horizon = observation.get("horizon_months")
    if type(horizon) is not int or horizon != config.FORECAST_HORIZON:
        raise ValueError("Target observation horizon does not match the model target.")
    last_reference = _report_month(observation.get("last_valid_reference"), "last_valid_reference")
    observation_end = _report_month(observation.get("observation_end_month"), "observation_end_month")
    last_observed = _report_month(observation.get("last_observed_month"), "last_observed_month")
    if last_reference + pd.DateOffset(months=horizon - 1) != observation_end:
        raise ValueError("Last valid reference does not match the observation horizon.")

    snapshot = observation.get("source_snapshot_utc")
    try:
        stamp = datetime.strptime(snapshot, "%Y%m%dT%H%M%SZ")
        if stamp.strftime("%Y%m%dT%H%M%SZ") != snapshot:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("Invalid source snapshot UTC.") from None
    if (observation.get("coverage_status") != "provisional"
            or not isinstance(observation.get("cutoff_policy"), str)
            or not observation["cutoff_policy"]):
        raise ValueError("Expected provisional target observation provenance.")
    if observation_end >= last_observed or observation_end >= pd.Timestamp(stamp).to_period("M").to_timestamp():
        raise ValueError("Observation end exceeds the conservative source bounds.")

    if df_feature.empty or not set(config.EXCLUDED_COLUMNS).issubset(df_feature.columns):
        raise ValueError("The canonical feature panel is empty or missing required identifiers.")
    if not df_feature.columns.is_unique:
        raise ValueError("Duplicate column names.")
    dates = df_feature[config.REFERENCE_DATE]
    if (not pd.api.types.is_datetime64_any_dtype(dates)
            or dates.dt.tz is not None or dates.isna().any()
            or not dates.dt.is_month_start.all() or not dates.eq(dates.dt.normalize()).all()):
        raise ValueError("Expected non-null, timezone-naive monthly reference dates.")

    first_reference = dates.min()
    if dates.max() != last_reference:
        raise ValueError("Feature dates do not end at the reported last valid reference.")
    sector_count = df_feature[config.SECTOR_ID].nunique()
    if sector_count <= 0:
        raise ValueError("No eligible sectors in the canonical feature panel.")
    calendar = OperationalCalendar(
        first_reference=first_reference,
        last_valid_reference=last_reference,
        observation_end_month=observation_end,
        last_observed_month=last_observed,
        source_snapshot_utc=snapshot,
        coverage_status=observation["coverage_status"],
        cutoff_policy=observation["cutoff_policy"],
        horizon_months=horizon,
        sector_count=sector_count,
    )
    _validate_operational_panel(df_feature, calendar)

    # Reject a stale or mismatched report, including a changed sector population.
    actual = {
        "rows": len(df_feature),
        "columns": len(df_feature.columns),
        "predictor_columns": len(df_feature.columns) - len(config.EXCLUDED_COLUMNS),
        "unique_sectors": sector_count,
        "reference_dates": len(calendar.months),
        "first_reference": first_reference.isoformat(),
        "last_reference": last_reference.isoformat(),
        "duplicate_keys": 0,
        "target_positive": int(df_feature[config.TARGET].eq(1).sum()),
        "target_negative": int(df_feature[config.TARGET].eq(0).sum()),
    }
    for key, value in actual.items():
        if report.get(key) != value:
            raise ValueError(f"Feature validation report mismatch: {key}.")

    params = calendar.cv_params
    minimum_months = params["n_splits"] * params["test_size"] + params["gap"] + 1
    if len(calendar.months) < minimum_months:
        raise ValueError(f"Insufficient mature history: need at least {minimum_months} months.")
    return calendar


def _validate_operational_panel(df_feature, calendar):
    """Apply the canonical V3-plus-diameter contract on a dynamic population."""
    return _validate_dataset(
        df_feature, "V3", extra_features=(config.NOTEBOOK13_DIAMETER,),
        months=calendar.months, expected_sectors=calendar.sector_count,
    )


def load_operational_data(feature_path, report_path=None):
    """Read the full mature feature panel and its adjacent validation report."""
    if report_path is None:
        report_path = Path(feature_path).with_name("validation_report.json")
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    panel = pd.read_parquet(feature_path)
    return panel, build_operational_calendar(panel, report)


def load_catboost_forecast():
    """Read the current checkout's processed snapshot for predict_approved."""
    from hydrosight.features import feature_engineering as features

    pipeline = features.PROJECT_ROOT / "data/pipeline"
    mature, calendar = load_operational_data(pipeline / "feature_engineering/features.parquet")
    history = pd.read_csv(pipeline / "break_history/breaks_by_sector_month.csv", parse_dates=["month"])
    return prepare_catboost_forecast(
        calendar, history, features.load_processed_data("weather"),
        features.load_sector_summary(), features.load_spatial_grid(),
        expected_ids=set(mature[config.SECTOR_ID]),
    )


def prepare_catboost_forecast(calendar, history, weather, sectors, grid, *, expected_ids):
    """Build the unlabeled month immediately after the validated observation cutoff.

    Supply the OperationalCalendar and processed inputs from the same snapshot.
    Coverage remains provisional. The forecast does not confirm future outcomes.
    """
    from hydrosight.features import feature_engineering as features
    from hydrosight.features.feature_engineering_v4 import build_v4

    if (calendar.horizon_months != config.FORECAST_HORIZON
            or calendar.sector_count != config.EXPECTED_SECTORS
            or calendar.observation_end_month != calendar.last_valid_reference
            + pd.DateOffset(months=config.FORECAST_HORIZON - 1)):
        raise ValueError("Forecast calendar differs from the validated protocol.")
    reference = calendar.observation_end_month + pd.offsets.MonthBegin()
    ids = features.select_pipe_sectors(sectors, grid)
    if len(ids) != calendar.sector_count or ids != expected_ids:
        raise ValueError("Forecast population differs from the operational calendar.")
    keys = pd.DataFrame({config.SECTOR_ID: sorted(ids), config.REFERENCE_DATE: reference})

    dates = pd.to_datetime(history["month"], errors="raise")
    if dates.isna().any() or dates.max() != calendar.last_observed_month:
        raise ValueError("Break history does not match the calendar's last observed month.")
    past = validate_break_history(history.loc[
        dates.between(features.BREAK_HISTORY_FLOOR, reference, inclusive="left")
    ])
    if not past.cell_id.isin(grid.cell_id).all():
        raise ValueError("Break history contains sectors outside the grid.")

    daily = pd.to_datetime(weather["date"], errors="raise")
    window = daily.between(reference - pd.Timedelta(days=config.WEATHER_DAYS),
                           reference, inclusive="left")
    climate = features.aggregate_weather_features(weather.loc[window], [reference])
    if not np.isfinite(climate[list(config.WEATHER_GROUP)].to_numpy()).all():
        raise ValueError("Incomplete weather predictors for the forecast month.")
    temporal = features.build_temporal_features(past, keys)
    neighbors = features.build_neighbor_features(past, keys, grid)
    panel = features.build_feature_dataframe(keys, temporal, climate)
    panel = features.append_neighbor_features(panel, neighbors)
    enriched = build_v4(panel, past)
    columns = config.final_candidate_features(config.OPERATIONAL_CATBOOST)
    return enriched.loc[:, [*config.ROW_KEY, *columns]]


def prepare_operational_folds(df_feature, calendar):
    """Return the existing twelve-item fold contract on the operational calendar."""
    months = _validate_operational_panel(df_feature, calendar)
    return _prepare_temporal_folds(
        df_feature, months, cv_params=calendar.cv_params, horizon_months=calendar.horizon_months,
    )


def validate_break_history(history):
    """Return monthly physical counts with one row per recorded sector-month."""
    history = history[[config.SECTOR_ID, "month", "break_count"]].copy()
    history["month"] = pd.to_datetime(history["month"], errors="raise")
    counts = history["break_count"]
    # The lag joins use exact midnight keys. Never truncate or silently drop a count.
    months = history["month"]
    if (history.isna().any().any()
            or history.duplicated([config.SECTOR_ID, "month"]).any()
            or not months.dt.is_month_start.all() or not months.eq(months.dt.normalize()).all()
            or not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any()):
        raise ValueError("Invalid monthly break counts.")
    return history


def load_break_history(path, *, through=config.OUTCOMES_END):
    """Load history through the requested outcome month."""
    history = validate_break_history(pd.read_csv(path))
    return history.loc[history["month"].between(config.HISTORY_START, through)].copy()


def load_source_dates(path, *, through=config.OUTCOMES_END):
    """Keep one date per source event including events outside the grid."""
    dates = pd.to_datetime(pd.read_json(path, lines=True)["break_date"], errors="raise")
    if dates.isna().any():
        raise ValueError("Missing source event dates.")
    end = pd.Timestamp(through) + pd.offsets.MonthBegin(1)
    return dates.loc[dates.between(config.HISTORY_START, end, inclusive="left")].copy()


def holdout_months():
    """Use only full forecast windows inside the test period."""
    stop = pd.Timestamp(config.TEST_END) + pd.Timedelta(days=1)
    horizon = pd.DateOffset(months=config.FORECAST_HORIZON)
    start = pd.Timestamp(config.TEST_START)
    if pd.Timestamp(config.DEVELOPMENT_END) + horizon > start or stop > pd.Timestamp(config.RESERVE_START):
        raise ValueError("Forecast windows overlap development or reserve.")
    return pd.date_range(start, stop - horizon, freq="MS")


def v4_predictors(panel, model_name):
    """Select the approved Notebook 14 inputs in their original order."""
    validate_dataset(panel, version="V4")
    horizon = config.V4_HISTORY[model_name]
    excluded = set(config.EXCLUDED_COLUMNS)
    if horizon == 120:
        excluded.add("breaks_121_192m")
    return [column for column in panel if column not in excluded]
