"""Validate HYDROSIGHT development data and build monthly cross-validation folds."""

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
    if version == "V3":
        expected.update(config.SPATIAL_FEATURES)

    if extras.intersection(expected) or extras.intersection(config.EXCLUDED_COLUMNS):
        raise ValueError("Experimental predictors must be new columns.")
    expected.update(extras)
    if predictors != expected:
        raise ValueError(
            f"{version} predictor mismatch. Missing: {sorted(expected - predictors)}. "
            f"Unexpected: {sorted(predictors - expected)}."
        )

    keys = list(config.ROW_KEY)
    if df_feature[keys].isna().any().any() or df_feature.duplicated(keys).any():
        raise ValueError("Sector and reference date pairs must be complete and unique.")
    if not df_feature[config.TARGET].isin([0, 1]).all():
        raise ValueError("The target must contain only 0 and 1.")

    dates = df_feature[config.REFERENCE_DATE]
    calendar = dates.drop_duplicates().sort_values().reset_index(drop=True)
    months = pd.date_range(config.DEVELOPMENT_START, config.DEVELOPMENT_END, freq="MS")
    if not calendar.isin(months).all() or len(calendar) != len(months):
        raise ValueError("Expected every development month start and no other dates.")

    if (df_feature[config.SECTOR_ID].nunique() != config.EXPECTED_SECTORS
            or not dates.value_counts().eq(config.EXPECTED_SECTORS).all()):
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


def prepare_temporal_folds(df_feature, version=None, *, extra_features=()):
    """Return the twelve notebook outputs in their original order.

    CV indices are positions in x_development. Fold tables retain the input
    index and row order so predictions remain aligned with sector records.
    """
    df_development = validate_dataset(df_feature, version, extra_features=extra_features)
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

    split = TimeSeriesSplit(**config.CV_PARAMS)
    horizon = pd.DateOffset(months=config.FORECAST_HORIZON)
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

    return (
        df_development, df_development_data, x_development, y_development,
        df_train, df_val, x_train, y_train, x_val, y_val,
        cv_folds, validation_months,
    )


def validate_break_history(history):
    """Return monthly physical counts with one row per recorded sector-month."""
    history = history[[config.SECTOR_ID, "month", "break_count"]].copy()
    history["month"] = pd.to_datetime(history["month"], errors="raise")
    counts = history["break_count"]
    if (history.isna().any().any()
            or history.duplicated([config.SECTOR_ID, "month"]).any()
            or not history["month"].dt.is_month_start.all()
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
