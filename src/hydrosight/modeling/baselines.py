"""Build HYDROSIGHT baseline scores for the shared notebook evaluator."""

import numpy as np
import pandas as pd

from . import config


def _baseline_score(rows, past, reference, rule):
    """Reuse validated predictors when available, otherwise use past events."""
    sectors = rows[config.SECTOR_ID]

    if rule["method"] == "count":
        if "months" in rule:
            months = rule["months"]
            column = f"breaks_last_{months}m"
            start = reference - pd.DateOffset(months=months)
        else:
            start = pd.Timestamp(rule["start"])
            column = f"breaks_since_{start.year}"

        if column in rows:
            return rows[column]

        window = past.loc[past["month"] >= start]
        counts = window.groupby(config.SECTOR_ID)["break_count"].sum()
        return sectors.map(counts).fillna(0)

    if rule["method"] == "inverse_months_since_last_break":
        if "break_recency_score" in rows:
            return rows["break_recency_score"]

        history = past.loc[past["month"] >= pd.Timestamp(rule["start"])]
        last_break = sectors.map(history.groupby(config.SECTOR_ID)["month"].max())
        months = (
            (reference.year - last_break.dt.year) * 12
            + reference.month - last_break.dt.month
        )
        return (1.0 / months).fillna(rule["no_history_score"])

    raise ValueError(f"Unknown baseline method: {rule['method']}")


def build_baseline_scores(df_val, df_history):
    """Return one score per baseline, fold, sector and validation month.

    df_val is the validation dictionary returned by prepare_temporal_folds.
    df_history contains monthly counts by sector, starting at HISTORY_START.
    Only positive counts strictly before the reference month represent events.
    The target is carried through for notebook compatibility, never used to score.
    """
    sector = config.SECTOR_ID
    date = config.REFERENCE_DATE
    keys = [*config.ROW_KEY, config.TARGET]
    history = df_history[[sector, "month", "break_count"]].copy()
    history["month"] = pd.to_datetime(history["month"], errors="raise")

    if history.isna().any().any() or history["break_count"].lt(0).any():
        raise ValueError("Missing history values or negative break counts.")
    if not history["month"].dt.is_month_start.all():
        raise ValueError("Historical months must start on the first day of the month.")
    if history.duplicated([sector, "month"]).any():
        raise ValueError("Expected one historical count per sector and month.")

    history = history.loc[
        history["month"].ge(pd.Timestamp(config.HISTORY_START))
        & history["break_count"].gt(0)
    ]
    if history.empty:
        raise ValueError("No recorded breaks in the configured history.")

    tables = []
    for fold, validation in df_val.items():
        if validation.empty or validation[date].isna().any():
            raise ValueError(f"Missing validation dates in fold {fold}.")
        for reference, rows in validation.groupby(date, sort=True):
            if len(rows) != config.EXPECTED_SECTORS or rows[sector].nunique() != len(rows):
                raise ValueError(f"Invalid sector population for fold {fold}, {reference}.")

            past = history.loc[history["month"] < reference]
            data = rows[keys].copy()
            data["fold"] = fold
            for name, rule in config.BASELINES.items():
                data[name] = _baseline_score(rows, past, reference, rule)

            tables.append(data.melt(
                id_vars=keys + ["fold"],
                value_vars=list(config.BASELINE_IDS),
                var_name="baseline",
                value_name="score",
            ))

    if not tables:
        raise ValueError("No validation folds supplied.")
    scores = pd.concat(tables, ignore_index=True)
    values = scores["score"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Baseline scores must be finite and non-negative.")
    return scores
