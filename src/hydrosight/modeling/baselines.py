"""Build HYDROSIGHT baseline scores for the shared notebook evaluator."""

import numpy as np
import pandas as pd

from . import config
from .data_preparation import validate_break_history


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

    if rule["method"] in {"linear_decay", "exponential_decay"}:
        window = int(rule["months"])
        recent = past.loc[past.month.ge(reference - pd.DateOffset(months=window))].copy()
        lag = (reference.year - recent.month.dt.year) * 12 + reference.month - recent.month.dt.month
        if rule["method"] == "linear_decay":
            weights = (window + 1 - lag) / window
        else:
            half_life = float(rule["half_life_months"])
            if not np.isfinite(half_life) or half_life <= 0:
                raise ValueError("Invalid decay half-life.")
            weights = np.exp2(-(lag - 1) / half_life)
        # Preserve the historical compensated sum at tied monthly cutoffs.
        # GroupBy.sum can round the same events differently across pandas versions.
        ids = recent[config.SECTOR_ID]
        running = (recent.break_count * weights).groupby(ids).cumsum()
        weighted = running.groupby(ids).last()
        return sectors.map(weighted).fillna(0.)

    raise ValueError(f"Unknown baseline method: {rule['method']}")


# Additional comparison rules are deliberately not added to BASELINE_IDS:
# historical notebooks and their cached B01–B04 results remain compatible.
COMPARISON_RULES = {
    **config.BASELINES,
    "B05": {"method": "linear_decay", "months": 60},
    "B06": {"method": "exponential_decay", "months": 60, "half_life_months": 12},
}


def build_baseline_scores(df_val, df_history):
    """Return one score per baseline, fold, sector and validation month.

    df_val is the validation dictionary returned by prepare_temporal_folds.
    df_history contains monthly counts by sector, starting at HISTORY_START.
    Only positive counts strictly before the reference month represent events.
    The target is carried through for notebook compatibility, never used to score.
    """
    return _build_baseline_scores(df_val, df_history, config.BASELINES, config.EXPECTED_SECTORS)


def build_operational_baseline_scores(df_val, df_history, calendar):
    """Score the six fixed comparison rules on the operational population."""
    return _build_baseline_scores(df_val, df_history, COMPARISON_RULES, calendar.sector_count)


def _build_baseline_scores(df_val, df_history, rules, expected_sectors):
    sector = config.SECTOR_ID
    date = config.REFERENCE_DATE
    keys = [*config.ROW_KEY, config.TARGET]
    history = validate_break_history(df_history)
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
            if len(rows) != expected_sectors or rows[sector].nunique() != len(rows):
                raise ValueError(f"Invalid sector population for fold {fold}, {reference}.")

            past = history.loc[history["month"] < reference]
            data = rows[keys].copy()
            data["fold"] = fold
            for name, rule in rules.items():
                data[name] = _baseline_score(rows, past, reference, rule)

            tables.append(data.melt(
                id_vars=keys + ["fold"],
                value_vars=list(rules),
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


def historical_baseline(df_val):
    """Return B02 scores from the validated lookback feature in validation order."""
    months = config.BASELINES["B02"]["months"]
    column = f"breaks_last_{months}m"
    scores = {}
    for fold, frame in df_val.items():
        values = frame[column].to_numpy(copy=True)
        if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f"Fold {fold}: invalid historical counts.")
        scores[fold] = values
    return scores
