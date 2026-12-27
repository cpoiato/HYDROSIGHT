"""Notebook 13. Refit the two preselected candidates without tuning on test data."""

import pandas as pd

from . import config, data_preparation, shared_search, training

PRIMARY = config.FINAL_PRIMARY
REFERENCE = config.FINAL_REFERENCE


def refit(panel, parameters, device, allow_fit):
    """Freeze feature order and use the verified development winners."""
    diameter = config.NOTEBOOK13_DIAMETER
    data_preparation.validate_dataset(panel, "V3", extra_features=[diameter])
    # Retain the historical panel order and supplied parameters for cache keys.
    base = panel.drop(columns=[*config.EXCLUDED_COLUMNS, *config.NOTEBOOK13_SPATIAL, diameter])
    models = {}
    for name in (PRIMARY, REFERENCE):
        family, study = name.split()
        columns = [*base.columns, *config.NOTEBOOK13_PANELS[study]]
        estimator, _ = shared_search.search_settings(family, len(columns), device)
        estimator.set_params(**parameters[name])
        models[name] = training.fit_or_load(
            estimator, panel[columns], panel[config.TARGET], name,
            version="V3", allow_fit=allow_fit, cache_group="nb13_final",
        )
    return models


def load_test(path, panel):
    """Apply the same sector diameter map and reject incomplete test panels."""
    dates = data_preparation.holdout_months()
    date, sector = config.REFERENCE_DATE, config.SECTOR_ID
    test = pd.read_parquet(path, filters=[(date, ">=", dates.min()), (date, "<=", dates.max())])
    diameter = config.NOTEBOOK13_DIAMETER
    mapping = panel[[sector, diameter]].drop_duplicates().set_index(sector)[diameter]
    if (not mapping.index.is_unique or test.duplicated(list(config.ROW_KEY)).any()
            or len(test) != len(mapping) * len(dates)
            or not test[date].isin(dates).all() or not test[sector].isin(mapping.index).all()):
        raise ValueError("Expected the exact development sectors in every test month.")
    test[diameter] = test[sector].map(mapping)
    return test


def coverage(test, ranked):
    """Count selected positive sector-months without a break in the prior five years."""
    keys = list(config.ROW_KEY)
    unseen = test.loc[test[config.TARGET].eq(1) & test.breaks_last_60m.eq(0), keys]
    hits = ranked.loc[ranked.selected].merge(unseen, on=keys, validate="many_to_one")
    counts = hits.groupby("candidate").size().reindex(ranked.candidate.unique(), fill_value=0)
    report = counts.to_frame("Captured without history")
    report["No-history positives"] = len(unseen)
    return report
