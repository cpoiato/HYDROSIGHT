"""HYDROSIGHT development evaluation using existing scores only.

Validation rows are sector-months. Annual event counts use only the configured
non-overlapping reference months. No estimator, cache or training is needed.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config

_SECTOR = config.SECTOR_ID
_DATE = config.REFERENCE_DATE
_TARGET = config.TARGET
_KEYS = ["fold", *config.ROW_KEY]
_COUNTS = ["tp", "fp", "fn", "tn", "selected", "tie_slots"]
_EVENTS = ["captured", "observed", "eligible", "outside_grid"]


def _fold_vectors(rows, predictions):
    """Pair scores by position, even when validation indices are nonconsecutive."""
    if set(predictions) != set(rows):
        raise ValueError("Validation folds do not match.")
    for fold, frame in rows.items():
        values = np.asarray(predictions[fold])
        if values.shape != (len(frame),) or not np.isfinite(values).all():
            raise ValueError(f"Fold {fold}: expected one finite score per row.")
        yield fold, frame, values


def _average_precision(target, scores):
    """Compute AP on all validation rows, before any selection."""
    return average_precision_score(target, scores)


def calculate_average_precision(y_val, probabilities, *, show_report=True):
    """Return AP fractions by fold and optionally print them as percentages."""
    results = {}
    for fold, target, scores in _fold_vectors(y_val, probabilities):
        results[fold] = _average_precision(target, scores)
        if show_report:
            print(f"Fold {fold} Average Precision (AP): {results[fold]:.2%}")
    return results


def prepare_prediction_results(df_val, probabilities):
    """Keep sector, date and target in validation order and attach predictions."""
    results = {}
    for fold, frame, values in _fold_vectors(df_val, probabilities):
        results[fold] = frame[list(config.EXCLUDED_COLUMNS)].assign(
            predicted_probability=values
        )
    return results


def select_top_sectors(prediction_results, budget=config.SELECTION_BUDGET):
    """Select up to the configured monthly budget per fold, breaking ties by ID."""
    results = {}
    for fold, frame in prediction_results.items():
        ranked = _rank_rows(frame, [_DATE], budget, "predicted_probability")
        results[fold] = ranked.loc[ranked["selected"], frame.columns].reset_index(drop=True)
    return results


def build_evaluation_inputs(df_val, df_scores, model_score_sources=None):
    """Combine baseline scores and candidate -> fold -> probability vectors.

    Each vector must follow the original df_val[fold] row order. Use only the
    folds and predictions from the same validation run.
    """
    validation = pd.concat([
        frame[list(config.EXCLUDED_COLUMNS)].assign(fold=fold)
        for fold, frame in df_val.items()
    ], ignore_index=True)

    columns = ["candidate", *_KEYS, "score"]
    tables = [df_scores.rename(columns={"baseline": "candidate"})[columns]]
    for name, predictions in (model_score_sources or {}).items():
        for fold, frame, values in _fold_vectors(df_val, predictions):
            tables.append(frame[list(config.ROW_KEY)].assign(
                candidate=name, fold=fold, score=values
            ))
    return validation, pd.concat(tables, ignore_index=True)


def _percent(numerator, denominator):
    return 100 * numerator / denominator.replace(0, np.nan)


def add_ranking_metrics(table):
    """Compute percentages from counts, including after annual aggregation."""
    table = table.copy()
    tp, fp, fn = table["tp"], table["fp"], table["fn"]
    table["precision_pct"] = _percent(tp, tp + fp)
    table["recall_pct"] = _percent(tp, tp + fn)
    table["f1_pct"] = _percent(2 * tp, 2 * tp + fp + fn)
    table["tie_pct"] = _percent(table["tie_slots"], table["selected"])
    return table


def _rank(validation, scores, budget):
    """Check the common validation population before ranking each candidate."""
    dates = pd.date_range(end=config.DEVELOPMENT_END, freq="MS",
                          periods=config.N_SPLITS * config.TEST_SIZE)
    fold_by_date = pd.Series(
        np.repeat(np.arange(1, config.N_SPLITS + 1), config.TEST_SIZE), index=dates
    )
    if (validation.isna().any().any()
            or validation.duplicated(list(config.ROW_KEY)).any()
            or not validation[_TARGET].isin([0, 1]).all()
            or validation[_SECTOR].nunique() != config.EXPECTED_SECTORS
            or len(validation) != len(dates) * config.EXPECTED_SECTORS
            or not validation[_DATE].map(fold_by_date).eq(validation["fold"]).all()):
        raise ValueError("Invalid validation population, calendar, folds or targets.")

    if (scores.isna().any().any()
            or scores.duplicated(["candidate", *_KEYS]).any()
            or not np.isfinite(scores["score"]).all()
            or not scores.groupby("candidate").size().eq(len(validation)).all()
            or not set(config.BASELINE_IDS).issubset(scores["candidate"].unique())):
        raise ValueError("Expected complete, unique, finite scores and all baselines.")

    ranked = scores.merge(validation, on=_KEYS, how="left", validate="many_to_one")
    if ranked[_TARGET].isna().any():
        raise ValueError("A score does not match any validation row.")

    return _rank_rows(ranked, ["candidate", _DATE], budget, config.RANK_COLUMNS[0])


def _rank_rows(frame, groups, budget, score_column):
    """Use the same monthly cutoff and tie order for models and baselines."""
    if not isinstance(budget, (int, np.integer)) or not 0 < budget <= config.EXPECTED_SECTORS:
        raise ValueError("Invalid selection budget.")

    ranked = frame.sort_values(
        groups + [score_column, *config.RANK_COLUMNS[1:]],
        ascending=[True] * len(groups) + list(config.RANK_ASCENDING), kind="stable"
    )
    ranked["rank"] = ranked.groupby(groups).cumcount() + 1
    ranked["selected"] = ranked["rank"].le(budget)
    return ranked


def _semester_events(validation, history, source_dates):
    """Reconcile every target and count all grid events once per semester."""
    history = history[[_SECTOR, "month", "break_count"]].copy()
    history["month"] = pd.to_datetime(history["month"], errors="raise")
    source_dates = pd.to_datetime(pd.Series(source_dates), errors="raise")
    counts = history["break_count"]
    if (history.isna().any().any() or source_dates.isna().any()
            or history.duplicated([_SECTOR, "month"]).any()
            or not history["month"].dt.is_month_start.all()
            or not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any()):
        raise ValueError("Invalid monthly break counts or source dates.")

    lookup = {}
    for reference, rows in validation.groupby(_DATE):
        end = reference + pd.DateOffset(months=config.FORECAST_HORIZON)
        window = history["month"].between(reference, end, inclusive="left")
        events = history.loc[window].groupby(_SECTOR)["break_count"].sum()
        eligible = events.reindex(rows[_SECTOR], fill_value=0)
        if not np.array_equal(eligible.gt(0).to_numpy(), rows[_TARGET].to_numpy()):
            raise ValueError(f"Target mismatch at {reference}.")

        if reference.month in config.EVALUATION_MONTHS:
            observed = int(events.sum())
            source_total = int(source_dates.between(reference, end, inclusive="left").sum())
            if source_total < observed:
                raise ValueError(f"Source total below grid count at {reference}.")
            lookup[reference] = (eligible, observed, source_total - observed)
    return lookup


def _monthly_results(ranked, lookup):
    results = []
    for (candidate, reference), group in ranked.groupby(["candidate", _DATE]):
        selected = group["selected"]
        positive = group[_TARGET].eq(1)
        cutoff = group.loc[selected, "score"].min()
        tied = group["score"].eq(cutoff)
        row = {
            "candidate": candidate, "fold": int(group["fold"].iloc[0]),
            _DATE: reference, "year": reference.year,
            "selected": int(selected.sum()),
            "tp": int((selected & positive).sum()),
            "fp": int((selected & ~positive).sum()),
            "fn": int((~selected & positive).sum()),
            "tn": int((~selected & ~positive).sum()),
            "tie_slots": int((selected & tied).sum()) if (tied & ~selected).any() else 0,
        }
        if reference in lookup:
            events, observed, outside = lookup[reference]
            row.update(
                captured=int(events.reindex(group.loc[selected, _SECTOR]).sum()),
                observed=observed, eligible=int(events.sum()), outside_grid=outside,
            )
        results.append(row)
    return add_ranking_metrics(pd.DataFrame(results))


def _aggregate(table, keys, columns):
    totals = table.groupby(keys, as_index=False)[columns].sum()
    return add_ranking_metrics(totals)


def _fold_results(monthly, ranked):
    keys = ["candidate", "fold"]
    folds = _aggregate(monthly, keys, _COUNTS)
    # Pool all validation rows within a fold, as in notebooks 11–13.
    ap = []
    for (candidate, fold), group in ranked.groupby(keys):
        y = group[_TARGET]
        score = 100 * _average_precision(y, group["score"]) if y.any() else np.nan
        ap.append((candidate, fold, score))
    metrics = pd.DataFrame(ap, columns=keys + ["average_precision_pct"])
    return folds.merge(metrics, on=keys, validate="one_to_one")


def _annual_results(monthly, budget):
    semesters = monthly.loc[monthly[_DATE].dt.month.isin(config.EVALUATION_MONTHS)]
    annual = _aggregate(semesters, ["candidate", "year"], _COUNTS + _EVENTS)
    expected = len(config.EVALUATION_MONTHS) * budget
    if (set(annual["year"]) != set(config.VALIDATION_YEARS)
            or not annual["selected"].eq(expected).all()):
        raise ValueError("Incomplete semester coverage or incorrect annual budget.")

    annual["capture_pct"] = _percent(annual["captured"], annual["observed"])
    annual["coverage_pct"] = _percent(annual["eligible"], annual["observed"])
    baselines = annual.loc[annual["candidate"].isin(config.BASELINE_IDS)]
    best = baselines.groupby("year")["capture_pct"].max()
    winners = baselines.loc[baselines["capture_pct"].eq(baselines["year"].map(best))]
    names = winners.groupby("year")["candidate"].agg(lambda ids: ", ".join(sorted(ids)))
    annual["best_baseline"] = annual["year"].map(names)
    annual["best_baseline_capture_pct"] = annual["year"].map(best)
    annual["gain_vs_best_baseline_pp"] = annual["capture_pct"] - annual["best_baseline_capture_pct"]
    return annual


def evaluate_candidates(validation, scores, history, source_dates,
                        budget=config.SELECTION_BUDGET):
    """Return ranked rows, monthly metrics, fold diagnostics and annual metrics.

    history must cover all grid sectors through OUTCOMES_END. source_dates
    contains one date per source event, including events outside the grid.
    """
    validation = validation[[*_KEYS, _TARGET]].copy()
    scores = scores[["candidate", *_KEYS, "score"]].copy()
    for table in (validation, scores):
        table[_DATE] = pd.to_datetime(table[_DATE], errors="raise").astype("datetime64[ns]")
    ranked = _rank(validation, scores, budget)
    lookup = _semester_events(validation, history, source_dates)
    monthly = _monthly_results(ranked, lookup)
    return ranked, monthly, _fold_results(monthly, ranked), _annual_results(monthly, budget)


def build_performance_summary(fold_summary, annual=None):
    """Keep the original fold summary, optionally adding annual capture results."""
    labels = {
        "average_precision_pct": "Average Precision (%)",
        "recall_pct": "Recall@Top10% (%)",
        "precision_pct": "Precision@Top10% (%)",
        "f1_pct": "F1@Top10% (%)",
        "tie_pct": "Selection from Ties (%)",
    }
    summary = fold_summary.groupby("candidate")[list(labels)].mean().rename(columns=labels)
    if annual is None:
        return summary.sort_values("Average Precision (%)", ascending=False)

    years = annual.pivot(index="candidate", columns="year", values="capture_pct")
    years = years.loc[:, list(config.VALIDATION_YEARS)]
    summary = summary.join(years)
    summary["Mean Annual Capture (%)"] = years.mean(axis=1, skipna=False)
    summary["Minimum Annual Capture (%)"] = years.min(axis=1, skipna=False)
    totals = annual.groupby("candidate")[["captured", "observed"]].sum()
    summary["Captured Breaks"] = totals["captured"]
    summary["Observed Breaks"] = totals["observed"]
    summary["Total Capture (%)"] = _percent(totals["captured"], totals["observed"])
    return summary.sort_values("Mean Annual Capture (%)", ascending=False, kind="stable")


def evaluate_acceptance_criteria(annual):
    """Check yearly numerical targets only. Missing values remain undecidable.

    These development diagnostics do not establish source completeness or
    authorize deployment. Apply official thresholds only at the configured budget.
    """
    expected = config.SELECTION_BUDGET * len(config.EVALUATION_MONTHS)
    if not annual["selected"].eq(expected).all():
        raise ValueError("Official thresholds require the configured selection budget.")
    result = annual.copy()
    checks = []
    for metric, threshold in config.ANNUAL_THRESHOLDS.items():
        name = f"{metric}_met"
        result[name] = result[metric].astype("Float64").ge(threshold)
        checks.append(name)
    result["all_targets_met"] = result[checks].all(axis=1).astype("boolean")
    result.loc[result[checks].isna().any(axis=1), "all_targets_met"] = pd.NA
    return result
