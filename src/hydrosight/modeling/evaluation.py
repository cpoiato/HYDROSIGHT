"""HYDROSIGHT ranking evaluation using existing scores only.

Validation rows are sector-months. Annual event counts use only the configured
non-overlapping reference months. No estimator, cache or training is needed.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config
from .data_preparation import holdout_months, validate_break_history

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


def rank_predictions(df_results, candidate="Model", *, budget=config.SELECTION_BUDGET):
    """Rank one model's sector-months without requiring baselines or event data."""
    if not df_results or any(frame.empty for frame in df_results.values()):
        raise ValueError("Provide at least one validation fold.")
    rows = pd.concat([
        frame[[*config.EXCLUDED_COLUMNS, "predicted_probability"]].assign(fold=fold)
        for fold, frame in df_results.items()
    ], ignore_index=True).rename(columns={"predicted_probability": "score"})
    rows[_DATE] = pd.to_datetime(rows[_DATE], errors="raise").astype("datetime64[ns]")
    if (rows.isna().any().any() or rows.duplicated(list(config.ROW_KEY)).any()
            or not rows[_TARGET].isin([0, 1]).all()
            or not np.isfinite(rows["score"]).all()
            or rows.groupby(_DATE)["fold"].nunique().gt(1).any()):
        raise ValueError("Expected unique sector-months, binary targets and finite scores.")
    return _rank_rows(rows.assign(candidate=candidate), ["candidate", _DATE], budget, "score")


def calculate_ranking_metrics(df_results, candidate="Model"):
    """Return AP, precision, recall, F1, ties and confusion counts per fold (0–100)."""
    ranked = rank_predictions(df_results, candidate)
    return _fold_results(_monthly_results(ranked, {}), ranked)


def calculate_monthly_metrics(df_results, candidate="Model"):
    """Return a row of selection counts and percentages for each reference month."""
    return _monthly_results(rank_predictions(df_results, candidate), {})


def _check_selection(df_results, df_top10, ranked):
    if set(df_results) != set(df_top10):
        raise ValueError("Validation and selection folds do not match.")
    # Verify membership, not just totals. A stale selection can have the same size.
    keys = list(config.ROW_KEY)
    for fold, frame in df_top10.items():
        expected = ranked.loc[ranked["fold"].eq(fold) & ranked["selected"]]
        actual = frame[keys + [_TARGET]].copy()
        actual[_DATE] = pd.to_datetime(actual[_DATE]).astype("datetime64[ns]")
        expected = expected.set_index(keys)[_TARGET].sort_index()
        actual = actual.set_index(keys)[_TARGET].sort_index()
        if not actual.index.equals(expected.index) or not np.array_equal(actual, expected):
            raise ValueError(f"Fold {fold}: selection does not match the monthly Top 10%.")


def _selection_metric(df_results, df_top10, metric, label, verbose):
    ranked = rank_predictions(df_results)
    if df_top10 is not None:
        _check_selection(df_results, df_top10, ranked)
    totals = _aggregate(_monthly_results(ranked, {}), ["fold"], _COUNTS)
    results = {}
    for row in totals.itertuples():
        value = getattr(row, metric) / 100
        results[row.fold] = value
        if verbose:
            print(f"Fold {row.fold}:")
            print(f"Total positives: {row.tp + row.fn}")
            print(f"Captured positives: {row.tp}")
            print(f"Selected observations: {row.selected}")
            formatted = "N/A" if pd.isna(value) else f"{value:.2%}"
            print(f"{label}@Top10%: {formatted}\n")
    return results


def calculate_recall_top10(df_results, df_top10=None, verbose=True):
    """Return captured / actual positives per fold, NaN if no positives exist."""
    return _selection_metric(df_results, df_top10, "recall_pct", "Recall", verbose)


def mean_recall_top10(recall):
    """Score a complete temporal experiment without ignoring undefined folds."""
    if set(recall) != set(range(1, config.N_SPLITS + 1)):
        raise ValueError("Provide every configured validation fold.")
    values = np.asarray(list(recall.values()), dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Each fold needs a defined recall fraction between 0 and 1.")
    return float(values.mean())


def calculate_precision_top10(df_results, df_top10, verbose=True):
    """Return captured positives / selected observations per fold."""
    return _selection_metric(df_results, df_top10, "precision_pct", "Precision", verbose)


def calculate_f1_top10(df_results, df_top10, verbose=True):
    """Return the Top 10% F1 fraction per fold."""
    return _selection_metric(df_results, df_top10, "f1_pct", "F1", verbose)


def calculate_cumulative_gains(df_results, percentages):
    """Return captured fractions for monthly selection fractions in a single fold."""
    fractions = np.asarray(percentages, dtype=float)
    if fractions.ndim != 1 or not np.isfinite(fractions).all() or (
            (fractions < 0) | (fractions > 1)).any():
        raise ValueError("Expected a vector of selection fractions between 0 and 1.")
    rows = rank_predictions({1: df_results})
    return _gains(rows, fractions)


def _gains(rows, fractions):
    total = rows[_TARGET].sum()
    if not total:
        return np.full(len(fractions), np.nan)
    captured = np.zeros(len(fractions))
    for _, group in rows.groupby(_DATE):
        cumulative = np.r_[0, group.sort_values("rank")[_TARGET].cumsum()]
        # Avoid rounding a whole rank up by one due to floating-point noise.
        limits = np.ceil(np.nextafter(fractions * len(group), -np.inf)).astype(int)
        captured += cumulative[limits]
    return captured / total


def calculate_annual_capture(df_results, history, source_dates, candidate="Model"):
    """Count physical events for one model using the official validation calendar."""
    ranked = rank_predictions(df_results, candidate)
    validation = ranked[[*_KEYS, _TARGET]]
    _validate_population(validation)
    events = _semester_events(validation, history, source_dates)
    return _annual_counts(_monthly_results(ranked, events), config.SELECTION_BUDGET)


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


def _classification_rates(table):
    table = table.copy()
    tp, fp, fn = table["tp"], table["fp"], table["fn"]
    table["precision_pct"] = _percent(tp, tp + fp)
    table["recall_pct"] = _percent(tp, tp + fn)
    table["f1_pct"] = _percent(2 * tp, 2 * tp + fp + fn)
    return table


def add_ranking_metrics(table):
    """Compute percentages from counts, including after annual aggregation."""
    table = _classification_rates(table)
    table["tie_pct"] = _percent(table["tie_slots"], table["selected"])
    return table


def _validate_population(validation, *, holdout=False):
    """Check the common validation population before ranking each candidate."""
    if holdout:
        dates = holdout_months()
        fold_by_date = pd.Series(1, index=dates)
    else:
        dates = pd.date_range(end=config.DEVELOPMENT_END, freq="MS",
                              periods=config.N_SPLITS * config.TEST_SIZE)
        fold_by_date = pd.Series(
            np.repeat(np.arange(1, config.N_SPLITS + 1), config.TEST_SIZE), index=dates
        )
    _validate_population_for_dates(validation, fold_by_date, config.EXPECTED_SECTORS)


def _validate_population_for_dates(validation, fold_by_date, expected_sectors):
    if (validation.isna().any().any()
            or validation.duplicated(list(config.ROW_KEY)).any()
            or not validation[_TARGET].isin([0, 1]).all()
            or validation[_SECTOR].nunique() != expected_sectors
            or len(validation) != len(fold_by_date) * expected_sectors
            or not validation[_DATE].map(fold_by_date).eq(validation["fold"]).all()):
        raise ValueError("Invalid validation population, calendar, folds or targets.")


def _rank(validation, scores, budget, *, baseline_ids=None, expected_sectors=None):
    baseline_ids = config.BASELINE_IDS if baseline_ids is None else baseline_ids
    if (scores.isna().any().any()
            or scores.duplicated(["candidate", *_KEYS]).any()
            or not np.isfinite(scores["score"]).all()
            or not scores.groupby("candidate").size().eq(len(validation)).all()
            or not set(baseline_ids).issubset(scores["candidate"].unique())):
        raise ValueError("Expected complete, unique, finite scores and all baselines.")

    ranked = scores.merge(validation, on=_KEYS, how="left", validate="many_to_one")
    if ranked[_TARGET].isna().any():
        raise ValueError("A score does not match any validation row.")

    return _rank_rows(ranked, ["candidate", _DATE], budget, config.RANK_COLUMNS[0],
                      expected_sectors=expected_sectors)


def _rank_rows(frame, groups, budget, score_column, *, expected_sectors=None):
    """Use the same monthly cutoff and tie order for models and baselines."""
    expected_sectors = config.EXPECTED_SECTORS if expected_sectors is None else expected_sectors
    if not isinstance(budget, (int, np.integer)) or not 0 < budget <= expected_sectors:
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
    history = validate_break_history(history)
    source_dates = pd.to_datetime(pd.Series(source_dates), errors="raise")
    if source_dates.isna().any():
        raise ValueError("Missing source event dates.")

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


def _cutoff_counts(group):
    selected = group["selected"]
    cutoff = group.loc[selected, "score"].min()
    tied = group["score"].eq(cutoff)
    excluded = int((tied & ~selected).sum())
    return {
        "cutoff": cutoff, "above_cutoff": int(group["score"].gt(cutoff).sum()),
        "at_cutoff": int(tied.sum()), "excluded_at_cutoff": excluded,
        "tie_slots": int((selected & tied).sum()) if excluded else 0,
    }


def tie_diagnostics(df_results):
    """Count monthly slots affected by a tie across the selection boundary."""
    rows = []
    for (fold, date), group in rank_predictions(df_results).groupby(["fold", _DATE]):
        rows.append({"fold": fold, _DATE: date, "selected": group["selected"].sum(),
                     **_cutoff_counts(group)})
    table = pd.DataFrame(rows)
    table["tie_pct"] = _percent(table["tie_slots"], table["selected"])
    return table


def _monthly_results(ranked, lookup):
    results = []
    for (candidate, reference), group in ranked.groupby(["candidate", _DATE]):
        selected = group["selected"]
        positive = group[_TARGET].eq(1)
        row = {
            "candidate": candidate, "fold": int(group["fold"].iloc[0]),
            _DATE: reference, "year": reference.year,
            "selected": int(selected.sum()),
            "tp": int((selected & positive).sum()),
            "fp": int((selected & ~positive).sum()),
            "fn": int((~selected & positive).sum()),
            "tn": int((~selected & ~positive).sum()),
            "tie_slots": _cutoff_counts(group)["tie_slots"],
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


def _annual_counts(monthly, budget, years=config.VALIDATION_YEARS):
    semesters = monthly.loc[monthly[_DATE].dt.month.isin(config.EVALUATION_MONTHS)]
    annual = _aggregate(semesters, ["candidate", "year"], _COUNTS + _EVENTS)
    expected = len(config.EVALUATION_MONTHS) * budget
    if (set(annual["year"]) != set(years)
            or not annual["selected"].eq(expected).all()):
        raise ValueError("Incomplete semester coverage or incorrect annual budget.")

    annual["capture_pct"] = _percent(annual["captured"], annual["observed"])
    annual["coverage_pct"] = _percent(annual["eligible"], annual["observed"])
    return annual


def _annual_results(monthly, budget, years):
    annual = _annual_counts(monthly, budget, years)
    baselines = annual.loc[annual["candidate"].isin(config.BASELINE_IDS)]
    best = baselines.groupby("year")["capture_pct"].max()
    winners = baselines.loc[baselines["capture_pct"].eq(baselines["year"].map(best))]
    names = winners.groupby("year")["candidate"].agg(lambda ids: ", ".join(sorted(ids)))
    annual["best_baseline"] = annual["year"].map(names)
    annual["best_baseline_capture_pct"] = annual["year"].map(best)
    annual["gain_vs_best_baseline_pp"] = annual["capture_pct"] - annual["best_baseline_capture_pct"]
    return annual


def evaluate_candidates(validation, scores, history, source_dates,
                        budget=config.SELECTION_BUDGET, *, holdout=False):
    """Return ranked rows, monthly metrics, fold diagnostics and annual metrics.

    Use holdout=True only for the complete, pooled test calendar.
    History must cover all grid sectors through the final outcome. source_dates
    contains one date per source event, including events outside the grid.
    """
    validation = validation[[*_KEYS, _TARGET]].copy()
    scores = scores[["candidate", *_KEYS, "score"]].copy()
    for table in (validation, scores):
        table[_DATE] = pd.to_datetime(table[_DATE], errors="raise").astype("datetime64[ns]")
    _validate_population(validation, holdout=holdout)
    years = holdout_months().year.unique() if holdout else config.VALIDATION_YEARS
    ranked = _rank(validation, scores, budget)
    lookup = _semester_events(validation, history, source_dates)
    monthly = _monthly_results(ranked, lookup)
    return ranked, monthly, _fold_results(monthly, ranked), _annual_results(monthly, budget, years)


def build_performance_summary(fold_summary, annual=None):
    """Keep the original fold summary, optionally adding annual capture results."""
    labels = {
        "average_precision_pct": "Average Precision (%)",
        "recall_pct": "Recall@Top10% (%)",
        "precision_pct": "Precision@Top10% (%)",
        "f1_pct": "F1@Top10% (%)",
        "tie_pct": "Selection from Ties (%)",
    }
    means = _fold_recalls(fold_summary).mean(axis=1)
    summary = fold_summary.groupby("candidate")[list(labels)].mean().rename(columns=labels)
    summary["Recall@Top10% (%)"] = means
    if annual is None:
        return summary.sort_values("Recall@Top10% (%)", ascending=False, kind="stable")

    years = annual.pivot(index="candidate", columns="year", values="capture_pct")
    years = years.loc[:, list(config.VALIDATION_YEARS)]
    summary = summary.join(years)
    summary["Mean Annual Capture (%)"] = years.mean(axis=1, skipna=False)
    summary["Minimum Annual Capture (%)"] = years.min(axis=1, skipna=False)
    totals = annual.groupby("candidate")[["captured", "observed"]].sum()
    summary["Captured Breaks"] = totals["captured"]
    summary["Observed Breaks"] = totals["observed"]
    summary["Total Capture (%)"] = _percent(totals["captured"], totals["observed"])
    return summary.sort_values("Recall@Top10% (%)", ascending=False, kind="stable")



def _fold_recalls(folds):
    """Require complete, defined fold percentages at the monthly selection budget."""
    required = {"candidate", "fold", "selected", "recall_pct"}
    if not required.issubset(folds) or folds.empty or folds["candidate"].isna().any():
        raise ValueError("Expected candidate results by validation fold.")
    if not folds["selected"].eq(config.SELECTION_BUDGET * config.TEST_SIZE).fillna(False).all():
        raise ValueError("Incorrect monthly selection budget.")
    values = folds.pivot(index="candidate", columns="fold", values="recall_pct")
    if (set(values.columns) != set(range(1, config.N_SPLITS + 1))
            or values.isna().any().any() or not ((values >= 0) & (values <= 100)).all().all()):
        raise ValueError("Each candidate needs defined recall in every fold.")
    return values


def development_comparison(folds):
    """Compare mean monthly-list recall with B02 and the experimental target."""
    values = _fold_recalls(folds)
    if "B02" not in values.index:
        raise ValueError("The development comparison requires B02.")
    mean = values.mean(axis=1)
    target = 100 * config.RECALL_TOP10_TARGET
    report = values.add_prefix("Fold ")
    report["Mean (%)"] = mean
    report["vs B02 (pp)"] = mean - mean.loc["B02"]
    report["vs target (pp)"] = mean - target
    report["Target reached"] = mean.ge(target)
    return report.sort_values("Mean (%)", ascending=False, kind="stable")


def _sector_bootstrap(ranked, folds, *, n_bootstrap, seed, baseline_ids=None):
    """Paired percentile intervals, conditional on the original monthly selections.

    A draw samples the same sectors for every candidate and fold, retaining all
    monthly observations of each sampled sector. No re-ranking or fitting.
    """
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer))
            or n_bootstrap < 2):
        raise ValueError("Provide at least two bootstrap replicates.")
    candidates = sorted(folds["candidate"].unique())
    fold_ids = sorted(folds["fold"].unique())
    sectors = sorted(ranked[_SECTOR].unique())
    index = pd.MultiIndex.from_product([candidates, fold_ids], names=["candidate", "fold"])

    # Positives are shared across candidates; count them once.
    reference = ranked.loc[ranked["candidate"].eq(candidates[0])]
    positives = (reference.groupby([_SECTOR, "fold"])[_TARGET].sum()
                 .unstack(fill_value=0).reindex(index=sectors, columns=fold_ids))
    captured = (ranked.assign(hit=ranked["selected"] & ranked[_TARGET].eq(1))
                .groupby([_SECTOR, "candidate", "fold"])["hit"].sum()
                .unstack(["candidate", "fold"], fill_value=0)
                .reindex(index=sectors, columns=index))
    denominator = positives.to_numpy(dtype=np.int64)
    numerator = captured.to_numpy(dtype=np.int64)
    if (denominator.sum(axis=0) == 0).any():
        raise ValueError("Recall is undefined in a fold with no positives.")

    rng = np.random.default_rng(seed)
    draws = np.empty((n_bootstrap, len(candidates), len(fold_ids)))
    # Batch the multinomial cluster counts rather than materializing sampled rows.
    for start in range(0, n_bootstrap, 128):
        size = min(128, n_bootstrap - start)
        weights = rng.multinomial(len(sectors), np.full(len(sectors), 1 / len(sectors)), size=size)
        total = (weights @ denominator)[:, None, :]
        hits = (weights @ numerator).reshape(size, len(candidates), len(fold_ids))
        draws[start:start + size] = np.divide(
            100.0 * hits, total, out=np.full(hits.shape, np.nan), where=total != 0,
        )

    def interval(values):
        valid = values[np.isfinite(values)]
        if not len(valid):
            raise ValueError("No defined bootstrap replicates for recall.")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return {"recall_ci_low_pct": lo, "recall_ci_high_pct": hi,
                "bootstrap_valid": len(valid)}

    fold_intervals = pd.DataFrame([
        {"candidate": candidate, "fold": fold, **interval(draws[:, i, j])}
        for i, candidate in enumerate(candidates)
        for j, fold in enumerate(fold_ids)
    ])
    # Mean of fold recalls, not pooled recall. Undefined folds invalidate the draw.
    means = draws.mean(axis=2)
    summary = folds.groupby("candidate", as_index=False)["recall_pct"].mean()
    summary = summary.rename(columns={"recall_pct": "mean_recall_pct"})
    summary = summary.merge(pd.DataFrame([
        {"candidate": name, **interval(means[:, i])}
        for i, name in enumerate(candidates)
    ]), on="candidate", validate="one_to_one")
    summary = summary.sort_values(["mean_recall_pct", "candidate"], ascending=[False, True])
    # The reference must be a statistical rule, even if an ML model wins.
    references = summary if baseline_ids is None else summary.loc[
        summary["candidate"].isin(baseline_ids)]
    if references.empty:
        raise ValueError("No baseline reference in the comparison.")
    best = references.iloc[0]["candidate"]
    best_mean = references.iloc[0]["mean_recall_pct"]
    best_draws = means[:, candidates.index(best)]
    summary["best_baseline"] = best
    summary["gain_vs_best_baseline_pp"] = summary["mean_recall_pct"] - best_mean
    differences = {name: interval(means[:, i] - best_draws)
                   for i, name in enumerate(candidates)}
    summary["gain_ci_low_pp"] = summary["candidate"].map(
        lambda name: differences[name]["recall_ci_low_pct"])
    summary["gain_ci_high_pp"] = summary["candidate"].map(
        lambda name: differences[name]["recall_ci_high_pct"])
    return folds.merge(fold_intervals, on=["candidate", "fold"], validate="one_to_one"), summary


def evaluate_operational_baselines(df_val, df_history, calendar, *,
                                   n_bootstrap=2000, seed=config.RANDOM_STATE):
    """Return ranked rows, monthly metrics, fold metrics and six-rule comparison.

    The operational calendar comes from the canonical feature validation report.
    All candidates share every sector-month, the same monthly budget and tie
    policy. Intervals are paired 95% sector-cluster percentile intervals; gains
    are relative to the observed best rule (ties resolved by rule ID). They are
    descriptive, not a selection-adjusted test or an independent holdout.
    """
    return _evaluate_operational(df_val, df_history, calendar, {},
                                 n_bootstrap=n_bootstrap, seed=seed)


def evaluate_operational_candidates(df_val, df_history, calendar, model_score_sources, *,
                                    n_bootstrap=2000, seed=config.RANDOM_STATE):
    """Evaluate both frozen candidates and all six rules in one paired comparison.

    Model probabilities must follow the validation row order in each fold.
    Gains and their intervals always use the observed best statistical rule,
    never an ML model, even when a model ranks first.
    """
    if set(model_score_sources) != {config.FINAL_PRIMARY, config.FINAL_REFERENCE}:
        raise ValueError("Expected exactly both frozen final candidates.")
    for predictions in model_score_sources.values():
        for _, _, values in _fold_vectors(df_val, predictions):
            if not ((values >= 0) & (values <= 1)).all():
                raise ValueError("Expected positive-class probabilities in [0, 1].")
    return _evaluate_operational(df_val, df_history, calendar, model_score_sources,
                                 n_bootstrap=n_bootstrap, seed=seed)


def _evaluate_operational(df_val, df_history, calendar, model_score_sources, *,
                          n_bootstrap, seed):
    from .baselines import COMPARISON_RULES, build_operational_baseline_scores

    params = calendar.cv_params
    n_splits, test_size = params["n_splits"], params["test_size"]
    dates = calendar.months[-n_splits * test_size:]
    if len(dates) != n_splits * test_size:
        raise ValueError("Incomplete operational validation calendar.")
    fold_by_date = pd.Series(np.repeat(np.arange(1, n_splits + 1), test_size), index=dates)
    if set(df_val) != set(range(1, n_splits + 1)):
        raise ValueError("Expected every operational validation fold.")
    scores = build_operational_baseline_scores(df_val, df_history, calendar)
    validation, scores = build_evaluation_inputs(df_val, scores, model_score_sources)
    for table in (validation, scores):
        table[_DATE] = pd.to_datetime(table[_DATE], errors="raise").astype("datetime64[ns]")
    _validate_population_for_dates(validation, fold_by_date, calendar.sector_count)
    expected = set(COMPARISON_RULES) | set(model_score_sources)
    if set(scores["candidate"]) != expected:
        raise ValueError("Incomplete operational candidate comparison.")
    ranked = _rank(validation, scores, calendar.selection_budget,
                   baseline_ids=tuple(COMPARISON_RULES), expected_sectors=calendar.sector_count)
    monthly = _monthly_results(ranked, {})
    folds = _fold_results(monthly, ranked)
    folds, summary = _sector_bootstrap(ranked, folds, n_bootstrap=n_bootstrap, seed=seed,
                                       baseline_ids=tuple(COMPARISON_RULES))
    return ranked, monthly, folds, summary.reset_index(drop=True)


def select_operational_candidate(comparison, folds, calendar):
    """Screen the two ML candidates without granting production approval.

    The existing eight-candidate evaluation supplies the point estimates and
    paired intervals. No metrics, rankings, or bootstrap draws are recomputed.
    """
    from .baselines import COMPARISON_RULES

    names = (config.FINAL_PRIMARY, config.FINAL_REFERENCE)
    expected = set(COMPARISON_RULES) | set(names)
    if (comparison["candidate"].duplicated().any()
            or set(comparison["candidate"]) != expected
            or set(folds["candidate"]) != expected):
        raise ValueError("Expected the complete eight-candidate comparison.")
    values = comparison.set_index("candidate")
    recall = folds.pivot(index="candidate", columns="fold", values="recall_pct")
    split_ids = set(range(1, calendar.cv_params["n_splits"] + 1))
    if (set(recall.columns) != split_ids
            or not folds["selected"].eq(calendar.cv_params["test_size"]
                                        * calendar.selection_budget).all()
            or not np.isfinite(recall.to_numpy()).all()
            or not ((recall >= 0) & (recall <= 100)).all().all()
            or not np.allclose(values["mean_recall_pct"],
                               recall.mean(axis=1).reindex(values.index),
                               rtol=0, atol=1e-8)):
        raise ValueError("Inconsistent operational fold recalls or selection budget.")

    for column in ("mean_recall_pct", "recall_ci_low_pct", "recall_ci_high_pct",
                   "gain_vs_best_baseline_pp", "gain_ci_low_pp", "gain_ci_high_pp"):
        numbers = values[column]
        limit = -100 if column.startswith("gain") else 0
        if not np.isfinite(numbers).all() or not numbers.between(limit, 100).all():
            raise ValueError(f"Invalid comparison metric: {column}")
    if (not values["recall_ci_low_pct"].le(values["recall_ci_high_pct"]).all()
            or not values["gain_ci_low_pp"].le(values["gain_ci_high_pp"]).all()
            or not comparison["bootstrap_valid"].gt(0).all()
            or not folds["bootstrap_valid"].gt(0).all()):
        raise ValueError("Invalid bootstrap evidence.")

    ordered = comparison.sort_values(
        ["mean_recall_pct", "candidate"], ascending=[False, True])
    best_baseline = ordered.loc[ordered["candidate"].isin(COMPARISON_RULES)].iloc[0]["candidate"]
    if (not values["best_baseline"].eq(best_baseline).all()
            or not np.allclose(values["gain_vs_best_baseline_pp"],
                               values["mean_recall_pct"] - values.loc[best_baseline, "mean_recall_pct"],
                               rtol=0, atol=1e-8)):
        raise ValueError("Inconsistent statistical reference or gain.")

    policy = dict(config.OPERATIONAL_ELIGIBILITY)
    decisions = {}
    for name in ordered.loc[ordered["candidate"].isin(names), "candidate"]:
        row = values.loc[name]
        checks = {
            "mean_recall": bool(row["mean_recall_pct"] >= policy["min_mean_recall_pct"]),
            "positive_gain": bool(row["gain_vs_best_baseline_pp"] > policy["min_gain_pp_exclusive"]),
            "fold_stability": bool(recall.loc[name].ge(policy["min_fold_recall_pct"]).all()),
            "positive_gain_ci": bool(row["gain_ci_low_pp"] > policy["min_gain_ci_low_pp_exclusive"]),
            "confirmed_coverage": calendar.coverage_status == policy["required_coverage_status"],
        }
        decisions[name] = {
            "checks": checks,
            "eligible": all(checks.values()),
            "failed_checks": [key for key, passed in checks.items() if not passed],
            "mean_recall_pct": float(row["mean_recall_pct"]),
            "gain_vs_best_baseline_pp": float(row["gain_vs_best_baseline_pp"]),
            "gain_ci_low_pp": float(row["gain_ci_low_pp"]),
            "gain_ci_high_pp": float(row["gain_ci_high_pp"]),
            "fold_recall_pct": {str(k): float(v) for k, v in recall.loc[name].items()},
        }
    return {
        "policy": policy,
        "coverage_status": calendar.coverage_status,
        "best_observed_candidate": ordered.iloc[0]["candidate"],
        "best_observed_ml": next(iter(decisions)),
        "best_baseline": best_baseline,
        "eligible_candidate": next((name for name, decision in decisions.items()
                                    if decision["eligible"]), None),
        "production_approved": False,
        "candidates": decisions,
    }
