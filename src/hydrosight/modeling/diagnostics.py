"""Fold diagnostics for predictions, feature experiments and model comparisons."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

from . import config
from .evaluation import _classification_rates, _fold_vectors, calculate_average_precision


def calculate_classification_metrics(y_val, predictions):
    """Summarize predicted classes per fold, independent of the selection budget."""
    rows = []
    for fold, target, labels in _fold_vectors(y_val, predictions):
        if not np.isin(labels, [0, 1]).all() or not np.isin(target, [0, 1]).all():
            raise ValueError("Expected binary targets and predictions.")
        tn, fp, fn, tp = confusion_matrix(target, labels, labels=[0, 1]).ravel()
        rows.append(dict(fold=fold, tn=tn, fp=fp, fn=fn, tp=tp))
    return _classification_rates(pd.DataFrame(rows)).fillna(0)


def summarize_model_metrics(y_val, predictions, probabilities, top10_recall):
    """Return unweighted fold means as fractions for notebook model comparisons."""
    if set(y_val) != set(top10_recall):
        raise ValueError("Recall and validation folds do not match.")
    metrics = calculate_classification_metrics(y_val, predictions)
    ap = calculate_average_precision(y_val, probabilities, show_report=False)
    return {
        "Precision": metrics.precision_pct.mean() / 100,
        "Recall": metrics.recall_pct.mean() / 100,
        "F1-score": metrics.f1_pct.mean() / 100,
        "Average Precision": np.mean(list(ap.values())),
        "Recall@Top10%": np.mean(list(top10_recall.values())),
    }


def probability_diagnostics(y_val, probabilities, threshold=0.5):
    """Describe score distributions and counts at an explicit inclusive threshold."""
    rows = []
    for fold, target, scores in _fold_vectors(y_val, probabilities):
        rows.append({
            "fold": fold, "positives": int(np.sum(target)),
            "at_or_above_threshold": int((scores >= threshold).sum()),
            "minimum": scores.min(), "mean": scores.mean(), "median": np.median(scores),
            "maximum": scores.max(), "unique": len(np.unique(scores)), "rows": len(scores),
        })
    return pd.DataFrame(rows)


def history_diagnostics(df_val, column="breaks_last_12m"):
    """Measure the share of validation rows and positives without prior breaks."""
    rows = []
    for fold, frame in df_val.items():
        missing = frame[column].eq(0)
        positive = frame[config.TARGET].eq(1)
        rows.append({
            "fold": fold, "rows": len(frame), "without_history": missing.sum(),
            "without_history_pct": 100 * missing.mean(), "positives": positive.sum(),
            "positives_without_history": (positive & missing).sum(),
            "positives_without_history_pct": 100 * missing[positive].mean(),
        })
    return pd.DataFrame(rows)


def calculate_selection_overlap(reference, selected):
    """Return the fraction of reference sector-months retained in each fold."""
    if set(reference) != set(selected):
        raise ValueError("Selection folds do not match.")
    def keys(frame):
        return pd.MultiIndex.from_frame(frame[list(config.ROW_KEY)])
    overlap = {}
    for fold, frame in reference.items():
        left, right = keys(frame), keys(selected[fold])
        if not left.is_unique or not right.is_unique:
            raise ValueError("Duplicate sector-month in selection.")
        overlap[fold] = left.isin(right).mean() if len(left) else np.nan
    return overlap


def calculate_permutation_importance(models, x_val, y_val, *, n_repeats=5):
    """Pool validation AP losses across repeats and folds without fitting models."""
    if set(models) != set(x_val) or set(models) != set(y_val) or not models:
        raise ValueError("Expected matching model and validation folds.")
    columns = next(iter(x_val.values())).columns
    values = []
    for fold, model in models.items():
        if not x_val[fold].columns.equals(columns):
            raise ValueError("Feature order differs between folds.")
        result = permutation_importance(
            model, x_val[fold], y_val[fold], scoring="average_precision",
            n_repeats=n_repeats, random_state=config.RANDOM_STATE, n_jobs=config.SINGLE_JOB,
        )
        values.append(result.importances)
    pooled = np.concatenate(values, axis=1)
    return pd.DataFrame({
        "feature": columns, "importance_mean": pooled.mean(axis=1),
        "importance_std": pooled.std(axis=1),
    }).sort_values("importance_mean", ascending=True)
