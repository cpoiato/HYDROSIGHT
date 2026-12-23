"""HYDROSIGHT notebook plots from evaluation.py outputs.

Each function returns a Matplotlib figure. Use plt.show() once per notebook
cell or save the returned figure. No training, cache access or global styling.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from . import config
from .diagnostics import calculate_classification_metrics
from .evaluation import _gains, rank_predictions


def _select(table, candidates):
    """Select one name or a collection of names without changing the input."""
    if candidates is None:
        return table
    names = [candidates] if isinstance(candidates, str) else list(candidates)
    missing = set(names) - set(table["candidate"])
    if missing or not names:
        raise ValueError(f"Check the candidate selection. Unknown names: {sorted(missing)}")
    return table.loc[table["candidate"].isin(names)]


def _bars(table, period, metrics, candidates, title):
    """Draw one panel per metric, with shared candidate colors and legend."""
    data = _select(table, candidates)
    names = data["candidate"].unique()
    if not len(names):
        raise ValueError("No candidates to plot.")

    width = max(9, 5 * len(metrics)) + min(6, max(map(len, names)) / 12)
    height = max(4.7, 0.28 * len(names) + 1)
    fig, axes = plt.subplots(1, len(metrics), figsize=(width, height), squeeze=False,
                             layout="constrained")
    fig.suptitle(title)
    palette = "tab10" if len(names) <= 10 else "tab20"
    colors = plt.get_cmap(palette) if len(names) <= 20 else plt.get_cmap("turbo", len(names))
    for ax, (metric, label) in zip(axes[0], metrics.items()):
        values = data.pivot(index=period, columns="candidate", values=metric)[names]
        x = np.arange(len(values))
        bar_width = 0.82 / len(names)
        for i, name in enumerate(names):
            pos = x + (i - (len(names) - 1) / 2) * bar_width
            y = values[name].to_numpy(dtype=float, na_value=np.nan)
            ax.bar(pos, y, bar_width, color=colors(i % colors.N), label=name)
            for location in pos[np.isnan(y)]:
                ax.text(location, 0, "N/A", ha="center", va="bottom", rotation=90, fontsize=8)

        ax.set_xticks(x, values.index.astype(str))
        ax.set_xlabel(period.title())
        ax.set_ylabel(label)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        if metric == "gain_vs_best_baseline_pp":
            ax.axhline(0, color="0.3", linewidth=0.9)
        if period == "year" and metric in config.ANNUAL_THRESHOLDS:
            target = config.ANNUAL_THRESHOLDS[metric]
            unit = " pp" if metric == "gain_vs_best_baseline_pp" else "%"
            ax.axhline(target, color="firebrick", linestyle="--", linewidth=1.5)
            ax.set_title(f"Target ≥ {target:g}{unit}", color="firebrick", fontsize=10)
            ax.margins(y=0.12)

    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    return fig


def plot_annual_capture(annual, candidates=None):
    """Compare annual event capture across models, baselines or feature groups."""
    return _bars(annual, "year", {"capture_pct": "Captured breaks (%)"},
                 candidates, "Annual break capture")


def plot_baseline_comparison(annual, candidates=None):
    """Show B01–B04 alongside any requested models."""
    names = list(config.BASELINE_IDS)
    if candidates is not None:
        names.extend(_select(annual, candidates)["candidate"].unique())
    return plot_annual_capture(annual, names)


def plot_gain_vs_baseline(annual, candidates=None):
    """Use the best baseline already identified for each year by evaluation.py."""
    if candidates is None:
        annual = annual.loc[~annual["candidate"].isin(config.BASELINE_IDS)]
    return _bars(annual, "year", {"gain_vs_best_baseline_pp": "Gain (percentage points)"},
                 candidates, "Annual gain over the best baseline")


def plot_annual_metrics(annual, candidates=None):
    """Show annual sector-horizon metrics and the corresponding project targets."""
    return _bars(annual, "year", {
        "precision_pct": "Precision (%)",
        "recall_pct": "Recall (%)",
        "f1_pct": "F1 (%)",
    }, candidates, f"Annual metrics at the top {config.TOP_PERCENTAGE:.0%}")


def plot_fold_metrics(fold_summary, candidates=None):
    """Compare pooled AP and recall across validation folds."""
    return _bars(fold_summary, "fold", {
        "average_precision_pct": "Average precision (%)",
        "recall_pct": f"Recall at the top {config.TOP_PERCENTAGE:.0%} (%)",
    }, candidates, "Validation metrics by fold")


def plot_tie_selection(fold_summary, candidates=None):
    """Show the proportion of selected places affected by cutoff ties."""
    return _bars(fold_summary, "fold", {"tie_pct": "Selection from ties (%)"},
                 candidates, "Tie-dependent selection by fold")


def _curve_panels(ranked, candidate, title):
    if isinstance(ranked, dict):
        ranked = rank_predictions(ranked, candidate)
    groups = _select(ranked, candidate).groupby("fold", sort=True)
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.3),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{title} — {candidate}")
    panels = []
    for ax, (fold, rows) in zip(axes[0], groups):
        dates = rows[config.REFERENCE_DATE]
        ax.set_title(f"Fold {fold} · {dates.min():%b %Y} – {dates.max():%b %Y}", fontsize=10)
        ax.set(xlim=(0, 1), ylim=(0, 1.03))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.25)
        if not rows[config.TARGET].any():
            ax.text(0.5, 0.5, "No positive targets", ha="center")
            continue
        panels.append((ax, fold, rows))
    return fig, panels


def plot_precision_recall(ranked, candidate, fold_summary=None):
    """Plot PR curves for one candidate. Read AP labels from the fold summary."""
    ap = {}
    if fold_summary is not None:
        ap = _select(fold_summary, candidate).set_index("fold")["average_precision_pct"]

    fig, panels = _curve_panels(ranked, candidate, "Precision–recall")
    for ax, fold, rows in panels:
        y = rows[config.TARGET]
        precision, recall, _ = precision_recall_curve(y, rows["score"])
        label = f"AP {ap[fold]:.{config.DISPLAY_DECIMALS}f}%" if fold in ap else "Model"
        ax.step(recall, precision, where="post", label=label)
        ax.axhline(y.mean(), color="0.4", linestyle="--", label="Positive rate")
        ax.set(xlabel="Recall", ylabel="Precision")
        ax.legend(frameon=False)
    return fig


def plot_cumulative_gains(ranked, candidate):
    """Plot captured positive sector-months using the existing monthly ranks."""
    fig, panels = _curve_panels(ranked, candidate, "Cumulative gains")
    for ax, _, rows in panels:
        size = int(rows["rank"].max())
        x = np.arange(size + 1) / size
        y = _gains(rows, x)
        ax.plot(x, y, label="Ranked selection")
        ax.plot([0, 1], [0, 1], "--", color="0.5", label="Random selection")
        budget = int(rows.loc[rows["selected"], "rank"].max())
        ax.axvline(x[budget], linestyle=":", color="firebrick", label=f"{budget} sectors")
        ax.set(xlabel="Sectors selected each month", ylabel="Positive sector-months captured")
        ax.legend(frameon=False, loc="lower right")
    return fig


def plot_confusion_matrices(results, candidate):
    """Use the evaluator's Top-K confusion counts by fold or by year."""
    period = "fold" if "fold" in results else "year"
    data = _select(results, candidate).sort_values(period)
    if data[period].duplicated().any():
        raise ValueError("Pass the fold summary or annual results, not monthly rows.")
    return _confusion_panels(data, period, f"Top {config.TOP_PERCENTAGE:.0%}", candidate,
                             ["Not selected", "Selected"], "Priority decision")


def plot_classification_matrices(y_val, predictions, candidate="Model"):
    """Show the estimator's predicted classes before monthly prioritization."""
    data = calculate_classification_metrics(y_val, predictions)
    return _confusion_panels(data, "fold", "Classification", candidate,
                             ["No break", "Break"], "Predicted class")


def _confusion_panels(data, period, title, candidate, labels, xlabel):
    fig, axes = plt.subplots(1, len(data), figsize=(4.5 * len(data), 4),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{title} confusion matrices — {candidate}")
    for ax, (_, row) in zip(axes[0], data.iterrows()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ConfusionMatrixDisplay(matrix, display_labels=["No break", "Break"]).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False
        )
        ax.set_title(f"{period.title()} {row[period]}")
        ax.set_xticks([0, 1], labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Observed outcome")
    return fig
