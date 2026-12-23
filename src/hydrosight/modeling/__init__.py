"""Shared HYDROSIGHT modeling tools for the development notebooks.

Importing the package never mounts Drive, reads datasets or starts training.
Model parameters and project thresholds are available through config.
"""

from . import config, data_preparation, baselines, training, evaluation, diagnostics, visualization
from .baselines import build_baseline_scores, historical_baseline
from .training import (
    CacheMiss,
    fit_or_load,
    train_model,
    run_randomized_search,
    display_search_results,
    evaluate_top_configurations,
    get_top_score_sources,
    run_ablation_study,
)
from .evaluation import (
    rank_predictions,
    calculate_ranking_metrics,
    calculate_monthly_metrics,
    calculate_recall_top10,
    mean_recall_top10,
    calculate_precision_top10,
    calculate_f1_top10,
    calculate_cumulative_gains,
    calculate_annual_capture,
    tie_diagnostics,
    calculate_average_precision,
    prepare_prediction_results,
    select_top_sectors,
    build_evaluation_inputs,
    add_ranking_metrics,
    evaluate_candidates,
    build_performance_summary,
    evaluate_acceptance_criteria,
)
from .data_preparation import (
    load_development_data,
    validate_dataset,
    prepare_temporal_folds,
    validate_break_history,
    load_break_history,
    load_source_dates,
)
from .diagnostics import (
    calculate_classification_metrics,
    summarize_model_metrics,
    probability_diagnostics,
    history_diagnostics,
    calculate_selection_overlap,
    calculate_permutation_importance,
)
from .visualization import (
    plot_classification_matrices,
    plot_annual_capture,
    plot_baseline_comparison,
    plot_gain_vs_baseline,
    plot_annual_metrics,
    plot_fold_metrics,
    plot_tie_selection,
    plot_precision_recall,
    plot_cumulative_gains,
    plot_confusion_matrices,
)

__all__ = [
    "plot_classification_matrices",
    "calculate_classification_metrics",
    "summarize_model_metrics",
    "probability_diagnostics",
    "history_diagnostics",
    "calculate_selection_overlap",
    "calculate_permutation_importance",
    "rank_predictions",
    "calculate_ranking_metrics",
    "calculate_monthly_metrics",
    "calculate_recall_top10",
    "calculate_precision_top10",
    "calculate_f1_top10",
    "calculate_cumulative_gains",
    "calculate_annual_capture",
    "tie_diagnostics",
    "validate_break_history",
    "load_break_history",
    "load_source_dates",
    "calculate_average_precision",
    "prepare_prediction_results",
    "select_top_sectors",
    "config", "diagnostics", "data_preparation", "baselines", "training", "evaluation", "visualization",
    "load_development_data", "validate_dataset", "prepare_temporal_folds",
    "build_baseline_scores", "historical_baseline", "mean_recall_top10",
    "CacheMiss", "fit_or_load", "train_model", "run_randomized_search",
    "display_search_results", "evaluate_top_configurations", "get_top_score_sources",
    "run_ablation_study",
    "build_evaluation_inputs", "add_ranking_metrics", "evaluate_candidates",
    "build_performance_summary", "evaluate_acceptance_criteria",
    "plot_annual_capture", "plot_baseline_comparison", "plot_gain_vs_baseline",
    "plot_annual_metrics", "plot_fold_metrics", "plot_tie_selection",
    "plot_precision_recall", "plot_cumulative_gains", "plot_confusion_matrices",
]
