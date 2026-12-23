"""Shared HYDROSIGHT modeling tools for the development notebooks.

Importing the package never mounts Drive, reads datasets or starts training.
Model parameters and project thresholds are available through config.
"""

from . import config, data_preparation, baselines, training, evaluation, visualization
from .data_preparation import load_development_data, validate_dataset, prepare_temporal_folds
from .baselines import build_baseline_scores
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
    calculate_average_precision,
    prepare_prediction_results,
    select_top_sectors,
    build_evaluation_inputs,
    add_ranking_metrics,
    evaluate_candidates,
    build_performance_summary,
    evaluate_acceptance_criteria,
)
from .visualization import (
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
    "calculate_average_precision",
    "prepare_prediction_results",
    "select_top_sectors",
    "config", "data_preparation", "baselines", "training", "evaluation", "visualization",
    "load_development_data", "validate_dataset", "prepare_temporal_folds",
    "build_baseline_scores",
    "CacheMiss", "fit_or_load", "train_model", "run_randomized_search",
    "display_search_results", "evaluate_top_configurations", "get_top_score_sources",
    "run_ablation_study",
    "build_evaluation_inputs", "add_ranking_metrics", "evaluate_candidates",
    "build_performance_summary", "evaluate_acceptance_criteria",
    "plot_annual_capture", "plot_baseline_comparison", "plot_gain_vs_baseline",
    "plot_annual_metrics", "plot_fold_metrics", "plot_tie_selection",
    "plot_precision_recall", "plot_cumulative_gains", "plot_confusion_matrices",
]
