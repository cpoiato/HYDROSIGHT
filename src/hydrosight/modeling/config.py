"""Shared HYDROSIGHT experiment settings for notebooks 08–13.

Importing this module does not mount Drive, load data, or train models.
Use the column order from the versioned dataset when building X.
"""

from math import ceil
from pathlib import Path

# General settings and dataset keys
RANDOM_STATE = 42
DISPLAY_DECIMALS = 2
GRID_SIZE = 500
EXPECTED_SECTORS = 2516
SECTOR_ID = "cell_id"
REFERENCE_DATE = "reference_date"
TARGET = "target_6m"
ROW_KEY = (SECTOR_ID, REFERENCE_DATE)
EXCLUDED_COLUMNS = (*ROW_KEY, TARGET)

# Reference dates are month starts. All end dates are inclusive.
HISTORY_START = "2011-01-01"
DEVELOPMENT_START = "2016-01-01"
DEVELOPMENT_END = "2023-07-01"
OUTCOMES_END = "2023-12-01"
TEST_START = "2024-01-01"
TEST_END = "2025-12-31"
RESERVE_START = "2026-01-01"

# Apply TimeSeriesSplit to sorted unique months, never to sector rows.
FORECAST_HORIZON = 6
N_SPLITS = 3
TEST_SIZE = 12
GAP = FORECAST_HORIZON - 1
MAX_TRAIN_SIZE = None
CV_PARAMS = {
    "n_splits": N_SPLITS,
    "test_size": TEST_SIZE,
    "gap": GAP,
    "max_train_size": MAX_TRAIN_SIZE,
}
LAST_VALIDATION_YEAR = int(OUTCOMES_END[:4])
VALIDATION_YEARS = tuple(range(
    LAST_VALIDATION_YEAR - N_SPLITS + 1, LAST_VALIDATION_YEAR + 1
))
EVALUATION_MONTHS = tuple(range(1, 13, FORECAST_HORIZON))

# Feature groups for validation and ablation. Preserve the input column order.
V1_WINDOWS = (1, 3, 6, 12)
V2_WINDOWS = V1_WINDOWS + (24, 36, 60)
HISTORICAL_WINDOWS = {"V1": V1_WINDOWS, "V2": V2_WINDOWS, "V3": V2_WINDOWS}
NEIGHBOR_WINDOWS = (12, 60)
SPATIAL_FEATURES = tuple(f"neighbor_breaks_last_{m}m" for m in NEIGHBOR_WINDOWS)
WEATHER_DAYS = 30
# Each measure maps to the prefix of its missing-day indicator.
WEATHER_MEASURES = {
    "temp_mean": "temp_mean",
    "temp_min": "temp_min",
    "temp_max": "temp_max",
    "freeze_thaw_days": "freeze_thaw",
    "precip_mm": "precip",
    "snow_cm": "snow",
}
WEATHER_FEATURES = tuple(f"{name}_last_{WEATHER_DAYS}d" for name in WEATHER_MEASURES)
MISSING_INDICATORS = tuple(
    f"{prefix}_missing_days_last_{WEATHER_DAYS}d"
    for prefix in WEATHER_MEASURES.values()
)
WEATHER_GROUP = WEATHER_FEATURES + MISSING_INDICATORS
N_FEATURES = {
    version: len(windows) + len(WEATHER_GROUP) + (len(SPATIAL_FEATURES) if version == "V3" else 0)
    for version, windows in HISTORICAL_WINDOWS.items()
}

# All baseline histories end strictly before the reference month.
BASELINES = {
    "B01": {"method": "count", "start": DEVELOPMENT_START},
    "B02": {"method": "count", "months": 12},
    "B03": {"method": "count", "months": 60},
    "B04": {"method": "inverse_months_since_last_break", "start": HISTORY_START,
            "no_history_score": 0.0},
}
BASELINE_IDS = tuple(BASELINES)

# Rank within each candidate and reference date.
TOP_PERCENTAGE = 0.10
SELECTION_BUDGET = ceil(EXPECTED_SECTORS * TOP_PERCENTAGE)
RANK_COLUMNS = ("score", SECTOR_ID)
RANK_ASCENDING = (False, True)

# Notebook 09 uses a monthly budget and a mean across validation folds.
NOTEBOOK09_RECALL_TARGET = 0.40
NOTEBOOK09_CACHE = "nb09_monthly_recall_v1"

# Compatibility settings for downstream experiments only.
# Annual acceptance criteria. Percentages use a 0–100 scale.
# Compare with the strongest eligible baseline in each year.
TARGET_CAPTURE_PCT = 55
TARGET_GAIN_PP = 5
TARGET_PRECISION_PCT = 20
TARGET_RECALL_PCT = int(100 * NOTEBOOK09_RECALL_TARGET)
TARGET_F1_PCT = 25
ANNUAL_THRESHOLDS = {
    "capture_pct": TARGET_CAPTURE_PCT,
    "gain_vs_best_baseline_pp": TARGET_GAIN_PP,
    "precision_pct": TARGET_PRECISION_PCT,
    "recall_pct": TARGET_RECALL_PCT,
    "f1_pct": TARGET_F1_PCT,
}

# Colab cache paths. The caller mounts Drive and creates directories.
CACHE_ROOT = Path("/content/drive/MyDrive/HYDROSIGHT")
CACHE_DIRS = {
    "V1": CACHE_ROOT / "model_cache",
    "V2": CACHE_ROOT / "model_cache_v2",
    "V3": CACHE_ROOT / "model_cache_v3",
}
CACHE_VERSION = "1"
FORCE_FIT = False

# Parallelize one level at a time. Pass the actual device explicitly.
CPU_JOBS = -1
SINGLE_JOB = 1


def search_jobs(device="cpu"):
    """Use one concurrent fit on a GPU."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected 'cpu' or 'cuda'.")
    return SINGLE_JOB if device == "cuda" else CPU_JOBS


# Random Forest: fixed reference for feature comparisons.
RF_REFERENCE = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 10,
    "min_samples_split": 10,
    "max_features": 8,
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": CPU_JOBS,
}
RF_BALANCED = {**RF_REFERENCE, "class_weight": "balanced"}
RF_V1_INITIAL = {
    **RF_BALANCED,
    "max_depth": None,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "max_features": "sqrt",
}
# The original V1 AP winner used 0.5 of 16 predictors, equivalent to 8.
RF_V1_OPTIMIZED = {**RF_REFERENCE, "max_features": 0.5}
RF_V2_OPTIMIZED = {**RF_V1_OPTIMIZED, "n_estimators": 200, "max_depth": 5}

# Fit StandardScaler inside each training fold for both logistic models.
LOGISTIC_REFERENCE = {"class_weight": None, "random_state": RANDOM_STATE}
LOGISTIC_BALANCED = {**LOGISTIC_REFERENCE, "class_weight": "balanced"}

# XGBoost: hardware settings are supplied separately at runtime.
XGB_COMMON = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "scale_pos_weight": 1,
    "random_state": RANDOM_STATE,
}
XGB_REFERENCE = {
    **XGB_COMMON,
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0,
    "reg_alpha": 0,
    "reg_lambda": 1,
}
# The V3 AP search selected the same hyperparameters as V2.
XGB_V2_OPTIMIZED = {
    **XGB_REFERENCE,
    "max_depth": 3,
    "learning_rate": 0.01,
    "min_child_weight": 10,
    "colsample_bytree": 0.6,
}


def xgb_params(params, device="cpu", *, for_search=False):
    """Return a fresh parameter dictionary for an individual fit or search."""
    jobs = search_jobs(device)
    return {**params, "device": device, "n_jobs": SINGLE_JOB if for_search else jobs}


# Historical AP searches. Pass cv=cv_folds separately.
# Annual event capture requires the shared evaluator and physical break counts.
N_ITER = 50
N_ITER_BY_VERSION = {"V1": 20, "V2": N_ITER, "V3": N_ITER}
TOP_CONFIGURATIONS = 3


def search_params(version, device="cpu"):
    """Return RandomizedSearchCV options. Use cpu for Random Forest."""
    return {
        "n_iter": N_ITER_BY_VERSION[version],
        "scoring": "average_precision",
        "random_state": RANDOM_STATE,
        "n_jobs": search_jobs(device),
        "refit": False,
        "verbose": 0,
        "return_train_score": False,
    }


def rf_param_dist(version):
    """Preserve the historical search options and their sampling order."""
    n_features = N_FEATURES[version]
    max_features = (
        ["sqrt", "log2", 0.5] if version == "V1"
        else ["sqrt", RF_REFERENCE["max_features"], 0.5, 12, n_features]
    )
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_leaf": [1, 5, 10, 20, 50],
        "min_samples_split": [2, 5, 10, 20],
        "max_features": max_features,
        "class_weight": [None, "balanced", "balanced_subsample"],
    }


XGB_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "gamma": [0, 0.1, 0.5, 1],
    "reg_alpha": [0, 0.01, 0.1, 1],
    "reg_lambda": [1, 3, 5, 10],
}
