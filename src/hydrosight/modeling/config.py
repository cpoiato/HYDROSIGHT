"""Shared HYDROSIGHT experiment settings for notebooks 08–14.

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
HISTORICAL_WINDOWS = {"V1": V1_WINDOWS, "V2": V2_WINDOWS, "V3": V2_WINDOWS, "V4": V2_WINDOWS}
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
V4_BLOCKS = ("breaks_61_120m", "breaks_121_192m")
N_FEATURES = {version: len(windows) + len(WEATHER_GROUP)
              for version, windows in HISTORICAL_WINDOWS.items()}
N_FEATURES["V3"] += len(SPATIAL_FEATURES)
N_FEATURES["V4"] = N_FEATURES["V3"] + len(V4_BLOCKS)
V4_HISTORY = {"Logistic Regression": 120, "CatBoost": 192, "Explainable Boosting Machine": 192}

# Notebook 13 ablation panels. Keep lists and keys unchanged: they are
# part of the historical shared-search protocol signature.
NOTEBOOK13_DIAMETER = "infra_diameter_weighted_mean"
NOTEBOOK13_SPATIAL = list(SPATIAL_FEATURES)
NOTEBOOK13_PANELS = {
    "E00": [],
    "E13": NOTEBOOK13_SPATIAL,
    "E16": [NOTEBOOK13_DIAMETER],
    "E21": [*NOTEBOOK13_SPATIAL, NOTEBOOK13_DIAMETER],
}
# The saved estimators use interleaved weather values and missing indicators,
# not WEATHER_GROUP order. Preserve both independent contracts.
NOTEBOOK13_BASE_FEATURES = (
    *(f"breaks_last_{m}m" for m in V1_WINDOWS),
    *(column for pair in zip(WEATHER_FEATURES, MISSING_INDICATORS) for column in pair),
    *(f"breaks_last_{m}m" for m in V2_WINDOWS if m not in V1_WINDOWS),
)
FINAL_PRIMARY = "XGB E16"
FINAL_REFERENCE = "RF E13"
OPERATIONAL_CATBOOST = "CatBoost"


def final_candidate_features(name):
    """Return the ordered predictors of a frozen candidate."""
    if name == OPERATIONAL_CATBOOST:
        return (*NOTEBOOK13_BASE_FEATURES, *NOTEBOOK13_SPATIAL, *V4_BLOCKS)
    if name not in (FINAL_PRIMARY, FINAL_REFERENCE):
        raise ValueError(f"Unknown final candidate: {name}")
    return (*NOTEBOOK13_BASE_FEATURES, *NOTEBOOK13_PANELS[name.split()[1]])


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

# One experimental target, expressed as a fraction of positive sector-months.
RECALL_TOP10_TARGET = 0.40
# Operational screening policy. Recall and gain use percentage units.
OPERATIONAL_ELIGIBILITY = {
    "min_mean_recall_pct": 100 * RECALL_TOP10_TARGET,
    "min_fold_recall_pct": 100 * RECALL_TOP10_TARGET,
    "min_gain_pp_exclusive": 0.0,
    "min_gain_ci_low_pp_exclusive": 0.0,
    "required_coverage_status": "confirmed",
}
NOTEBOOK09_RECALL_TARGET = RECALL_TOP10_TARGET  # Existing Colab notebooks.
NOTEBOOK09_CACHE = "nb09_monthly_recall_v1"

# Colab cache paths. The caller mounts Drive and creates directories.
CACHE_ROOT = Path("/content/drive/MyDrive/HYDROSIGHT")
CACHE_DIRS = {
    "V1": CACHE_ROOT / "model_cache",
    "V2": CACHE_ROOT / "model_cache_v2",
    "V3": CACHE_ROOT / "model_cache_v3",
    "V4": CACHE_ROOT / "model_cache_v4",
}
CACHE_VERSION = "1"
NOTEBOOK13_FOLDER = "nb13_parallel"
NOTEBOOK13_LOCAL_CACHE = Path.home() / ".cache" / "hydrosight" / "model_cache_v3"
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
# Frozen Notebook 13 development winner (RF E13).
RF_E13_PARAMETERS = {**RF_BALANCED, "max_depth": 5, "min_samples_leaf": 20}
RF_V1_INITIAL = {
    **RF_BALANCED,
    "max_depth": None,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "max_features": "sqrt",
}
# The original V1 AP winner used 0.5 of 16 predictors, equivalent to 8.
RF_V1_OPTIMIZED = {**RF_REFERENCE, "max_features": 0.5}
# Notebook 10 used this 300-tree forest to compare the original and extended features.
RF_V2_INITIAL = {**RF_REFERENCE, "n_estimators": 300}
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


# Frozen Notebook 13 development winner (XGB E16). Hardware is separate.
XGB_E16_PARAMETERS = {**XGB_V2_OPTIMIZED, "enable_categorical": True}


def xgb_params(params, device="cpu", *, for_search=False):
    """Return a fresh parameter dictionary for an individual fit or search."""
    jobs = search_jobs(device)
    return {**params, "device": device, "n_jobs": SINGLE_JOB if for_search else jobs}


def final_candidate_parameters(name, device="cpu", *, n_jobs=None):
    """Return a fresh frozen configuration; choose XGB device at runtime."""
    if name == OPERATIONAL_CATBOOST:
        if device != "cpu":
            raise ValueError("The frozen CatBoost candidate requires CPU.")
        params = dict(iterations=500, depth=5, learning_rate=0.01, l2_leaf_reg=1,
                      bootstrap_type="Bayesian", bagging_temperature=0.5,
                      auto_class_weights="None", random_seed=RANDOM_STATE,
                      task_type="CPU", loss_function="Logloss", verbose=False,
                      allow_writing_files=False)
        if n_jobs is not None:
            params["thread_count"] = n_jobs
        return params
    if name == FINAL_PRIMARY:
        params = xgb_params(XGB_E16_PARAMETERS, device=device)
    elif name == FINAL_REFERENCE:
        params = dict(RF_E13_PARAMETERS)
    else:
        raise ValueError(f"Unknown final candidate: {name}")
    if n_jobs is not None:
        params["n_jobs"] = n_jobs
    return params


# Sample configurations in the original order. Score on monthly priority lists.
N_ITER = 50
N_ITER_BY_VERSION = dict.fromkeys(N_FEATURES, N_ITER)
N_ITER_BY_VERSION["V1"] = 20
TOP_CONFIGURATIONS = 3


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


# Research model catalogue. Add a family here and opt in through
# NOTEBOOK_FAMILIES; neither the search executor nor the operational policy
# needs to change. Imports are resolved only when a family is fitted.
MODEL_CATALOG = {
    "RF": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "distribution": "scikit-learn",
        "params": {"random_state": RANDOM_STATE, "n_jobs": CPU_JOBS},
        "grid": rf_param_dist("V2"),
        "width_grid_parameter": "max_features",
    },
    "XGB": {
        "class": "xgboost.XGBClassifier",
        "distribution": "xgboost",
        "params": XGB_COMMON,
        "devices": {device: xgb_params({}, device=device) for device in ("cpu", "cuda")},
        "grid": XGB_PARAM_DIST,
    },
    "CAT": {
        "class": "catboost.CatBoostClassifier",
        "distribution": "catboost",
        "params": {
            "random_seed": RANDOM_STATE, "loss_function": "Logloss",
            "verbose": False, "allow_writing_files": False,
            "bootstrap_type": "Bayesian",
        },
        "devices": {
            "cpu": {"task_type": "CPU", "thread_count": CPU_JOBS},
            "cuda": {"task_type": "GPU", "thread_count": SINGLE_JOB},
        },
        "grid": {
            "iterations": [100, 200, 300, 500],
            "depth": [3, 4, 5, 6],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "l2_leaf_reg": [1, 3, 5, 10],
            "bagging_temperature": [0, 0.5, 1],
            "auto_class_weights": [None, "Balanced", "SqrtBalanced"],
        },
    },
    "LGBM": {
        "class": "lightgbm.LGBMClassifier",
        "distribution": "lightgbm",
        "params": {
            "objective": "binary", "random_state": RANDOM_STATE,
            "n_jobs": CPU_JOBS, "verbosity": -1, "device_type": "cpu",
            "subsample_freq": 1,
        },
        "grid": {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 4, 5, 6],
            "num_leaves": [7, 8],  # Valid for every sampled depth.
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "min_child_samples": [10, 20, 50, 100],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0, 0.1, 1],
            "reg_lambda": [0, 1, 5],
            "class_weight": [None, "balanced"],
        },
    },
    "ET": {
        "class": "sklearn.ensemble.ExtraTreesClassifier",
        "distribution": "scikit-learn",
        "params": {"random_state": RANDOM_STATE, "n_jobs": CPU_JOBS},
        "grid": rf_param_dist("V2") | {"bootstrap": [False, True]},
        "width_grid_parameter": "max_features",
    },
    "EBM": {
        "class": "interpret.glassbox.ExplainableBoostingClassifier",
        "distribution": "interpret-core",
        "params": {
            "random_state": RANDOM_STATE, "n_jobs": CPU_JOBS,
            "validation_size": 0, "early_stopping_rounds": 0, "outer_bags": 1,
        },
        "grid": {
            "max_rounds": [1000, 3000, 5000],
            "learning_rate": [0.01, 0.03, 0.05],
            "max_bins": [64, 128, 256],
            "max_leaves": [2, 3],
            "min_samples_leaf": [5, 10, 20],
            "interactions": [0, 5, 10],
        },
    },
}

# Notebook 13 is frozen. New research notebooks must opt in explicitly.
NOTEBOOK_FAMILIES = {
    13: ("RF", "XGB"),
    14: ("CAT", "LGBM", "ET", "EBM"),
}
SHARED_SEARCH_PROTOCOL_VERSION = 1
