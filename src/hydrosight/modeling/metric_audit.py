"""Reconcile saved Notebook 13 and operational results without fitting models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data_preparation, evaluation, operational, shared_search


def _summary(validation, folds):
    return {
        "first_reference": str(min(v[config.REFERENCE_DATE].min() for v in validation.values()).date()),
        "last_reference": str(max(v[config.REFERENCE_DATE].max() for v in validation.values()).date()),
        "fold_recall_pct": folds.sort_values("fold").recall_pct.tolist(),
        "mean_recall_pct": float(folds.recall_pct.mean()),
    }


def notebook_results(folder, n_iter=config.N_ITER):
    panel, digest = shared_search.share_panel(Path(folder))
    signature = shared_search.protocol(digest, n_iter)
    validation = data_preparation.prepare_temporal_folds(
        panel, "V3", extra_features=[config.NOTEBOOK13_DIAMETER])[5]
    results = {}
    for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE):
        _, scores, info = shared_search.read_result(Path(folder), name, validation, signature)
        predictions = evaluation.prepare_prediction_results(validation, scores)
        folds = evaluation.calculate_ranking_metrics(predictions, name)
        row = _summary(validation, folds)
        if not np.isclose(row["mean_recall_pct"], 100 * info["recall"], atol=1e-8, rtol=0):
            raise ValueError(f"{name}: cached search recall differs from saved predictions.")
        results[name] = dict(row, device=info["device"], host=info["host"],
                             versions={k: info[k] for k in ("python", "sklearn", "xgboost") if k in info},
                             search_parameters=info["params"],
                             signature=signature, selection_budget=config.SELECTION_BUDGET)
    return results


def historical_results(folder):
    """Check existing holdout predictions only. Never select a model on this dataset."""
    folder = Path(folder)
    manifest = operational._read_json(folder / "validation_manifest.json")
    if manifest["status"] != "PASS":
        raise ValueError("Historical parity validation did not pass.")
    for filename in ("prediction_parity.parquet", "canonical_metrics.parquet",
                     "historical_metrics.parquet"):
        if operational._hash(folder / filename) != manifest["evidence_artifacts"][filename]:
            raise ValueError(f"Historical evidence mismatch: {filename}")
    panel = pd.read_parquet(folder / "prediction_parity.parquet")
    panel[config.REFERENCE_DATE] = panel[config.REFERENCE_DATE].astype("datetime64[ns]")
    evaluation._validate_population(panel.assign(fold=1), holdout=True)
    results = {}
    for source in ("historical", "canonical"):
        recorded = pd.read_parquet(folder / f"{source}_metrics.parquet")
        for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE):
            column = name.lower().replace(" ", "_") + "_" + source
            rows = {1: panel}
            predictions = evaluation.prepare_prediction_results(rows, {1: panel[column].to_numpy()})
            actual = evaluation.calculate_ranking_metrics(predictions, name)
            expected = recorded.loc[recorded.candidate.eq(name), actual.columns]
            pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                          check_dtype=False, atol=1e-8, rtol=0)
            results.setdefault(name, {})[source] = _summary(rows, actual)
    return results


def operational_results(bundle):
    bundle = Path(bundle)
    manifest = operational.verify_bundle(bundle)
    provenance = operational._read_json(bundle / "provenance.json")
    if provenance["evaluation_scope"] != "operational_cross_validation":
        raise ValueError("Expected operational cross-validation.")
    fields = dict(provenance["calendar"])
    for key in ("first_reference", "last_valid_reference", "observation_end_month",
                "last_observed_month"):
        fields[key] = pd.Timestamp(fields[key])
    calendar = data_preparation.OperationalCalendar(**fields)
    if (calendar.selection_budget != provenance["selection_budget"]
            or calendar.cv_params != provenance["cv_params"]
            or provenance["ranking"] != {"columns": list(config.RANK_COLUMNS),
                                         "ascending": list(config.RANK_ASCENDING)}):
        raise ValueError("Incompatible ranking or calendar protocol.")
    ranked = pd.read_parquet(bundle / "ranked.parquet")
    folds = pd.DataFrame(operational._read_json(bundle / "folds.json"))
    comparison = pd.DataFrame(operational._read_json(bundle / "comparison.json"))
    decision = evaluation.select_operational_candidate(comparison, folds, calendar)
    if decision != operational._read_json(bundle / "selection.json"):
        raise ValueError("Selection differs from evidence.")
    splits, width = calendar.cv_params["n_splits"], calendar.cv_params["test_size"]
    by_date = pd.Series(np.repeat(np.arange(1, splits + 1), width),
                        index=calendar.months[-splits * width:])
    results = {}
    for name in (config.FINAL_PRIMARY, config.FINAL_REFERENCE):
        rows = ranked.loc[ranked.candidate.eq(name)]
        evaluation._validate_population_for_dates(rows, by_date, calendar.sector_count)
        ordered = evaluation._rank_rows(rows, [config.REFERENCE_DATE], calendar.selection_budget,
                                        "score", expected_sectors=calendar.sector_count)
        if not ordered.selected.equals(rows.selected.reindex(ordered.index)):
            raise ValueError(f"{name}: selected sectors differ from scores.")
        actual = evaluation._fold_results(evaluation._monthly_results(ordered, {}), ordered)
        recorded = folds.loc[folds.candidate.eq(name)].sort_values("fold")
        pd.testing.assert_frame_equal(actual.reset_index(drop=True),
                                      recorded[actual.columns].reset_index(drop=True),
                                      check_dtype=False, atol=1e-8, rtol=0)
        results[name] = dict(_summary({k: v for k, v in rows.groupby("fold")}, actual),
                             selection_budget=calendar.selection_budget,
                             device=provenance["device"] if name == config.FINAL_PRIMARY else "cpu",
                             **provenance["candidates"][name])
    if operational.verify_bundle(bundle) != manifest:
        raise RuntimeError("Evidence changed during audit.")
    return {"execution_id": manifest["execution_id"], "operational_cv": results,
            "environment": provenance["environment"], "input_sha256": provenance["input_sha256"],
            "eligible_candidate": decision["eligible_candidate"], "production_approved": False}


def audit(bundle, notebook=None, n_iter=config.N_ITER, holdout=None):
    report = operational_results(bundle)
    if holdout is not None:
        report["historical_holdout"] = historical_results(holdout)
    if notebook is not None:
        development = notebook_results(notebook, n_iter)
        report["notebook_13_search_cv"] = development
        for name, result in report["operational_cv"].items():
            cached = development[name]
            result["search_parameters_match"] = all(
                result["parameters"].get(k) == v for k, v in cached["search_parameters"].items())
            result["same_reference_window"] = all(
                result[k] == cached[k] for k in ("first_reference", "last_reference"))
            result["difference_from_search_pp"] = result["mean_recall_pct"] - cached["mean_recall_pct"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(operational.DVC_OUTPUT))
    parser.add_argument("--holdout", type=Path, help="Historical parity evidence directory")
    parser.add_argument("--notebook", type=Path, help="Notebook 13 shared search directory")
    parser.add_argument("--n-iter", type=int, default=config.N_ITER)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
