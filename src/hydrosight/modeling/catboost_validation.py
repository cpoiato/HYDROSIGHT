"""Notebook 16. One retrospective check of the frozen Notebook 15 choice."""
import hashlib
import json
import pandas as pd

from . import baselines, config

INPUTS = {
    "feature_engineering/features.parquet": "5b4a45923e9255f0da076dd48f6fef4e",
    "break_history/breaks_by_sector_month.csv": "3cf05c85df65e1f48fc8df08fbe0d2e0",
}
DEVELOPMENT = {
    "run": "66231a1/20261230T164142324124Z",
    "cells_sha256": "77bdfe3fb04fb76d962c65985eb176e0adf636fad70040d5f31de2529c79adca",
    "notebook14_sha256": "4c55aaf30468c3c22fede50dc293110d86ed8b257b463d52a2ab6a3c33c193e6",
    "fold_recall_pct": [47.014, 44.086, 43.212],
    "mean_recall_pct": 44.771,
    "baseline_mean_recall_pct": 39.907529047344845,
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def summarize(ranked):
    """Pool sector-month counts, never average percentages across unequal months."""
    results = []
    dates = ranked.reference_date
    for key in (dates.dt.strftime("%Y-%m"), dates.dt.strftime("%Y"), pd.Series(
            "Overall", index=ranked.index)):
        for period, rows in ranked.groupby(key):
            hits = int(rows.loc[rows.selected, config.TARGET].sum())
            positives = int(rows[config.TARGET].sum())
            selected = int(rows.selected.sum())
            results.append(dict(period=period, selected=selected, positives=positives, hits=hits,
                                recall_pct=100 * hits / positives if positives else None,
                                precision_pct=100 * hits / selected))
    return results


def reserve(output, pipeline, columns, parameters, revision):
    """Protect the single fit and retain its provenance."""
    for name, expected in INPUTS.items():
        if digest(pipeline / name, "md5") != expected:
            raise ValueError(f"Snapshot mismatch for {name}")
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(revision=revision, development=DEVELOPMENT, inputs_md5=INPUTS,
                    features=columns, parameters=parameters, status="retrospective_only",
                    horizon_months=6, monthly_budget=252, baseline=baselines.COMPARISON_RULES["B05"])
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2))


def save_results(output, ranked, reports):
    ranked.to_parquet(output / "ranking.parquet", index=False)
    hashes = {name: digest(output / name) for name in ("protocol.json", "catboost.cbm", "ranking.parquet")}
    report = dict(metrics=reports, sha256=hashes)
    with (output / "complete.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
