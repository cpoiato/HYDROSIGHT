"""Notebook 16. One retrospective check of the frozen Notebook 15 choice."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from hydrosight.features.feature_engineering_v4 import build_v4
from . import baselines, config, data_preparation as data, evaluation, shared_search, training

APPROVAL = "NB16-CAT-2024-01..2025-07"
INPUTS = {
    "feature_engineering/features.parquet": "5b4a45923e9255f0da076dd48f6fef4e",
    "break_history/breaks_by_sector_month.csv": "3cf05c85df65e1f48fc8df08fbe0d2e0",
}
PARAMETERS = dict(iterations=500, depth=5, learning_rate=0.01, l2_leaf_reg=1,
                  bagging_temperature=0.5, auto_class_weights="None")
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


def calendar():
    months = data.holdout_months()
    if (not months.equals(pd.date_range("2024-01", "2025-07", freq="MS"))
            or (config.DEVELOPMENT_START, config.DEVELOPMENT_END) != ("2016-01-01", "2023-07-01")
            or (config.FORECAST_HORIZON, config.EXPECTED_SECTORS, config.SELECTION_BUDGET)
            != (6, 2516, 252)
            or baselines.COMPARISON_RULES["B05"] != {"method": "linear_decay", "months": 60}):
        raise ValueError("Notebook 16 protocol changed.")
    return months


def estimator():
    model, _ = shared_search.search_settings("CAT", 23, "cpu")
    model.set_params(**PARAMETERS)
    if model.get_params() != dict(PARAMETERS, random_seed=42, task_type="CPU",
                                  loss_function="Logloss", bootstrap_type="Bayesian",
                                  verbose=False, allow_writing_files=False):
        raise ValueError("Unexpected CatBoost defaults.")
    return model


def panels(features, counts):
    months = calendar()
    history = pd.read_csv(counts, parse_dates=["month"])
    history = data.validate_break_history(history.loc[
        history.month.between("2000-01-01", months[-1], inclusive="left")
    ])
    dev = build_v4(data.load_development_data(features), history)
    columns = data.v4_predictors(dev, "CatBoost")
    expected = [*config.NOTEBOOK13_BASE_FEATURES, *config.NOTEBOOK13_SPATIAL,
                "breaks_61_120m", "breaks_121_192m"]
    if columns != expected or len(columns) != 23:
        raise ValueError("Unexpected predictor order.")
    raw = pd.read_parquet(features, filters=[("reference_date", "in", months.tolist())])
    test = build_v4(raw, history)
    data._validate_dataset(test, "V4", months=months, expected_sectors=config.EXPECTED_SECTORS)
    if set(dev.cell_id) != set(test.cell_id) or not test.columns.equals(dev.columns):
        raise ValueError("Sector population or feature schema changed.")
    return dev, test, history, columns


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


def compare(test, history, probabilities):
    baseline = baselines._build_baseline_scores(
        {1: test}, history, {"B05": baselines.COMPARISON_RULES["B05"]}, config.EXPECTED_SECTORS
    )
    model = evaluation.prepare_prediction_results({1: test}, {1: probabilities})
    reference = {1: baseline.rename(columns={"score": "predicted_probability"})}
    tables, reports = [], {}
    for name, scores in (("CatBoost", model), ("B05", reference)):
        rows = evaluation.rank_predictions(scores, name)
        counts = rows.groupby("reference_date").selected.sum()
        if not counts.index.equals(calendar()) or not counts.eq(252).all():
            raise ValueError("Incomplete monthly selection.")
        tables.append(rows)
        reports[name] = summarize(rows)
    return pd.concat(tables, ignore_index=True), reports


def run(pipeline, destination, *, approval, revision):
    """Reserve a fresh evidence directory before fitting. Never resume a partial fit."""
    if approval != APPROVAL:
        raise PermissionError("Separate authorization is required for Notebook 16.")
    output = Path(destination) / "nb16-cat-v1"
    if output.exists():
        raise FileExistsError("Review existing Notebook 16 evidence before any further action.")
    paths = find_inputs(pipeline) if isinstance(pipeline, list) else [Path(pipeline) / name for name in INPUTS]
    for path, expected in zip(paths, INPUTS.values(), strict=True):
        if digest(path, "md5") != expected:
            raise ValueError(f"Snapshot mismatch for {path.name}")
    dev, test, history, columns = panels(*paths)
    model = estimator()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(revision=revision, development=DEVELOPMENT, inputs_md5=INPUTS,
                    features=columns, parameters=model.get_params(), status="retrospective_only",
                    horizon_months=6, monthly_budget=252, baseline=baselines.COMPARISON_RULES["B05"])
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2))
    print("Training once on development rows", dev.shape, flush=True)
    model.fit(dev[columns], dev[config.TARGET])
    model.save_model(str(output / "catboost.cbm"))
    print("Ranking 19 months against B05", flush=True)
    ranked, reports = compare(test, history, training.positive_probability(model, test[columns]))
    ranked.to_parquet(output / "ranking.parquet", index=False)
    hashes = {name: digest(output / name) for name in ("protocol.json", "catboost.cbm", "ranking.parquet")}
    report = dict(metrics=reports, sha256=hashes)
    with (output / "complete.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def reopen(destination):
    """Reuse only a complete, intact result. Never retry a partial fit."""
    folder = Path(destination) / "nb16-cat-v1"
    if not folder.exists():
        return None
    if not (folder / "complete.json").is_file():
        raise FileExistsError("Incomplete run. Preserve the folder and review before retrying.")
    report = json.loads((folder / "complete.json").read_text())
    hashes = {name: digest(folder / name)
              for name in ("protocol.json", "catboost.cbm", "ranking.parquet")}
    protocol = json.loads((folder / "protocol.json").read_text())
    if (report["sha256"] != hashes or protocol["development"] != DEVELOPMENT
            or protocol["inputs_md5"] != INPUTS
            or any(protocol["parameters"].get(k) != v for k, v in PARAMETERS.items())):
        raise ValueError("Saved evidence mismatch.")
    ranked = pd.read_parquet(folder / "ranking.parquet")
    for label in ("CatBoost", "B05"):
        rows = ranked.loc[ranked.candidate == label]
        if summarize(rows) != report["metrics"][label]:
            raise ValueError("Saved metrics mismatch.")
    return report


def verify_selection(folder):
    """Check the six original controller outputs and extract the winning settings."""
    import ast
    import re

    folder = Path(folder)
    cells = [(folder / f"cell-{i:05}.json").read_bytes() for i in range(1, 7)]
    signature = hashlib.sha256(b"".join(cells)).hexdigest()
    if (signature != DEVELOPMENT["cells_sha256"]
            or signature != json.loads((folder / "complete.json").read_text())):
        raise ValueError("Notebook 15 evidence mismatch.")
    lines = json.loads(cells[-1])
    if (lines[2].strip() != "Leading development configuration: CatBoost"
            or ast.literal_eval(lines[3].removeprefix("Best parameters: ")) != PARAMETERS):
        raise ValueError("Winner mismatch.")
    table = json.loads(lines[5].removeprefix("HYDROSIGHT_DISPLAY "))["text/html"]
    rows = [re.findall(r"<td>(.*?)</td>", row) for row in table.split("</tr>")]
    results = [dict(model=r[0], features=r[1], folds=list(map(float, r[2:5])),
                    mean=float(r[5])) for r in rows if r]
    if (len(results) != 2 or results[0]["folds"] != DEVELOPMENT["fold_recall_pct"]
            or results[0]["mean"] != DEVELOPMENT["mean_recall_pct"]
            or results[0]["mean"] <= results[1]["mean"]):
        raise ValueError("Development scores mismatch.")
    return results


def find_inputs(roots):
    """Resolve verified local or Drive files, without fetching or changing DVC objects."""
    paths = []
    for name, expected in INPUTS.items():
        candidates = []
        for root in roots:
            root = Path(root)
            candidates.extend([root / name, root / Path(name).name,
                               root / "files/md5" / expected[:2] / expected[2:]])
            candidates.extend(root.glob("phase-7.2/*/" + Path(name).name))
            if Path(name).name == "features.parquet":
                candidates.append(root / "features_canonical.parquet")
            candidates.extend(root.glob("*/snapshots/*/data/pipeline/" + name))
        match = next((p for p in candidates if p.is_file() and digest(p, "md5") == expected), None)
        if match is None:
            raise FileNotFoundError(f"Place the verified {Path(name).name} in {roots[0]} (MD5 {expected}).")
        paths.append(match)
    return paths


def main(action, revision, source, destination, *roots):
    import sys
    if sys.version_info[:3] != (3, 13, 18):
        raise RuntimeError("Use the locked Python 3.13.18 worker.")
    results = verify_selection(source)
    if action == "review":
        print(pd.DataFrame(results).to_string(index=False))
        print("Frozen CatBoost", PARAMETERS)
        print("Reserved references", len(calendar()))
    elif action == "validate":
        run(list(roots), destination, approval=APPROVAL, revision=revision)
    elif action == "reopen":
        if reopen(destination) is None:
            raise FileNotFoundError("No completed validation.")
    else:
        raise ValueError("Unknown action.")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
