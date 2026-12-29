"""Retrospective CPU study. Run with PYTHONPATH=src, writing only to a new directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

import pandas as pd

from hydrosight.modeling import config as c, data_preparation as data, evaluation, training

# Predefined local alternatives, always including the incumbent.
TRIALS = {
    c.FINAL_REFERENCE: [{}, {"min_samples_leaf": 50}, {"max_depth": 10},
                        {"max_features": "sqrt"}, {"class_weight": None}],
    c.FINAL_PRIMARY: [{}, {"learning_rate": 0.03}, {"max_depth": 4},
                      {"min_child_weight": 5}, {"subsample": 1.0},
                      {"colsample_bytree": 1.0}, {"reg_lambda": 5},
                      {"n_estimators": 200}, {"max_depth": 4, "learning_rate": 0.03}],
}
DATE = c.REFERENCE_DATE
TARGET = c.TARGET
KEY = list(c.ROW_KEY)


def initialize(path):
    global panel
    panel, calendar = data.load_operational_data(path)
    if calendar.sector_count != c.EXPECTED_SECTORS or calendar.first_reference != pd.Timestamp(c.DEVELOPMENT_START):
        raise ValueError("This study requires the Notebook 13 sector count and historical start.")


def evaluate(task):
    name, trial, start, stop, output = task
    end = start - pd.DateOffset(months=c.FORECAST_HORIZON)
    train = panel[panel[DATE] <= end]
    test = panel[panel[DATE].between(start, stop)]
    columns = list(c.final_candidate_features(name))
    if trial == -1:
        columns = list(c.NOTEBOOK13_BASE_FEATURES)
    elif trial == -2:
        columns = list(c.final_candidate_features(c.FINAL_REFERENCE))
    model = training.build_final_estimator(name, n_jobs=1).set_params(**({} if trial < 0 else TRIALS[name][trial]))
    model.fit(train[columns], train[TARGET])
    scores = model.predict_proba(test[columns])[:, list(model.classes_).index(1)]
    predictions = evaluation.prepare_prediction_results({1: test}, {1: scores})
    recall = evaluation.calculate_ranking_metrics(predictions, name).recall_pct.item()
    if output:
        evaluation.rank_predictions(predictions, name).to_parquet(output, index=False)
    print(name, trial, start.date(), stop.date(), round(recall, 4), flush=True)
    return float(recall)


def windows(last):
    return list(pd.date_range(end=last, periods=c.N_SPLITS * c.TEST_SIZE, freq="MS")[::c.TEST_SIZE])


def inner_dates(start):
    last = start - pd.DateOffset(months=c.FORECAST_HORIZON)
    return windows(last)[-2:]


def year_end(start):
    return start + pd.DateOffset(months=c.TEST_SIZE - 1)


def controls(features, output, workers):
    """Compare both estimators without their additional feature group."""
    _, calendar = data.load_operational_data(features)
    current = windows(calendar.last_valid_reference)
    prior = windows(current[0] - pd.DateOffset(months=1))
    output.mkdir(parents=True, exist_ok=False)
    tasks = []
    for start in windows(c.DEVELOPMENT_END) + current:
        tasks.append((c.FINAL_PRIMARY, -2, start, year_end(start),
                      output / f"XG-{start:%Y%m}-neighbors.parquet"))
    for name in TRIALS:
        for start in windows(c.DEVELOPMENT_END) + current:
            tasks.append((name, -1, start, year_end(start),
                          output / f"{name[:2]}-{start:%Y%m}-base.parquet"))
        for start in prior:
            tasks.append((name, 0, start, year_end(start),
                          output / f"{name[:2]}-{start:%Y%m}.parquet"))
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(features,)) as pool:
        list(pool.map(evaluate, tasks))


def run(features, output, workers):
    _, calendar = data.load_operational_data(features)
    output.mkdir(parents=True, exist_ok=False)
    old = windows(c.DEVELOPMENT_END)
    current = windows(calendar.last_valid_reference)
    inner = sorted({date for start in current for date in inner_dates(start)})
    tasks = []
    for name, trials in TRIALS.items():
        for start in old + current:
            tasks.append((name, 0, start, year_end(start),
                          output / f"{name[:2]}-{start:%Y%m}.parquet"))
        for start in inner:
            for trial in range(len(trials)):
                tasks.append((name, trial, start, year_end(start), None))
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(features,)) as pool:
        scores = {task[:3]: score for task, score in zip(tasks, pool.map(evaluate, tasks))}
        pd.DataFrame([(*key, value) for key, value in scores.items()],
                     columns=["model", "trial", "start", "recall_pct"]).to_csv(
                         output / "scores.csv", index=False)
        rows = []
        for name, trials in TRIALS.items():
            for start in current:
                means = [sum(scores[name, j, date] for date in inner_dates(start)) / 2
                         for j in range(len(trials))]
                best = max(range(len(trials)), key=means.__getitem__)
                original = scores[name, 0, start]
                destination = output / f"{name[:2]}-{start:%Y%m}-selected.parquet"
                if best:
                    selected = pool.submit(evaluate, (name, best, start, year_end(start), destination)).result()
                else:
                    copyfile(output / f"{name[:2]}-{start:%Y%m}.parquet", destination)
                    selected = original
                rows.append((name, start, best, means[0], means[best], original, selected))
        pd.DataFrame(rows, columns=["model", "start", "winner", "inner_base", "inner_best",
                                    "outer_base", "outer_selected"]).to_csv(output / "selection.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--features", type=Path, default=Path("data/pipeline/feature_engineering/features.parquet"))
    parser.add_argument("--controls", action="store_true")
    args = vars(parser.parse_args())
    (controls if args.pop("controls") else run)(**args)
