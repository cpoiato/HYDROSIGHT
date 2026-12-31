"""Notebook 14 only. Retrospective ranking experiments on the locked Calgary panel."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import md5, sha256
from importlib import metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from . import baselines, config as c, data_preparation as data, evaluation, shared_search, training

DATE, ID, TARGET = c.REFERENCE_DATE, c.SECTOR_ID, c.TARGET
# Notebook 01 retains older events for EDA; modeling excludes pre-2000 rupture dates.
# This cutoff is independent of pipe installation years and the stricter baseline start.
BREAK_HISTORY_FLOOR = pd.Timestamp("2000-01-01")
HISTORY_BLOCKS = {120: 60, 192: 120}
FAMILIES = ("RF", "XGB", *shared_search.get_families(14), "LR", "BRF")
# Screening settings are fixed across panels. No outer-fold selection.
SETTINGS = {
    "CAT": dict(iterations=150, depth=5, learning_rate=0.05, thread_count=1),
    "LGBM": dict(n_estimators=150, max_depth=5, num_leaves=8, learning_rate=0.03, n_jobs=1),
    "ET": dict(n_estimators=100, max_depth=10, min_samples_leaf=20, max_features=8,
               class_weight="balanced", n_jobs=1),
    "EBM": dict(max_rounds=300, interactions=0, max_bins=64, learning_rate=0.03, n_jobs=1),
}
MATERIALS = ("CI", "PVC", "DI", "YDI", "PDI", "AC", "ST")
PACKAGES = ("pandas", "numpy", "scikit-learn", "scipy", "catboost", "lightgbm",
            "interpret-core", "imbalanced-learn", "geopandas", "shapely", "pyarrow")


def versions():
    import xgboost
    return {"python": platform.python_version(), "machine": platform.machine(),
            "xgboost": xgboost.__version__, **{k: metadata.version(k) for k in PACKAGES}}


def pipe_features(pairs, cells):
    """Weight by the clipped length inside the sector, never the full crossing pipe."""
    import shapely
    matched = pairs.dropna(subset=[ID]).to_crs("EPSG:32611").reset_index(drop=True)
    polygons = cells.to_crs("EPSG:32611").set_index(ID).geometry
    geometry = polygons.loc[matched[ID]].array
    length = shapely.length(shapely.intersection(matched.geometry.array, geometry))
    valid = length > 0
    df = matched.loc[valid].copy()
    df["metres"] = length[valid]
    df["diameter"] = df.metres * df.diam
    df["vintage"] = df.metres * df.year
    df["pre_1970"] = df.metres * df.year.lt(1970)
    df["small"] = df.metres * df.diam.le(150)
    fields = ["pre_1970", "small"]
    for material in MATERIALS:
        name = "share_" + material
        df[name] = df.metres * df.material.eq(material)
        fields.append(name)
    groups = df.groupby(ID)
    total = groups.metres.sum()
    out = groups[fields].sum().div(total, axis=0)
    out["length_km"] = total / 1000
    out["segments"] = groups.globalid.nunique()
    out["materials"] = groups.material.nunique()
    out["age_at_2016"] = 2016 - groups.vintage.sum() / total
    out["oldest_age_at_2016"] = 2016 - groups.year.min()
    out["diameter_check"] = groups.diameter.sum() / total
    return out


def inventory(path, grid_path, panel):
    import geopandas as gpd
    from hydrosight.preprocessing.spatial_relationships import assign_pipes_to_grid
    df_clean = pd.read_json(path, lines=True)
    cells = gpd.read_file(grid_path)
    required = ["year", "diam", "globalid", "multilinestring", "material"]
    if (df_clean[required].isna().any().any() or df_clean.globalid.duplicated().any()
            or not df_clean.diam.gt(0).all() or cells[ID].duplicated().any()
            or not set(panel[ID]).issubset(cells[ID])):
        raise ValueError("Invalid pipe identifiers, attributes or grid.")
    older = df_clean.loc[df_clean.year.lt(2016)].copy()
    pairs = assign_pipes_to_grid(older, cells)
    if not pairs.geometry.is_valid.all() or pairs.geometry.is_empty.any():
        raise ValueError("Invalid pipe geometry.")
    expected = panel.groupby(ID)[c.NOTEBOOK13_DIAMETER]
    if not expected.nunique().eq(1).all():
        raise ValueError("Expected one frozen diameter per sector.")
    features = pipe_features(pairs, cells).reindex(expected.first().index).fillna(0.)
    diameter = features.pop("diameter_check")
    np.testing.assert_allclose(diameter, expected.first(), rtol=1e-7, atol=1e-6)
    features["unmapped"] = diameter.eq(0).astype(int)
    ambiguous = older.groupby(older.multilinestring.astype(str)).year.nunique().gt(1).sum()
    quality = dict(conflicting_year_geometries=int(ambiguous), clean=len(df_clean), pre_2016=len(older), unknown_material=int(older.material.eq("UNK").sum()),
                   inactive=int(older.status_ind.eq("INACTIVE").sum()), sectors=len(features),
                   unmapped=int(features.unmapped.sum()), first_year=int(older.year.min()),
                   last_year=int(older.year.max()), diameter_matches=len(features))
    return features.add_prefix("pipe_"), quality


def eligible_history(history):
    """Apply the event cutoff before aggregation without changing source files."""
    return history.loc[history.month.ge(BREAK_HISTORY_FLOOR)].copy()


def remote_history(panel, history, *, horizon=120):
    """Use lag months 61–120 or 121–192, excluding the reference month."""
    start = panel[DATE].min() - pd.DateOffset(months=horizon)
    if start < BREAK_HISTORY_FLOOR:
        raise ValueError("Lookback reaches excluded pre-2000 break history.")
    if horizon not in HISTORY_BLOCKS:
        raise ValueError("Unsupported history block.")
    history = eligible_history(history)
    skip = HISTORY_BLOCKS[horizon]
    width = horizon - skip
    months = pd.date_range(start, panel[DATE].max(), freq="MS")
    if history.month.min() > start:
        raise ValueError("Insufficient older history.")
    counts = history.pivot(index="month", columns=ID, values="break_count")
    counts = counts.reindex(index=months, columns=panel[ID].unique()).fillna(0)
    index = pd.MultiIndex.from_frame(panel[[DATE, ID]])
    recent = counts.shift(1).rolling(60).sum()
    def align(frame):
        return frame.stack().reindex(index).to_numpy()
    np.testing.assert_array_equal(align(recent), panel.breaks_last_60m)
    return align(counts.shift(skip + 1).rolling(width).sum())


def inputs(root):
    import yaml
    root = Path(root)
    deps = yaml.safe_load((root / "dvc.lock").read_text())["stages"]
    locked = {d["path"]: d["md5"] for stage in deps.values() for d in stage.get("deps", []) if "md5" in d}
    paths = ["data/pipeline/feature_engineering/features.parquet",
             "data/pipeline/preprocessed/pipes.jsonl", "data/processed/spatial_grid.geojson",
             "data/pipeline/break_history/breaks_by_sector_month.csv"]
    for path in paths:
        if md5((root / path).read_bytes()).hexdigest() != locked[path]:
            raise ValueError(f"Input differs from dvc.lock: {path}")
    base, calendar = data.load_operational_data(root / paths[0])
    folds = data.prepare_operational_folds(base, calendar)
    raw = pd.read_csv(root / paths[3], parse_dates=["month"])
    history = data.validate_break_history(eligible_history(raw))
    features, quality = inventory(root / paths[1], root / paths[2], base)
    quality.update(first_eligible_month=str(history.month.min().date()),
                   earliest_feature_month=str((base[DATE].min() - pd.DateOffset(months=max(HISTORY_BLOCKS))).date()))
    panel = base.join(features, on=ID, validate="m:1")
    panel["breaks_61_120m"] = remote_history(base, history)
    if panel.isna().any().any() or not panel.index.equals(base.index):
        raise ValueError("Missing or misaligned rows.")
    canonical = list(base.drop(columns=list(c.EXCLUDED_COLUMNS)))
    panels = {"C22": canonical, "PIPE": canonical + list(features),
              "LONG": canonical + ["breaks_61_120m"], "BOTH": canonical + list(features) + ["breaks_61_120m"]}
    return panel, folds[10], calendar, history, panels, quality


def estimator(family, width):
    if family in ("RF", "XGB"):
        name = c.FINAL_PRIMARY if family == "XGB" else c.FINAL_REFERENCE
        return training.build_final_estimator(name, n_jobs=1)
    if family == "LR":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        return make_pipeline(StandardScaler(), LogisticRegression(**c.LOGISTIC_BALANCED, max_iter=1000))
    if family == "BRF":
        from imblearn.ensemble import BalancedRandomForestClassifier
        return BalancedRandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5,
                                               n_jobs=1, random_state=c.RANDOM_STATE)
    model, _ = shared_search.search_settings(family, width, "cpu")
    return model.set_params(**SETTINGS[family])


def _worker(path, folds):
    global _panel, _folds
    _panel, _folds = pd.read_parquet(path), folds


def _fit(task):
    from threadpoolctl import threadpool_limits
    family, label, columns, path = task
    predictions = {}
    with threadpool_limits(limits=1):
        for i, (train, test) in enumerate(_folds, 1):
            model = estimator(family, len(columns))
            model.fit(_panel.iloc[train][columns], _panel[TARGET].iloc[train])
            y = model.predict_proba(_panel.iloc[test][columns])[:, list(model.classes_).index(1)]
            if not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
                raise ValueError("Invalid probabilities.")
            predictions[str(i)] = y
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez_compressed(tmp, **predictions)
    Path(tmp.name).replace(path)
    print(f"Completed {family} {label}", flush=True)


def screen(panel, folds, panels, cache, workers=2, families=FAMILIES, allow_fit=True, references=True):
    """Store only scientific scores, bound to the rows, runtime, code and split."""
    import inspect
    digest = sha256(pd.util.hash_pandas_object(panel, index=True).values.tobytes())
    digest.update(json.dumps([BREAK_HISTORY_FLOOR.isoformat(), HISTORY_BLOCKS, versions(), panels, SETTINGS, list(panel.columns)], sort_keys=True).encode())
    for source in (eligible_history, remote_history, estimator, _fit, training.build_final_estimator, shared_search.search_settings):
        digest.update(inspect.getsource(source).encode())
    digest.update(Path(c.__file__).read_bytes())
    for train, test in folds:
        digest.update(train.tobytes() + test.tobytes())
    if not all(family in FAMILIES for family in families):
        raise ValueError("Unknown family.")
    directory = Path(cache) / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(family, label, columns, directory / f"{family}_{label}.npz")
            for label, columns in panels.items() for family in families]
    for name in ((c.FINAL_PRIMARY, c.FINAL_REFERENCE) if references else ()):
        family, label = name.split()
        jobs.append((family, label, list(c.final_candidate_features(name)), directory / f"{family}_{label}.npz"))
    pending = [job for job in jobs if not job[3].exists()]
    if pending:
        if not allow_fit:
            raise FileNotFoundError(f"Missing {len(pending)} cached experiments.")
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            path = Path(folder) / "panel.parquet"
            panel.to_parquet(path, index=False)
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker, initargs=(path, folds)) as pool:
                list(pool.map(_fit, pending))
    results = {}
    for family, label, _, path in jobs:
        with np.load(path, allow_pickle=False) as saved:
            scores = {}
            for i, (_, test) in enumerate(folds, 1):
                values = saved[str(i)]
                if values.shape != (len(test),) or not np.isfinite(values).all() or not (
                        (values >= 0) & (values <= 1)).all():
                    raise ValueError(f"Invalid cached scores: {path.name}, fold {i}")
                scores[i] = values
            results[f"{family} {label}"] = scores
    return results


def evaluate(panel, folds, calendar, history, results):
    """Rank globally once per candidate, then measure conditional coverage."""
    if calendar.selection_budget != c.SELECTION_BUDGET or calendar.sector_count != c.EXPECTED_SECTORS:
        raise ValueError("Unexpected Notebook 14 population.")
    validation = {i: panel.iloc[test] for i, (_, test) in enumerate(folds, 1)}
    rules = baselines.build_operational_baseline_scores(validation, eligible_history(history), calendar)
    keys = [ID, DATE]
    frame = pd.concat([rows[keys + [TARGET, "breaks_last_60m", "breaks_61_120m"]].assign(fold=i)
                       for i, rows in validation.items()], ignore_index=True)
    frame[DATE] = frame[DATE].astype("datetime64[ns]")
    index = pd.MultiIndex.from_frame(frame[keys])
    selections = {}
    all_scores = dict(results)
    for name, group in rules.groupby("baseline"):
        by_key = group.set_index(keys).score
        all_scores[name] = {i: by_key.reindex(pd.MultiIndex.from_frame(rows[keys])).to_numpy()
                            for i, rows in validation.items()}
    for name, scores in all_scores.items():
        predictions = evaluation.prepare_prediction_results(validation, scores)
        ranked = evaluation.rank_predictions(predictions, name)
        if not ranked.groupby(DATE).selected.sum().eq(calendar.selection_budget).all():
            raise ValueError("Incorrect monthly budget.")
        selected = ranked.set_index(keys).selected.reindex(index)
        if selected.isna().any():
            raise ValueError("Missing ranked sector-month.")
        selections[name] = selected.to_numpy()
    chosen = pd.DataFrame(selections)
    positive = frame[TARGET].eq(1)
    hits = chosen.loc[positive]
    cases = frame.loc[positive]
    fold_recall = hits.groupby(cases.fold).mean().T * 100
    summary = fold_recall.add_prefix("fold_")
    summary["mean_pct"] = fold_recall.mean(axis=1)
    for label, mask in cohorts(frame).items():
        rows = positive & mask
        summary[label + "_hits"] = chosen.loc[rows].sum()
        summary[label + "_pct"] = 100 * chosen.loc[rows].mean()
        summary[label + "_slots"] = chosen.loc[mask].sum()
    return summary.sort_values("mean_pct", ascending=False), cases, hits


def cohorts(frame):
    zero = frame.breaks_last_60m.eq(0)
    return {"zero": zero, "one": frame.breaks_last_60m.eq(1),
            "sparse": frame.breaks_last_60m.le(1), "recurrent": frame.breaks_last_60m.ge(2),
            "zero_ten_years": zero & frame.breaks_61_120m.eq(0)}


def paired(cases, hits, candidate, reference, draws=2000):
    """Fixed rankings, resample whole sectors jointly. Overall recall averages folds."""
    diff = hits[candidate].astype(int) - hits[reference].astype(int)
    masks = {f"fold{i}": cases.fold.eq(i) for i in sorted(cases.fold.unique())}
    masks.update(cohorts(cases))
    groups = pd.DataFrame(masks).astype(float)
    total = groups.groupby(cases[ID]).sum()
    delta = groups.mul(diff, axis=0).groupby(cases[ID]).sum()
    n = c.EXPECTED_SECTORS
    # Zero-positive sectors contribute neither hits nor cases but remain in the draw.
    probabilities = np.r_[np.ones(len(total)), n - len(total)] / n
    rng = np.random.default_rng(c.RANDOM_STATE)
    weights = rng.multinomial(n, probabilities, size=draws)[:, :-1]
    def aggregate(num, den):
        ratios = np.divide(100 * num, den, out=np.full(num.shape, np.nan), where=den > 0)
        frame = pd.DataFrame(ratios, columns=total.columns)
        frame["mean"] = frame.filter(regex="^fold").mean(axis=1, skipna=False)
        return frame
    simulated = aggregate(weights @ delta.values, weights @ total.values)
    point = aggregate(delta.values.sum(axis=0, keepdims=True), total.values.sum(axis=0, keepdims=True))
    return pd.DataFrame({"change_pp": point.iloc[0], "low_95": simulated.quantile(.025),
                         "high_95": simulated.quantile(.975)})

def history_panels(panels):
    """Exclude every current asset attribute, including the frozen diameter."""
    base = [name for name in panels["C22"] if name != c.NOTEBOOK13_DIAMETER]
    return {"H21": base, "H120": base + ["breaks_61_120m"]}

def extended_screen(panel, folds, panels, history, cache, workers=2, allow_fit=True):
    """Exploratory follow-up for sectors with no breaks over the last decade."""
    column = "breaks_121_192m"
    extended = panel.assign(**{column: remote_history(panel, history, horizon=192)})
    variants = {"H192": history_panels(panels)["H120"] + [column],
                "BOTH192": panels["BOTH"] + [column]}
    return screen(extended, folds, variants, cache, workers=workers,
                  families=("CAT", "LGBM", "EBM", "XGB"), allow_fit=allow_fit, references=False)
