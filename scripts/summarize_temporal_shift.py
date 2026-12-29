"""Reconcile temporal controls, drift and paired uncertainty from saved study outputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from diagnose_temporal_shift import DATE, KEY, TARGET, TRIALS, c, data, windows, year_end


def segment(frame):
    return pd.cut(frame.breaks_last_60m, [-1, 0, 1, 3, np.inf], labels=["0", "1", "2-3", "4+"])


def profile(panel, dates):
    part = panel[panel[DATE].between(dates[0], year_end(dates[-1]))].copy()
    part["group"] = segment(part)
    return part


def distribution(old, new):
    for name in old.columns.drop([*c.EXCLUDED_COLUMNS, "group"]):
        samples = []
        for period in (old, new):
            values = period[name]
            if name in c.WEATHER_GROUP:
                values = period.drop_duplicates(DATE)[name]
            samples.append(values)
        # Descriptive distance only. Repeated sectors and months are correlated.
        distance = ks_2samp(*samples, method="asymp").statistic
        print(name, *(round(x.mean(), 5) for x in samples), round(distance, 4))


def load_ranked(panel, folder, model, dates, suffix=""):
    parts = []
    for fold, start in enumerate(dates, 1):
        path = folder / f"{model[:2]}-{start:%Y%m}{suffix}.parquet"
        rows = pd.read_parquet(path)
        if (not rows.candidate.eq(model).all() or rows[DATE].min() != start
                or rows[DATE].nunique() != c.TEST_SIZE
                or not rows.groupby(DATE).selected.sum().eq(c.SELECTION_BUDGET).all()):
            raise ValueError(f"Unexpected study output: {path}")
        parts.append(rows.assign(fold=fold))
    combined = pd.concat(parts, ignore_index=True)
    matched = combined.merge(panel[KEY + [TARGET, "group"]], on=KEY + [TARGET], validate="1:1")
    if len(matched) != len(panel) or len(matched) != len(combined):
        raise ValueError("Study rows differ from feature panel.")
    return matched


def decompose(rows):
    # Weight the three folds equally, matching the project's mean recall.
    cases = rows.loc[rows[TARGET].eq(1)].copy()
    cases["share"] = 100 / (c.N_SPLITS * cases.groupby("fold").selected.transform("size"))
    cases["captured"] = cases.share * cases.selected
    summary = cases.groupby("group", observed=True)[["share", "captured"]].sum()
    summary["recall"] = 100 * summary.captured / summary.share
    return summary


def paired_counts(rows, sectors):
    table = rows.assign(hit=rows.selected * rows[TARGET]).groupby(
        [c.SECTOR_ID, "fold"])[[TARGET, "hit"]].sum().unstack().reindex(sectors)
    return table[TARGET].to_numpy(), table["hit"].to_numpy()


def intervals(counts, draws=2000):
    # Retain every month and model for each resampled sector in every period.
    n = len(next(iter(counts.values()))[0])
    rng = np.random.default_rng(c.RANDOM_STATE)
    blocks = {key: [] for key in counts}
    for offset in range(0, draws, 100):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(100, draws - offset))
        for key, (total, hit) in counts.items():
            blocks[key].append(100 * ((weights @ hit) / (weights @ total)).mean(axis=1))
    return {key: np.concatenate(values) for key, values in blocks.items()}


def drift_counts(part, sectors):
    """Paired cluster summaries for prevalence, history and positive case mix."""
    df = part.assign(total=1, no_history=part.breaks_last_60m.eq(0),
                     cold_positive=part.breaks_last_60m.eq(0) * part[TARGET])
    counts = df.groupby(c.SECTOR_ID)[
        ["total", TARGET, "no_history", "cold_positive", "breaks_last_60m"]
    ].sum().reindex(sectors)
    for label, denominator, numerator in (
        ("prevalence", "total", TARGET),
        ("zero history", "total", "no_history"),
        ("zero history among positives", TARGET, "cold_positive"),
        ("past breaks per 100 rows", "total", "breaks_last_60m"),
    ):
        yield label, (counts[[denominator]].to_numpy(), counts[[numerator]].to_numpy())


def study(features, run, controls):
    panel, calendar = data.load_operational_data(features)
    sectors = sorted(panel[c.SECTOR_ID].unique())
    current = windows(calendar.last_valid_reference)
    dates = {"search": windows(c.DEVELOPMENT_END), "current": current,
             "disjoint": windows(current[0] - pd.DateOffset(months=1))}
    periods = {key: profile(panel, dates[key]) for key in dates}
    distribution(periods["search"], periods["current"])
    counts = {}
    breakdowns = {}
    for key, part in periods.items():
        print(key, part.groupby("group", observed=True)[TARGET].agg(["size", "sum", "mean"]))
        print("Prevalence", part[TARGET].mean())
        for label, values in drift_counts(part, sectors):
            counts[label, key] = values
        for model in TRIALS:
            folder = controls if key == "disjoint" else run
            variants = [""] if key == "disjoint" else ["", "-base"]
            if key != "disjoint" and model == c.FINAL_PRIMARY:
                variants.append("-neighbors")
            if key == "current":
                variants.append("-selected")
            for suffix in variants:
                source = controls if suffix in ("-base", "-neighbors") else folder
                rows = load_ranked(part, source,
                                   model, dates[key], suffix)
                counts[model, key + suffix] = paired_counts(rows, sectors)
                breakdown = decompose(rows)
                print(model, key + suffix, round(breakdown.captured.sum(), 5))
                breakdowns[model, key + suffix] = breakdown
                print(breakdown.round(4))
    # Check spatial dependence by resampling 2.5 km blocks of 500 m cells.
    blocks = [tuple(int(coord) // 2500 for coord in cell.split("_")[-2:]) for cell in sectors]
    ids = pd.factorize(pd.MultiIndex.from_tuples(blocks))[0]
    grouped = {key: tuple(pd.DataFrame(x).groupby(ids).sum().to_numpy() for x in pair)
               for key, pair in counts.items()}
    spatial = intervals(grouped)
    for label, _ in drift_counts(periods["current"], sectors):
        print("Spatial blocks", label, np.percentile(
            spatial[label, "current"] - spatial[label, "search"], [2.5, 97.5]))
    results = intervals(counts)
    for label, _ in drift_counts(periods["current"], sectors):
        print(label, np.percentile(results[label, "current"] - results[label, "search"], [2.5, 97.5]))
    print("XGB neighbor swap", np.percentile(
        results[c.FINAL_PRIMARY, "current-neighbors"] - results[c.FINAL_PRIMARY, "current"], [2.5, 97.5]))
    for model in TRIALS:
        old = breakdowns[model, "search"]
        new = breakdowns[model, "current"]
        mix = ((new.share - old.share) * old.recall).sum() / 100
        within = ((new.recall - old.recall) * new.share).sum() / 100
        print(model, "mix and within-group effects (pp)", mix, within)
        for left, right in [("current", "search"), ("current", "disjoint"),
                            ("current-selected", "current"), ("current", "current-base"),
                            ("search", "search-base")]:
            print(model, left, right, np.percentile(results[model, left] - results[model, right], [2.5, 97.5]))
    for key in ("current", "search"):
        print("RF minus XGB", key, np.percentile(
            results[c.FINAL_REFERENCE, key] - results[c.FINAL_PRIMARY, key], [2.5, 97.5]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--features", type=Path, default=Path("data/pipeline/feature_engineering/features.parquet"))
    study(**vars(parser.parse_args()))
