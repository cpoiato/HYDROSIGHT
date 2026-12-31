"""Compare two read-only Notebook 13 exports, without fitting or opening models."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from hydrosight.modeling import config, data_preparation as data, shared_search as search


# Only the six reviewed RF E16 development checkpoints, in fold order.
E16_DIGESTS = (
    ("c9035dc396e051fb23e3fc089c13f4436181120348f280d68c98bb623fa1649a",
     "70642e9c8001ca63ece24a6839632801b3ae3fd6cc63ce75eb997f7e8ecd57f0",
     "b6779b0e4cb4f1afa1ef9b0ff302ab81745f07940efbd220136b0214ca1d1e40"),
    ("f62e5556ff564449d085a3523c0ab444cc25594ba41f2543626fa1e328907e8c",
     "c7a029f6803876f9f539c4501e18204741e9d213e02c77ddef64bdeb798996bd",
     "cdd69c0fc8bfbb377f98905a7c13a0ddaa438a23a0825705f80b5933d78f4b6b"),
)


def saved_e16(folder):
    wanted = set(E16_DIGESTS[0] + E16_DIGESTS[1])
    scores = {}
    for path in folder.glob("*.npz"):
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in wanted:
            with np.load(path, allow_pickle=False) as saved:
                scores[digest] = saved["scores"]
    if scores.keys() != wanted:
        raise ValueError("Missing reviewed E16 checkpoints")
    return [{i: scores[key] for i, key in enumerate(group, 1)} for group in E16_DIGESTS]


def compare(historical, course):
    old, old_id = search.share_panel(historical)
    new, new_id = search.share_panel(course)
    pd.testing.assert_frame_equal(old, new, check_exact=True)
    validation = data.prepare_temporal_folds(
        new, "V3", extra_features=[search.DIAMETER]
    ).validation
    print("Panel SHA-256", old_id, new_id)
    print("Job | prior/current sklearn | different trials, scores, ranks, months, replacements | hit delta")
    for name in search.JOBS:
        archives = [search.read_result(root, name, validation, search.protocol(digest, config.N_ITER))
                    for root, digest in ((historical, old_id), (course, new_id))]
        (_, a, left), (_, b, right) = archives
        trials = [entry["search"] for entry in (left, right)]
        if trials[0]["params"] != trials[1]["params"] or len(trials[0]["params"]) != 50:
            raise ValueError("Different sampled configurations")
        changed = sum(x != y for x, y in zip(*(t["mean_test_score"] for t in trials), strict=True))
        forecasts = [a, b]
        if name == "RF E16":
            control, current = saved_e16(course / "fold_predictions")
            for i in validation:
                np.testing.assert_array_equal(current[i], b[i])
            forecasts.append(control)
            trial = trials[1]["params"].index(left["params"])
        scores = ranks = months = swaps = 0
        deltas = []
        recalls = []
        for fold, rows in validation.items():
            dates = rows.reference_date.to_numpy()
            ids = rows.cell_id.to_numpy()
            labels = rows.target_6m.to_numpy()
            scores += np.count_nonzero(a[fold] != b[fold])
            hits = np.zeros(len(forecasts), dtype=int)
            replacements = [0, 0]
            for date in np.unique(dates):
                idx = np.flatnonzero(dates == date)
                if len(idx) != config.EXPECTED_SECTORS:
                    raise ValueError("Unexpected monthly population")
                orders = [idx[np.lexsort((ids[idx], -p[fold][idx]))] for p in forecasts]
                ranks += np.count_nonzero(orders[0] != orders[1])
                top = [order[:config.SELECTION_BUDGET] for order in orders]
                diff = len(set(top[0]) - set(top[1]))
                months += int(diff > 0)
                swaps += diff
                hits += [labels[s].sum() for s in top]
                if len(top) == 3:
                    replacements[0] += len(set(top[0]) - set(top[2]))
                    replacements[1] += len(set(top[2]) - set(top[1]))
            if len(forecasts) == 3:
                expected = trials[1][f"split{fold-1}_test_score"][trial]
                np.testing.assert_allclose(hits[2] / labels.sum(), expected, rtol=0, atol=1e-12)
                print("E16 fold, hits (prior / same settings / current), swaps",
                      fold, hits[[0, 2, 1]].tolist(), replacements)
            deltas.append(int(hits[1] - hits[0]))
            recalls.append(hits[:2] / labels.sum())
        np.testing.assert_allclose(np.mean(recalls, axis=0), [left["recall"], right["recall"]],
                                   rtol=0, atol=1e-12)
        print(name, left["sklearn"], right["sklearn"], changed, scores, ranks, months, swaps, deltas)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
