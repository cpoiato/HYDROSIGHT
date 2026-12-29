"""Local release, score drift and delayed outcome contracts on test-only inputs."""
from hashlib import sha256
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import config, operational, training


@pytest.fixture(scope="module", params=[config.FINAL_REFERENCE, config.FINAL_PRIMARY])
def release(tmp_path_factory, request):
    name = request.param
    if name == config.FINAL_PRIMARY:
        pytest.importorskip("xgboost")
    features = list(config.final_candidate_features(name))
    x = pd.DataFrame(0, index=range(100), columns=features)
    model = training.build_final_estimator(name, n_jobs=1).fit(x, [0, 1] * 50)
    path = tmp_path_factory.mktemp("release") / "model.joblib"
    joblib.dump({"estimator": model}, path)
    return path, dict(candidate=name, production_approved=True,
                      model_sha256=sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def batch(release):
    path, approval = release
    ids = np.arange(config.EXPECTED_SECTORS)
    features = list(config.final_candidate_features(approval["candidate"]))
    panel = pd.DataFrame(0, index=ids, columns=features)
    panel["cell_id"] = ids[::-1]
    panel["reference_date"] = pd.Timestamp("2026-01-01")
    return dict(panel=panel, model_path=path, approval=approval.copy(),
                reference_scores=pd.Series(0., index=ids), drift_limit=0.1)


def test_approval_before_deserialization(batch):
    with patch.object(joblib, "load", side_effect=AssertionError("unsafe load")):
        batch["approval"]["production_approved"] = False
        with pytest.raises(ValueError, match="approval"):
            operational.predict_approved(**batch)
        batch["approval"].update(production_approved=True, model_sha256="0" * 64)
        with pytest.raises(ValueError, match="artifact"):
            operational.predict_approved(**batch)


def test_population_and_labels(batch):
    batch["panel"]["target_6m"] = 0
    with pytest.raises(ValueError, match="population"):
        operational.predict_approved(**batch)
    del batch["panel"]["target_6m"]
    batch["panel"].loc[0, "cell_id"] = 99999
    with pytest.raises(ValueError, match="population"):
        operational.predict_approved(**batch)


def test_drift_is_not_delayed_performance(batch):
    ranked, drift = operational.predict_approved(**batch)
    assert drift["drift_review"]
    assert ranked.loc[ranked.selected, "cell_id"].tolist() == list(range(252))
    for cutoff in (None, "2026-06-29"):
        result = operational.review_performance(ranked, None, confirmed_through=cutoff)
        assert result == dict(status="pending_coverage", recall_pct=None, retraining_review=False)
    batch["reference_scores"] = ranked.set_index("cell_id").predicted_probability
    assert not operational.predict_approved(**batch)[1]["drift_review"]


def test_confirmed_recall_uses_sector_month_keys(batch):
    ranked, _ = operational.predict_approved(**batch)
    labels = batch["panel"][list(config.ROW_KEY)].copy()
    for sector, recall, review in [(251, 100, False), (252, 0, True), (-1, None, False)]:
        labels["target_6m"] = labels.cell_id.eq(sector).astype(int)
        result = operational.review_performance(ranked, labels, confirmed_through="2026-06-30")
        assert result["recall_pct"] == recall
        assert result["retraining_review"] is review
    with pytest.raises(ValueError):
        operational.review_performance(ranked, labels.iloc[1:], confirmed_through="2026-06-30")


def test_reject_stale_selection(batch):
    ranked, _ = operational.predict_approved(**batch)
    ranked.loc[ranked["rank"].isin([252, 253]), "selected"] ^= True
    labels = ranked[list(config.ROW_KEY)].assign(target_6m=1)
    with pytest.raises(ValueError, match="selection"):
        operational.review_performance(ranked, labels, confirmed_through="2026-06-30")


def test_spatial_grid_identifiers(batch):
    def grid_id(i):
        return f"CELL_{i:06d}_5669500"

    batch["panel"]["cell_id"] = batch["panel"].cell_id.map(grid_id)
    scores = batch["reference_scores"]
    scores.index = scores.index.map(grid_id)
    ranked, _ = operational.predict_approved(**batch)
    assert ranked.loc[ranked.selected, "cell_id"].tolist() == [grid_id(i) for i in range(252)]
    assert ranked.model_sha256.eq(batch["approval"]["model_sha256"]).all()
