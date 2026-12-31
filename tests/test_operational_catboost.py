"""Synthetic contract tests only. No notebook data or monitoring measurements."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from hydrosight.modeling import config, operational, training

NAME = config.OPERATIONAL_CATBOOST
FEATURES = list(config.final_candidate_features(NAME))


def test_frozen_catboost():
    assert len(FEATURES) == 23
    assert FEATURES[-2:] == ["breaks_61_120m", "breaks_121_192m"]
    assert not any("diameter" in column for column in FEATURES)
    with pytest.raises(ValueError, match="CPU"):
        training.build_final_estimator(NAME, device="cuda")


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    pytest.importorskip("catboost")
    path = tmp_path_factory.mktemp("cat") / "test.cbm"
    features = pd.DataFrame(0, index=range(40), columns=FEATURES)
    features[FEATURES[0]] = np.arange(len(features)) % 2
    model = training.fit_estimator(training.build_final_estimator(NAME, n_jobs=1),
                                   features, features[FEATURES[0]].to_numpy())
    model.save_model(str(path))
    return path


def test_native_order(artifact, monkeypatch):
    raw = artifact.read_bytes()
    model = operational.load_catboost(raw)
    assert model.tree_count_ == 500 and model.feature_names_ == FEATURES
    monkeypatch.setattr(config, "V4_BLOCKS", config.V4_BLOCKS[::-1])
    with pytest.raises(ValueError, match="predictor order"):
        operational.load_catboost(raw)


def test_forecast_and_maturity(artifact, monkeypatch):
    # Bypass the out-of-scope distance computation for this fixture only.
    monkeypatch.setattr(operational, "_score_distance", lambda *_: 0.0)
    ids = np.arange(2516)
    panel = pd.DataFrame(0, index=ids, columns=FEATURES[::-1])
    panel["cell_id"] = ids[::-1]
    panel["reference_date"] = pd.Timestamp("2030-01-01")
    approval = dict(candidate=NAME, model_sha256="0" * 64)
    def forecast():
        return operational.predict_approved(
            panel, artifact, approval=approval, reference_scores=pd.Series(0., index=ids),
            drift_limit=0.5)[0]

    with pytest.raises(ValueError, match="approval"):
        forecast()
    approval["production_approved"] = True
    with pytest.raises(ValueError, match="artifact"):
        forecast()
    approval["model_sha256"] = sha256(artifact.read_bytes()).hexdigest()
    panel[FEATURES[0]] = np.inf
    with pytest.raises(ValueError, match="finite"):
        forecast()
    panel[FEATURES[0]] = 0
    ranked = forecast()
    assert ranked.loc[ranked.selected, "cell_id"].tolist() == list(range(252))
    assert ranked.predicted_probability.between(0, 1).all()
    for hits in (39, 40):
        outcomes = panel[list(config.ROW_KEY)].copy()
        outcomes[config.TARGET] = ((outcomes.cell_id < hits) | (outcomes.cell_id >= 2516 - (100 - hits))).astype(int)
        review = operational.review_performance
        assert review(ranked, outcomes, confirmed_through="2030-06-29")["status"] == "pending_coverage"
        report = review(ranked, outcomes, confirmed_through="2030-06-30")
        assert report["recall_pct"] == hits
        assert report["retraining_review"] == (hits < 40)


def test_native_package(artifact, tmp_path):
    flavor = pytest.importorskip("mlflow.catboost")
    output = tmp_path / "model"
    digest = sha256(artifact.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest"):
        operational.package_catboost(artifact, output, expected_sha256="0" * 64)
    assert not output.exists()
    operational.package_catboost(artifact, output, expected_sha256=digest)
    assert (output / "catboost.cbm").read_bytes() == artifact.read_bytes()
    assert flavor.load_model(str(output)).feature_names_ == FEATURES
    with pytest.raises(FileExistsError):
        operational.package_catboost(artifact, output, expected_sha256=digest)
