"""Optional read-only delayed monitoring replay on the two pinned course exports."""
import hashlib
import os
from pathlib import Path

import pandas as pd
import pytest

from hydrosight.modeling import config, data_preparation, evaluation, operational, shared_search


@pytest.fixture(scope="module")
def development_exports():
    """No fitting, model files, registry, production approvals or test-period inputs."""
    location = os.getenv("HYDROSIGHT_DEVELOPMENT_REPLAY")
    if not location:
        pytest.skip("Set HYDROSIGHT_DEVELOPMENT_REPLAY to the isolated course export directory.")
    root = Path(location)
    panel_id = "a875147d24729f32f32561245a8db3877ea4ff63044fe06b2af6e7a2f85a92ed"
    archive_id = "5b12450313dac475cc8526d92228434faf22414a35777d1f8abf93b60647c690"
    for name, expected in (("development.parquet", panel_id), ("XGB_E16.npz", archive_id)):
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected

    panel, fingerprint = shared_search.share_panel(root)
    assert fingerprint == panel_id
    folds = data_preparation.prepare_temporal_folds(
        panel, "V3", extra_features=[shared_search.DIAMETER]
    )
    signature = shared_search.protocol(panel_id, config.N_ITER)
    _, scores, _ = shared_search.read_result(root, "XGB E16", folds.validation, signature)
    frames = evaluation.prepare_prediction_results(folds.validation, scores)
    return frames, archive_id


def test_development_monitoring_replay(tmp_path, development_exports):
    frames, archive_id = development_exports
    totals = dict(months=0, pending=0, reviews=0, selected=0)
    keys = list(config.ROW_KEY)
    for fold, frame in frames.items():
        # The NPZ hash stands in for release identity ONLY in this automated test.
        # The archive contains out-of-fold scores, never a production model.
        ranked = evaluation._rank_rows(frame.drop(columns=config.TARGET), ["reference_date"],
                                       config.SELECTION_BUDGET, "predicted_probability")
        ranked = ranked.assign(candidate="XGB E16", model_sha256=archive_id)
        path = tmp_path / f"development-fold-{fold}.parquet"
        ranked.to_parquet(path, index=False)
        saved = pd.read_parquet(path)
        pd.testing.assert_frame_equal(saved, ranked.reset_index(drop=True), check_exact=True)
        for date, batch in saved.groupby("reference_date"):
            assert len(batch) == 2516 and batch.selected.sum() == 252
            assert date <= pd.Timestamp("2023-07-01")
            reference = batch.set_index("cell_id").predicted_probability.sort_index().copy()
            assert reference.index.is_unique and reference.between(0, 1).all()
            labels = frame.loc[frame.reference_date == date, [*keys, config.TARGET]].iloc[::-1]
            end = date + pd.offsets.MonthEnd(6)
            assert end <= pd.Timestamp("2023-12-31")
            for cutoff in (None, end - pd.Timedelta(days=1)):
                result = operational.review_performance(batch, None, confirmed_through=cutoff)
                assert result == dict(status="pending_coverage", recall_pct=None, retraining_review=False)
                totals["pending"] += 1
            result = operational.review_performance(batch, labels, confirmed_through=end)
            positives = set(labels.loc[labels.target_6m == 1, "cell_id"])
            hits = len(positives.intersection(batch.loc[batch.selected, "cell_id"]))
            assert result["status"] == "measured"
            assert result["recall_pct"] == pytest.approx(100 * hits / len(positives))
            assert result["retraining_review"] is (5 * hits < 2 * len(positives))
            pd.testing.assert_series_equal(reference, batch.set_index("cell_id").predicted_probability.sort_index())
            totals["months"] += 1
            totals["reviews"] += int(result["retraining_review"])
            totals["selected"] += int(batch.selected.sum())
        assert len(saved) == 12 * 2516
    assert totals["months"] == 36 and totals["pending"] == 72
    assert totals["selected"] == 9072 and 0 < totals["reviews"] < 36
    print("Development monitoring replay", totals)


@pytest.fixture
def february_batch():
    # September 2023 through leap day 2024, with no real forecast or outcomes.
    ids = pd.RangeIndex(2516)
    return pd.DataFrame(dict(cell_id=ids, reference_date=pd.Timestamp("2023-09-01"),
                             candidate="XGB E16", model_sha256="0" * 64,
                             predicted_probability=0.5, rank=ids + 1, selected=ids < 252))


@pytest.mark.parametrize("coverage", ["", "NaT", pd.NA, pd.NaT, "2024-02-28"])
def test_unconfirmed_coverage_cannot_read_outcomes(february_batch, coverage):
    result = operational.review_performance(february_batch, None, confirmed_through=coverage)
    assert result == dict(status="pending_coverage", recall_pct=None, retraining_review=False)


@pytest.mark.parametrize("hits,review", [(1, True), (2, False), (3, False)])
def test_six_month_review_boundary(february_batch, hits, review):
    labels = february_batch[list(config.ROW_KEY)].copy()
    labels["target_6m"] = labels.cell_id.isin([*range(hits), *range(252, 257 - hits)]).astype(int)
    result = operational.review_performance(february_batch, labels, confirmed_through="2024-02-29")
    assert result == dict(status="measured", recall_pct=20 * hits, retraining_review=review)


def test_operational_catboost_has_a_distinct_frozen_schema():
    features = config.final_candidate_features("CatBoost")
    assert features == (*config.NOTEBOOK13_BASE_FEATURES, *config.NOTEBOOK13_SPATIAL, *config.V4_BLOCKS)
    assert len(features) == len(set(features)) == 23
    assert features != config.final_candidate_features(config.FINAL_PRIMARY)
    with pytest.raises(ValueError, match="Unknown final candidate"):
        config.final_candidate_features("CatBoost unknown")


def test_unavailable_training_inputs_do_not_create_a_bundle(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    output = tmp_path / "evidence"
    with pytest.raises(FileNotFoundError):
        operational.prepare_operational_run(root, output)
    assert not output.exists()


def test_within_fold_score_distance(development_exports):
    """Check the distance only. No release threshold or drift decision."""
    import numpy as np

    frames, _ = development_exports
    assert len(frames) == 3
    distances = []
    for frame in frames.values():
        months = frame.pivot(index=config.SECTOR_ID, columns=config.REFERENCE_DATE,
                             values="predicted_probability").sort_index(axis=1)
        assert months.shape == (config.EXPECTED_SECTORS, 12)
        assert not months.index.hasnans
        assert list(months.columns) == list(pd.date_range(months.columns[0], periods=12, freq="MS"))
        scores = months.to_numpy(dtype=float).T
        assert ((scores >= 0) & (scores <= 1)).all()
        for previous, current in zip(scores[:-1], scores[1:], strict=True):
            actual = operational._score_distance(previous, current)
            expected = np.mean(np.abs(np.sort(previous) - np.sort(current)))
            assert actual == pytest.approx(expected, abs=1e-12, rel=0)
            distances.append(actual)
    assert len(distances) == 33
    print("Within-fold distance min, median, max", np.quantile(distances, [0, .5, 1]))


@pytest.mark.parametrize("limit, value", [(True, .2), (.1, True), (.1, "0.2"), (.1, 1j)])
def test_invalid_drift_inputs_before_artifact_read(tmp_path, limit, value):
    ids = range(config.EXPECTED_SECTORS)
    panel = pd.DataFrame({config.SECTOR_ID: ids, config.REFERENCE_DATE: pd.Timestamp("2020-01-01")})
    with pytest.raises(ValueError, match="reference scores and drift limit"):
        operational.predict_approved(
            panel, tmp_path / "never-read",
            approval=dict(production_approved=True, candidate=config.FINAL_PRIMARY),
            reference_scores=pd.Series(value, index=ids), drift_limit=limit,
        )


def test_numeric_drift_inputs_reach_digest_check(tmp_path):
    ids = range(config.EXPECTED_SECTORS)
    panel = pd.DataFrame({config.SECTOR_ID: ids, config.REFERENCE_DATE: pd.Timestamp("2020-01-01")})
    path = tmp_path / "stub"
    path.write_bytes(b"invalid artifact")
    with pytest.raises(ValueError, match="differs from the approved artifact"):
        operational.predict_approved(
            panel, path, reference_scores=pd.Series(.2, index=ids), drift_limit=.1,
            approval=dict(production_approved=True, candidate=config.FINAL_PRIMARY,
                          model_sha256="0" * 64),
        )
