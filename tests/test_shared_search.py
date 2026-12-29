"""Notebook 13 exchange contracts. No external Drive or production cache."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from hydrosight.modeling import shared_search as shared


def test_worker_ownership():
    modes = shared.MODES
    assert modes["COLAB"] == ("RF E00", *modes["XGB"])
    assert modes["RF"] == ("RF E13", "RF E16", "RF E21")
    assert not set(modes["RF"]).intersection(modes["COLAB"])
    assert set(modes["RF"] + modes["COLAB"]) == set(modes["ALL"])
    assert modes["EVALUATION"] == ()


def test_exchange_rejects_mixed_runs_and_preserves_results(tmp_path, monkeypatch):
    rows = pd.DataFrame({"cell_id": ["A", "B"], "target_6m": [0, 1],
                         "reference_date": pd.to_datetime(["2020-08-01"] * 2)})
    _, digest = shared.share_panel(tmp_path, rows)
    panel, local_digest = shared.share_panel(tmp_path)
    pd.testing.assert_frame_equal(panel, rows)
    assert digest == local_digest
    sig = shared.protocol(digest, 50)
    with pytest.raises(AssertionError):
        shared.share_panel(tmp_path, rows.iloc[::-1])
    validation = {1: rows}
    folds = {2: pd.DataFrame(columns=range(19)), 5: validation}
    assert shared.collect(tmp_path, validation, sig) is None
    result = SimpleNamespace(best_params_={"max_depth": 3}, best_score_=0.5,
                             cv_results_={"mean_test_score": [0.5]})
    def search(*args, **kwargs):
        assert kwargs["n_iter"] == 50 and kwargs["allow_fit"]
        return result

    def reload_winner(estimator, *args, **kwargs):
        assert kwargs["allow_fit"] is False and estimator.max_depth == 3
        return {}, {1: np.array([0, 1])}, {1: np.array([0.1, 0.8])}

    monkeypatch.setattr(shared.training, "run_randomized_search", search)
    monkeypatch.setattr(shared.training, "display_search_results", lambda *a, **kw: None)
    monkeypatch.setattr(shared.training, "train_model", reload_winner)
    shared.run_search(tmp_path, "RF E00", folds, sig, 50, "cpu", True)
    monkeypatch.setattr(shared.training, "run_randomized_search", lambda *a, **kw: pytest.fail())
    shared.run_search(tmp_path, "RF E00", folds, sig, 50, "cpu", False)
    labels, scores, info = shared.read_result(tmp_path, "RF E00", validation, sig)
    assert info["search"] == result.cv_results_
    np.testing.assert_array_equal(labels[1], [0, 1])
    np.testing.assert_array_equal(scores[1], [0.1, 0.8])
    with pytest.raises(ValueError, match="Incompatible"):
        shared.read_result(tmp_path, "RF E00", validation, shared.protocol(digest, 49))
    with pytest.raises(ValueError, match="rows differ"):
        shared.read_result(tmp_path, "RF E00", {1: rows.iloc[::-1]}, sig)


def test_failed_publication_preserves_last_checkpoint(tmp_path):
    path = tmp_path / "result.npz"
    path.write_bytes(b"complete")
    with pytest.raises(RuntimeError):
        with shared.training.atomic_output(path) as temp:
            temp.write_bytes(b"partial")
            raise RuntimeError("interrupted")
    assert path.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [path]


def test_search_recall_matches_verified_selection_with_ties():
    from hydrosight.modeling import evaluation

    results = {}
    for fold in range(1, 4):
        rows = pd.MultiIndex.from_product(
            [pd.date_range(f"{2019 + fold}-08-01", periods=12, freq="MS"), range(2516)],
            names=["reference_date", "cell_id"],
        ).to_frame(index=False)
        rows["target_6m"] = rows.cell_id.isin([0, 251, 252, 2516 - fold]).astype(int)
        rows["predicted_probability"] = 0.5
        results[fold] = rows.iloc[::-1]
    selected = evaluation.select_top_sectors(results)
    for frame in selected.values():
        assert frame.cell_id.tolist() == list(range(252)) * 12
    verified = evaluation.calculate_recall_top10(results, selected, verbose=False)
    assert evaluation.calculate_recall_top10(results, verbose=False) == verified == dict.fromkeys(results, 0.5)
    selected[1].iloc[0, selected[1].columns.get_loc("cell_id")] = 252
    with pytest.raises(ValueError, match="selection"):
        evaluation.calculate_recall_top10(results, selected, verbose=False)
