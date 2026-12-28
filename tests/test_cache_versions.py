"""Check that optional library upgrades only invalidate the affected models."""
import pytest
from sklearn.ensemble import RandomForestClassifier

from hydrosight.modeling import training


@pytest.mark.parametrize("module, classifier, package", [
    ("catboost", "CatBoostClassifier", "catboost"),
    ("interpret.glassbox", "ExplainableBoostingClassifier", "interpret-core"),
    ("imblearn.ensemble", "BalancedRandomForestClassifier", "imbalanced-learn"),
])
def test_model_cache_tracks_only_its_own_library(monkeypatch, module, classifier, package):
    model = getattr(pytest.importorskip(module), classifier)()
    forest = RandomForestClassifier()
    version = training.metadata.version

    def key(estimator):
        return training._cache_key(estimator, [[1], [2]], [0, 1])

    original = key(model)
    reference = key(forest)
    for changed in ("catboost", "interpret-core", "imbalanced-learn"):
        monkeypatch.setattr(training.metadata, "version",
                            lambda name: "updated" if name == changed else version(name))
        assert (key(model) != original) == (changed == package)
        assert key(forest) == reference
