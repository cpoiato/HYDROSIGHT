"""Verify the uncached fit boundary and the historical notebook cache contract."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from sklearn.base import BaseEstimator
from sklearn.model_selection import RandomizedSearchCV

from hydrosight.modeling import config, training


class RecordingEstimator(BaseEstimator):
    """A test-only estimator that records calls without learning a model."""

    def __init__(self, marker=42, fail=False):
        self.marker = marker
        self.fail = fail

    def fit(self, x, y):
        if self.fail:
            raise RuntimeError("Test fit failure")
        self.fit_calls_ = getattr(self, "fit_calls_", 0) + 1
        self.x_ = x
        self.y_ = y
        return self


class TestOperationalTraining(unittest.TestCase):
    def setUp(self):
        self.x = [[1], [2]]
        self.y = [0, 1]
        self.estimator = RecordingEstimator()

    def test_fresh_fit_never_uses_cache(self):
        with (
            patch.object(config, "CACHE_DIRS", None),
            patch.object(training, "_cache_key", side_effect=AssertionError("Cache key forbidden")),
            patch.object(training, "_load", side_effect=AssertionError("Cache read forbidden")),
            patch.object(training, "_save", side_effect=AssertionError("Cache write forbidden")),
            patch.object(training, "fit_or_load", side_effect=AssertionError("Cache wrapper forbidden")),
            patch.object(joblib, "hash", side_effect=AssertionError("Cache hash forbidden")),
            patch.object(joblib, "load", side_effect=AssertionError("Joblib read forbidden")),
            patch.object(joblib, "dump", side_effect=AssertionError("Joblib write forbidden")),
        ):
            # A previously fitted input must also be cloned without its learned state.
            self.estimator.fit_calls_ = 9
            first = training.fit_estimator(self.estimator, self.x, self.y)
            second = training.fit_estimator(self.estimator, self.x, self.y, "candidate")

        self.assertIsNot(first, second)
        self.assertIsNot(first, self.estimator)
        self.assertIsNot(second, self.estimator)
        for result in (first, second):
            self.assertEqual(result.fit_calls_, 1)
            self.assertEqual(result.get_params(), self.estimator.get_params())
            self.assertIs(result.x_, self.x)
            self.assertIs(result.y_, self.y)
        self.assertEqual(self.estimator.fit_calls_, 9)

    def test_fit_failure_propagates_without_retry(self):
        with patch.object(RecordingEstimator, "fit", side_effect=RuntimeError("Test fit failure")) as fit:
            with self.assertRaisesRegex(RuntimeError, "Test fit failure"):
                training.fit_estimator(self.estimator, self.x, self.y)
        fit.assert_called_once_with(self.x, self.y)

    def test_search_is_not_a_single_estimator_fit(self):
        search = RandomizedSearchCV(self.estimator, {"marker": [1, 2]})
        with patch.object(RandomizedSearchCV, "fit", side_effect=AssertionError("Search forbidden")) as fit:
            with self.assertRaisesRegex(ValueError, "Use run_randomized_search"):
                training.fit_estimator(search, self.x, self.y, "search")
        fit.assert_not_called()


class TestHistoricalCacheCompatibility(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = {version: self.root / version for version in config.CACHE_DIRS}
        self.enterContext(patch.object(config, "CACHE_DIRS", self.paths))
        self.x = [[1], [2]]
        self.y = [0, 1]
        self.estimator = RecordingEstimator()

    def cached_fit(self, **kwargs):
        return training.fit_or_load(self.estimator, self.x, self.y, "experiment",
                                    version="V3", **kwargs)

    def write_fixture(self, version="V3", name_prefix="", group=None, signature=None):
        key = training._cache_key(self.estimator, self.x, self.y)
        folder = self.paths[version]
        if group is not None:
            folder = folder / group
        folder.mkdir(parents=True, exist_ok=True)
        cached = RecordingEstimator(marker=77)
        joblib.dump({"signature": key if signature is None else signature, "estimator": cached},
                    folder / f"{name_prefix}{key}.joblib", compress=3)
        return key

    def test_cache_hit_does_not_fit_even_when_allowed(self):
        self.write_fixture()
        with (
            patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")) as fit,
            patch.object(training, "_save", side_effect=AssertionError("Cache write forbidden")) as save,
        ):
            result = self.cached_fit(allow_fit=True)
        self.assertEqual(result.marker, 77)
        fit.assert_not_called()
        save.assert_not_called()

    def test_default_cache_miss_does_not_fit_or_create_directories(self):
        with patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")) as fit:
            with self.assertRaisesRegex(training.CacheMiss, "experiment: no matching cache entry"):
                self.cached_fit()
        fit.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_allowed_cache_miss_delegates_and_persists_historical_payload(self):
        key = training._cache_key(self.estimator, self.x, self.y)
        with patch.object(training, "fit_estimator", wraps=training.fit_estimator) as fit:
            result = self.cached_fit(allow_fit=True, cache_group="nb13_final")
            fit.assert_called_once_with(self.estimator, self.x, self.y, "experiment")
        path = self.paths["V3"] / "nb13_final" / f"{key}.joblib"
        payload = joblib.load(path)
        self.assertEqual(payload["signature"], key)
        self.assertEqual(payload["estimator"].fit_calls_, 1)
        self.assertEqual(result.fit_calls_, 1)
        self.assertFalse(hasattr(self.estimator, "fit_calls_"))
        with patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")):
            reloaded = self.cached_fit(cache_group="nb13_final")
        self.assertEqual(reloaded.fit_calls_, 1)

    def test_force_fit_bypasses_existing_cache_and_replaces_it(self):
        key = self.write_fixture()
        with (
            patch.object(training, "_load", side_effect=AssertionError("Load forbidden")) as load,
            patch.object(training, "fit_estimator", wraps=training.fit_estimator) as fit,
            patch("builtins.print") as log,
        ):
            result = self.cached_fit(force_fit=True, allow_fit=False)
        load.assert_not_called()
        fit.assert_called_once_with(self.estimator, self.x, self.y, "experiment")
        log.assert_called_once_with("Training: experiment", flush=True)
        self.assertEqual(result.marker, self.estimator.marker)
        self.assertEqual(joblib.load(self.paths["V3"] / f"{key}.joblib")["estimator"].fit_calls_, 1)

    def test_failed_fit_never_saves(self):
        with (
            patch.object(training, "fit_estimator", side_effect=RuntimeError("Test fit failure")),
            patch.object(training, "_save", side_effect=AssertionError("Cache write forbidden")) as save,
        ):
            with self.assertRaisesRegex(RuntimeError, "Test fit failure"):
                self.cached_fit(allow_fit=True)
        save.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_legacy_cross_version_hit_and_isolated_group(self):
        self.write_fixture(version="V1", name_prefix="legacy_")
        with patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")):
            self.assertEqual(self.cached_fit().marker, 77)
            with self.assertRaises(training.CacheMiss):
                self.cached_fit(cache_group="nb13_final")

    def test_invalid_group_rejected_before_cache_key_or_fit(self):
        with (
            patch.object(training, "_cache_key", side_effect=AssertionError("Hash forbidden")),
            patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")),
        ):
            for group in ("../other", "folder/name", "", 123):
                with self.subTest(group=group), self.assertRaisesRegex(ValueError, "simple cache group"):
                    self.cached_fit(cache_group=group)

    def test_invalid_cache_signature_is_not_a_cache_miss(self):
        self.write_fixture(signature="invalid")
        with patch.object(training, "fit_estimator", side_effect=AssertionError("Fit forbidden")):
            with self.assertRaisesRegex(ValueError, "Invalid cache signature"):
                self.cached_fit(allow_fit=True)

    def test_historical_search_rejection_keeps_cache_empty(self):
        search = RandomizedSearchCV(self.estimator, {"marker": [1, 2]})
        with patch.object(RandomizedSearchCV, "fit", side_effect=AssertionError("Search forbidden")):
            with self.assertRaisesRegex(ValueError, "Use run_randomized_search"):
                training.fit_or_load(search, self.x, self.y, "search", version="V3", allow_fit=True)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
