"""Regression tests for past-only, sector-specific temporal features.

Synthetic event counts are used only in automated tests. Production features
must consume the canonical observed sector-month history from DVC.
"""

import unittest

import pandas as pd

from hydrosight.features.feature_engineering import build_temporal_features


KEY_COLUMNS = ["cell_id", "reference_date"]
WINDOW_COLUMNS = [
    "breaks_last_1m",
    "breaks_last_3m",
    "breaks_last_6m",
    "breaks_last_12m",
    "breaks_last_24m",
    "breaks_last_36m",
    "breaks_last_60m",
]


class TemporalFeatureTests(unittest.TestCase):
    def setUp(self):
        # Intentionally unsorted, sparse observed sector-month records.
        # December 2022 is outside the 12-month window for January 2024.
        self.df_break_history = pd.DataFrame(
            [
                ("CELL_B", "2024-01-01", 8),
                ("CELL_A", "2024-01-01", 5),
                ("CELL_A", "2022-12-01", 7),
                ("CELL_B", "2023-12-01", 4),
                ("CELL_A", "2023-12-01", 1),
                ("CELL_A", "2023-01-01", 2),
                ("CELL_A", "2024-03-01", 9),
            ],
            columns=["cell_id", "month", "break_count"],
        )
        self.df_break_history["month"] = pd.to_datetime(
            self.df_break_history["month"]
        )

        # Exactly the sector/reference-month pairs to be returned.
        self.df_target = pd.DataFrame(
            [
                ("CELL_A", "2024-01-01", 1),
                ("CELL_A", "2024-02-01", 0),
                ("CELL_B", "2024-01-01", 0),
                ("CELL_B", "2024-02-01", 1),
                ("CELL_C", "2024-01-01", 0),
                ("CELL_C", "2024-02-01", 0),
            ],
            columns=["cell_id", "reference_date", "target_6m"],
        )
        self.df_target["reference_date"] = pd.to_datetime(
            self.df_target["reference_date"]
        )

    def get_results(self):
        result = build_temporal_features(
            self.df_break_history.copy(),
            self.df_target.copy(),
        )
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(
            list(result.columns),
            KEY_COLUMNS + WINDOW_COLUMNS,
        )
        self.assertFalse(
            result.duplicated(["cell_id", "reference_date"]).any()
        )
        self.assertEqual(len(result), len(self.df_target))
        windows = result[WINDOW_COLUMNS]
        self.assertFalse(windows.isna().any().any())
        self.assertTrue((windows >= 0).all().all())
        self.assertTrue(all(pd.api.types.is_integer_dtype(windows[c]) for c in WINDOW_COLUMNS))
        for shorter, longer in zip(WINDOW_COLUMNS, WINDOW_COLUMNS[1:]):
            self.assertTrue((windows[shorter] <= windows[longer]).all())
        pd.testing.assert_frame_equal(
            result[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True),
            self.df_target[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True),
        )
        self.assertEqual(
            set(zip(result["cell_id"], result["reference_date"])),
            set(zip(self.df_target["cell_id"], self.df_target["reference_date"])),
        )
        return result.set_index(["cell_id", "reference_date"])

    def test_exact_previous_12_months_excludes_current_and_future(self):
        result = self.get_results()

        # For January 2024, January–December 2023 contributes 2 + 1.
        # December 2022 (7), January 2024 (5), March 2024 (9)
        # must not contribute.
        self.assertEqual(
            result.loc[("CELL_A", pd.Timestamp("2024-01-01")), "breaks_last_12m"],
            3,
        )

        # For February 2024, February 2023–January 2024 contributes
        # December 2023 (1) plus January 2024 (5). January 2023 (2)
        # is now outside the rolling window.
        self.assertEqual(
            result.loc[("CELL_A", pd.Timestamp("2024-02-01")), "breaks_last_12m"],
            6,
        )

    def test_sector_isolation_and_months_without_recorded_breaks(self):
        result = self.get_results()

        self.assertEqual(
            result.loc[("CELL_B", pd.Timestamp("2024-01-01")), "breaks_last_12m"],
            4,
        )
        self.assertEqual(
            result.loc[("CELL_B", pd.Timestamp("2024-02-01")), "breaks_last_12m"],
            12,
        )

        # CELL_C has no recorded breaks, but must still have a feature
        # for each requested reference month.
        self.assertEqual(
            result.loc[("CELL_C", pd.Timestamp("2024-01-01")), "breaks_last_12m"],
            0,
        )
        self.assertEqual(
            result.loc[("CELL_C", pd.Timestamp("2024-02-01")), "breaks_last_12m"],
            0,
        )

    def test_all_windows_match_exact_observed_counts(self):
        result = self.get_results()
        expected = {
            ("CELL_A", "2024-01-01"): [1, 1, 1, 3, 10, 10, 10],
            ("CELL_A", "2024-02-01"): [5, 6, 6, 6, 15, 15, 15],
            ("CELL_B", "2024-01-01"): [4, 4, 4, 4, 4, 4, 4],
            ("CELL_B", "2024-02-01"): [8, 12, 12, 12, 12, 12, 12],
            ("CELL_C", "2024-01-01"): [0, 0, 0, 0, 0, 0, 0],
            ("CELL_C", "2024-02-01"): [0, 0, 0, 0, 0, 0, 0],
        }
        for (cell, reference), counts in expected.items():
            with self.subTest(cell=cell, reference=reference):
                self.assertEqual(
                    result.loc[(cell, pd.Timestamp(reference)), WINDOW_COLUMNS].tolist(),
                    counts,
                )

    def test_each_window_includes_its_lower_boundary_only(self):
        # January 2024 reference: the prior 1, 3, 6 and 12 months
        # start in December, October, July and January 2023.
        history = pd.DataFrame(
            [
                ("CELL_A", "2022-12-01", 128),
                ("CELL_A", "2023-01-01", 8),
                ("CELL_A", "2023-06-01", 16),
                ("CELL_A", "2023-07-01", 4),
                ("CELL_A", "2023-09-01", 32),
                ("CELL_A", "2023-10-01", 2),
                ("CELL_A", "2023-11-01", 64),
                ("CELL_A", "2023-12-01", 1),
                ("CELL_A", "2024-01-01", 256),
                ("CELL_A", "2024-02-01", 512),
            ],
            columns=["cell_id", "month", "break_count"],
        )
        history["month"] = pd.to_datetime(history["month"])
        target = self.df_target.iloc[[0]].copy()
        result = build_temporal_features(history, target)
        self.assertEqual(result[WINDOW_COLUMNS].iloc[0].tolist(), [1, 67, 103, 127, 255, 255, 255])

    def test_extended_windows_match_non_overlapping_12_month_blocks(self):
        # Independent test-only boundary events: offsets outside each window
        # must not leak into it, including the reference and future months.
        ref = pd.Timestamp("2024-01-01")
        history = pd.DataFrame({
            "cell_id": ["CELL_A"] * 10,
            "month": [ref + pd.DateOffset(months=offset)
                      for offset in (-61, -60, -49, -48, -37, -36, -25, -24, -12, 0)],
            "break_count": [1000, 1, 2, 4, 8, 16, 32, 64, 128, 1000],
        })
        result = build_temporal_features(history, self.df_target.iloc[[0]])
        self.assertEqual(result[WINDOW_COLUMNS].iloc[0].tolist(),
                         [0, 0, 0, 128, 192, 240, 255])

    def test_only_requested_sector_month_keys_are_returned(self):
        # A sparse target must not return the Cartesian product of its
        # sector and month identifiers, or rows for excluded sectors.
        target = self.df_target.iloc[[3, 0]].copy()
        result = build_temporal_features(self.df_break_history.copy(), target)
        pd.testing.assert_frame_equal(
            result[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True),
            target[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True),
        )
        self.assertEqual(len(result), 2)

    def test_current_and_future_events_do_not_change_any_window(self):
        target = self.df_target.loc[
            self.df_target["reference_date"] == pd.Timestamp("2024-01-01")
        ].copy()
        baseline = build_temporal_features(self.df_break_history.copy(), target)
        changed = self.df_break_history.copy()
        changed.loc[changed["month"] >= pd.Timestamp("2024-01-01"), "break_count"] += 1000
        actual = build_temporal_features(changed, target)
        pd.testing.assert_frame_equal(actual, baseline)

    def test_inputs_are_not_modified(self):
        history = self.df_break_history.copy(deep=True)
        target = self.df_target.copy(deep=True)
        build_temporal_features(history, target)
        pd.testing.assert_frame_equal(history, self.df_break_history)
        pd.testing.assert_frame_equal(target, self.df_target)

    def test_target_is_not_used_as_an_input_feature(self):
        original_target = self.df_target.copy(deep=True)
        result = self.get_results()

        self.assertNotIn("target_6m", result.columns)
        pd.testing.assert_frame_equal(self.df_target, original_target)

        changed_target = self.df_target.copy()
        changed_target["target_6m"] = 1 - changed_target["target_6m"]
        with_changed_labels = build_temporal_features(
            self.df_break_history.copy(),
            changed_target,
        )

        expected = result.reset_index().sort_values(
            ["cell_id", "reference_date"]
        ).reset_index(drop=True)
        actual = with_changed_labels.sort_values(
            ["cell_id", "reference_date"]
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()


def test_pre_2000_events_cannot_contribute_to_lag_features():
    history = pd.DataFrame({
        "cell_id": ["CELL_A"] * 3,
        "month": pd.to_datetime(["1999-12-01", "2000-01-01", "2000-02-01"]),
        "break_count": [100, 2, 3],
    })
    target = pd.DataFrame({
        "cell_id": ["CELL_A"],
        "reference_date": pd.to_datetime(["2000-02-01"]),
        "target_6m": [0],
    })
    actual = build_temporal_features(history, target)
    assert actual[WINDOW_COLUMNS].iloc[0].tolist() == [2] * len(WINDOW_COLUMNS)
    assert len(history) == 3
