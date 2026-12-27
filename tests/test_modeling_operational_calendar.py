"""Regression tests for the dynamic calendar; all data are test-only fixtures."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from hydrosight.modeling import config, data_preparation as data


def panel_and_report(start="2016-01", end="2026-02", sector_count=11):
    """Construct a small canonical-schema panel and matching maturity report."""
    months = pd.date_range(start, end, freq="MS")
    panel = pd.MultiIndex.from_product(
        [range(sector_count), months], names=config.ROW_KEY,
    ).to_frame(index=False)
    panel[config.TARGET] = panel[config.SECTOR_ID].eq(0).astype("int8")
    for column in (*config.NOTEBOOK13_BASE_FEATURES, *config.SPATIAL_FEATURES):
        panel[column] = 0
    panel[config.NOTEBOOK13_DIAMETER] = 100.0
    panel = panel.sample(frac=1, random_state=42)
    cutoff = months[-1] + pd.DateOffset(months=config.FORECAST_HORIZON - 1)
    last_observed = cutoff + pd.DateOffset(months=1)
    snapshot = last_observed + pd.DateOffset(months=2, days=23)
    report = {
        "features": {
            "status": "PASS",
            "rows": len(panel),
            "columns": len(panel.columns),
            "predictor_columns": len(panel.columns) - len(config.EXCLUDED_COLUMNS),
            "unique_sectors": sector_count,
            "reference_dates": len(months),
            "first_reference": months[0].isoformat(),
            "last_reference": months[-1].isoformat(),
            "duplicate_keys": 0,
            "target_positive": int(panel[config.TARGET].eq(1).sum()),
            "target_negative": int(panel[config.TARGET].eq(0).sum()),
        },
        "geographic_context": {},
        "target_observation": {
            "coverage_status": "provisional",
            "cutoff_policy": "min(snapshot_month_minus_one, last_observed_month_minus_one)",
            "horizon_months": config.FORECAST_HORIZON,
            "last_observed_month": last_observed.strftime("%Y-%m"),
            "last_valid_reference": months[-1].strftime("%Y-%m"),
            "observation_end_month": cutoff.strftime("%Y-%m"),
            "source_snapshot_utc": snapshot.strftime("%Y%m%dT153107Z"),
        },
    }
    return panel, report


class TestOperationalCalendar(unittest.TestCase):
    def setUp(self):
        self.panel, self.report = panel_and_report()

    def test_current_bounds_horizon_folds_and_budget(self):
        calendar = data.build_operational_calendar(self.panel, self.report)
        self.assertEqual(calendar.first_reference, pd.Timestamp("2016-01-01"))
        self.assertEqual(calendar.last_valid_reference, pd.Timestamp("2026-02-01"))
        self.assertEqual(calendar.observation_end_month, pd.Timestamp("2026-07-01"))
        self.assertEqual(calendar.last_observed_month, pd.Timestamp("2026-08-01"))
        self.assertEqual(calendar.coverage_status, "provisional")
        self.assertEqual(calendar.source_snapshot_utc, "20261024T153107Z")
        self.assertEqual(calendar.cutoff_policy, self.report["target_observation"]["cutoff_policy"])
        self.assertEqual(len(calendar.months), 122)
        self.assertEqual(calendar.sector_count, 11)
        self.assertEqual(calendar.selection_budget, 2)
        self.assertEqual(calendar.cv_params, {
            "n_splits": 3, "test_size": 12, "gap": 5, "max_train_size": None,
        })

    def test_new_data_advances_calendar_and_population_without_historical_dates(self):
        panel, report = panel_and_report(start="2017-03", end="2026-08", sector_count=21)
        with patch.multiple(
            config,
            DEVELOPMENT_START="1900-01-01", DEVELOPMENT_END="1901-01-01",
            OUTCOMES_END="1901-06-01", TEST_START="1902-01-01",
            TEST_END="1902-12-31", RESERVE_START="1903-01-01",
            EXPECTED_SECTORS=9999, SELECTION_BUDGET=9999,
        ):
            calendar = data.build_operational_calendar(panel, report)
            folds = data.prepare_operational_folds(panel, calendar)
        self.assertEqual(calendar.first_reference, pd.Timestamp("2017-03-01"))
        self.assertEqual(calendar.last_valid_reference, pd.Timestamp("2026-08-01"))
        self.assertEqual(calendar.observation_end_month, pd.Timestamp("2027-01-01"))
        self.assertEqual(calendar.selection_budget, 3)
        self.assertEqual(folds[11][3].max(), calendar.last_valid_reference)
        self.assertEqual(folds[11][3].min(), pd.Timestamp("2025-09-01"))

    def test_fold_positions_order_and_no_target_overlap(self):
        original = self.panel.copy(deep=True)
        calendar = data.build_operational_calendar(self.panel, self.report)
        folds = data.prepare_operational_folds(self.panel, calendar)
        self.assertEqual(len(folds), 12)
        pd.testing.assert_frame_equal(folds[1], self.panel.reset_index(drop=True), check_exact=True)
        self.assertEqual(tuple(folds[2].columns), (
            *config.NOTEBOOK13_BASE_FEATURES, *config.SPATIAL_FEATURES, config.NOTEBOOK13_DIAMETER,
        ))
        starts = ["2023-03", "2024-03", "2025-03"]
        for fold, (train_idx, val_idx) in enumerate(folds[10], 1):
            train, val = folds[4][fold], folds[5][fold]
            pd.testing.assert_frame_equal(train, self.panel.iloc[train_idx], check_exact=True)
            pd.testing.assert_frame_equal(val, self.panel.iloc[val_idx], check_exact=True)
            pd.testing.assert_frame_equal(folds[6][fold], train.drop(columns=list(config.EXCLUDED_COLUMNS)))
            pd.testing.assert_series_equal(folds[7][fold], train[config.TARGET])
            pd.testing.assert_frame_equal(folds[8][fold], val.drop(columns=list(config.EXCLUDED_COLUMNS)))
            pd.testing.assert_series_equal(folds[9][fold], val[config.TARGET])
            self.assertEqual(val[config.REFERENCE_DATE].min(), pd.Timestamp(starts[fold - 1]))
            self.assertEqual(len(val), 12 * calendar.sector_count)
            self.assertEqual(
                train[config.REFERENCE_DATE].max() + pd.DateOffset(months=calendar.horizon_months),
                val[config.REFERENCE_DATE].min(),
            )
            self.assertEqual(len(np.intersect1d(train_idx, val_idx)), 0)
            self.assertLessEqual(
                val[config.REFERENCE_DATE].max() + pd.DateOffset(months=calendar.horizon_months - 1),
                calendar.observation_end_month,
            )
        pd.testing.assert_frame_equal(self.panel, original, check_exact=True)

    def test_load_full_panel_from_adjacent_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature_path = root / "features.parquet"
            report_path = root / "validation_report.json"
            self.panel.to_parquet(feature_path, index=False)
            report_path.write_text(json.dumps(self.report), encoding="utf-8")
            original = {p: p.read_bytes() for p in (feature_path, report_path)}
            panel, calendar = data.load_operational_data(feature_path)
            pd.testing.assert_frame_equal(panel, self.panel.reset_index(drop=True), check_exact=True)
            self.assertEqual(len(calendar.months), 122)
            self.assertEqual({p: p.read_bytes() for p in original}, original)
            with self.assertRaises(FileNotFoundError):
                data.load_operational_data(feature_path, root / "missing.json")

    def test_missing_report_or_metadata_rejected(self):
        for report in (None, {}, {"features": {"status": "FAIL"}},
                       {"features": self.report["features"]}):
            with self.subTest(report=report), self.assertRaises(ValueError):
                data.build_operational_calendar(self.panel, report)

    def test_invalid_observation_metadata_rejected(self):
        changes = [
            ("horizon_months", 12, "horizon"),
            ("horizon_months", True, "horizon"),
            ("last_valid_reference", "2026-03", "observation horizon"),
            ("last_valid_reference", "2026-02-01", "Invalid target observation month"),
            ("observation_end_month", "2026-08", "observation horizon"),
            ("last_observed_month", "2026-07", "conservative source bounds"),
            ("source_snapshot_utc", "20260724T153107Z", "conservative source bounds"),
            ("source_snapshot_utc", "2026-10-24", "snapshot UTC"),
            ("coverage_status", "certified", "provisional"),
            ("cutoff_policy", "", "provisional"),
        ]
        for key, value, message in changes:
            with self.subTest(field=key, value=value):
                report = copy.deepcopy(self.report)
                report["target_observation"][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    data.build_operational_calendar(self.panel, report)

    def test_stale_report_cannot_silently_change_population_or_dates(self):
        for key in ("rows", "columns", "predictor_columns", "unique_sectors",
                    "reference_dates", "first_reference", "last_reference",
                    "duplicate_keys", "target_positive", "target_negative"):
            with self.subTest(field=key):
                report = copy.deepcopy(self.report)
                report["features"][key] = -1
                with self.assertRaisesRegex(ValueError, f"report mismatch: {key}"):
                    data.build_operational_calendar(self.panel, report)

    def test_future_or_missing_reference_rows_rejected(self):
        dates = self.panel[config.REFERENCE_DATE]
        latest = self.panel.loc[dates.eq(pd.Timestamp("2026-02-01"))]
        added = latest.assign(reference_date=pd.Timestamp("2026-03-01"))
        for panel in (pd.concat([self.panel, added]),
                      self.panel.loc[~dates.eq(pd.Timestamp("2026-02-01"))]):
            with self.assertRaisesRegex(ValueError, "reported last valid reference"):
                data.build_operational_calendar(panel, self.report)
        with self.assertRaisesRegex(ValueError, "every development month"):
            data.build_operational_calendar(
                self.panel.loc[~dates.eq(pd.Timestamp("2024-01-01"))], self.report,
            )

    def test_invalid_sector_membership_and_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError, "same eligible sectors"):
            data.build_operational_calendar(self.panel.iloc[1:], self.report)
        changed = self.panel.copy()
        changed.iloc[0, changed.columns.get_loc(config.SECTOR_ID)] = 10001
        with self.assertRaisesRegex(ValueError, "same eligible sectors"):
            data.build_operational_calendar(changed, self.report)
        with self.assertRaisesRegex(ValueError, "complete and unique"):
            data.build_operational_calendar(pd.concat([self.panel, self.panel.iloc[[0]]]), self.report)

    def test_invalid_date_types_and_candidate_schema_rejected(self):
        date = config.REFERENCE_DATE
        for values in (self.panel[date].astype(str), self.panel[date].dt.tz_localize("UTC"),
                       self.panel[date] + pd.Timedelta(days=1),
                       self.panel[date] + pd.Timedelta(hours=1)):
            with self.subTest(dtype=str(values.dtype)):
                with self.assertRaisesRegex(ValueError, "monthly reference dates"):
                    data.build_operational_calendar(self.panel.assign(**{date: values}), self.report)
        with self.assertRaisesRegex(ValueError, "predictor mismatch"):
            data.build_operational_calendar(
                self.panel.drop(columns=config.NOTEBOOK13_DIAMETER), self.report,
            )
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            data.build_operational_calendar(self.panel.assign(target_6m=2), self.report)

    def test_minimum_history_and_exact_boundary(self):
        panel, report = panel_and_report(start="2020-01", end="2023-05", sector_count=2)
        with self.assertRaisesRegex(ValueError, "at least 42 months"):
            data.build_operational_calendar(panel, report)
        panel, report = panel_and_report(start="2020-01", end="2023-06", sector_count=2)
        calendar = data.build_operational_calendar(panel, report)
        folds = data.prepare_operational_folds(panel, calendar)
        self.assertEqual(len(calendar.months), 42)
        self.assertEqual(folds[4][1][config.REFERENCE_DATE].nunique(), 1)

    def test_revalidation_before_splitting(self):
        calendar = data.build_operational_calendar(self.panel, self.report)
        with self.assertRaisesRegex(ValueError, "same eligible sectors"):
            data.prepare_operational_folds(self.panel.iloc[1:], calendar)

    def test_historical_development_and_holdout_remain_frozen(self):
        with patch.object(config, "EXPECTED_SECTORS", 11):
            historical = self.panel.loc[
                self.panel[config.REFERENCE_DATE].between(config.DEVELOPMENT_START, config.DEVELOPMENT_END)
            ]
            folds = data.prepare_temporal_folds(
                historical, "V3", extra_features=(config.NOTEBOOK13_DIAMETER,),
            )
            self.assertEqual(folds[0][config.REFERENCE_DATE].min(), pd.Timestamp("2016-01-01"))
            self.assertEqual(folds[0][config.REFERENCE_DATE].max(), pd.Timestamp("2023-07-01"))
            self.assertEqual(folds[11][1].min(), pd.Timestamp("2020-08-01"))
            self.assertEqual(folds[11][3].max(), pd.Timestamp("2023-07-01"))
            self.assertEqual(list(data.holdout_months()), list(pd.date_range("2024-01", "2025-07", freq="MS")))
            with self.assertRaisesRegex(ValueError, "every development month"):
                data.validate_dataset(self.panel, "V3", extra_features=(config.NOTEBOOK13_DIAMETER,))


if __name__ == "__main__":
    unittest.main()
