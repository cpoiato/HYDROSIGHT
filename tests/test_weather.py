"""Regression tests for the imputation and preservation choices of the Weather EDA."""

import contextlib
import io
import json
import unittest
from pathlib import Path

import pandas as pd

from hydrosight.preprocessing.weather import clean_weather


class WeatherPolicyTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=9),
            "temp_mean_c": [5.0] * 9,
            "temp_min_c": [0.0] * 9,
            "temp_max_c": [10.0] * 9,
            "precip_mm": [0.0] * 9,
            "snow_cm": [0.0] * 9,
        })

    def test_short_gaps_and_unknown_precipitation(self):
        self.df.loc[2:4, "temp_mean_c"] = float("nan")
        self.df.loc[2, "precip_mm"] = float("nan")
        self.df.loc[3, "snow_cm"] = float("nan")
        cleaned, summary = clean_weather(self.df)
        self.assertEqual(summary["temp_mean_c_imputed"], 3)
        self.assertEqual(summary["precip_missing"], 1)
        self.assertEqual(summary["snow_missing"], 1)
        self.assertTrue(pd.isna(cleaned.loc[2, "precip_mm"]))

    def test_long_gaps_are_kept_and_calendar_is_not_forced(self):
        self.df = self.df.drop(index=0).reset_index(drop=True)
        self.df.loc[1:4, "temp_min_c"] = float("nan")
        cleaned, summary = clean_weather(self.df)
        self.assertEqual(summary["temp_min_c_imputed"], 0)
        self.assertEqual(cleaned["temp_min_c"].isna().sum(), 4)
        self.assertEqual(len(cleaned), 8)

    def test_clips_only_imputed_mean(self):
        self.df.loc[3, "temp_mean_c"] = float("nan")
        self.df.loc[2, "temp_mean_c"] = 10.0
        self.df.loc[4, "temp_mean_c"] = 10.0
        self.df.loc[3, "temp_max_c"] = 7.0
        cleaned, summary = clean_weather(self.df)
        self.assertEqual(cleaned.loc[3, "temp_mean_c"], 7.0)
        self.assertEqual(summary["corrected_imputed_means"], 1)

    def test_operational_period_preserves_internal_gaps_and_excludes_trailing_rows(self):
        self.df["date"] = pd.to_datetime([
            "2015-11-30", "2015-12-01", "2015-12-02",
            "2015-12-03", "2015-12-04", "2015-12-05",
            "2026-10-23", "2026-10-24", "2026-12-31"
        ])
        columns = ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]
        self.df.loc[2, columns] = float("nan")
        self.df.loc[6, columns] = float("nan")
        self.df.loc[6, "precip_mm"] = 0.0
        self.df.loc[7:8, columns] = float("nan")
        cleaned, summary = clean_weather(self.df)
        self.assertEqual(summary["start_date"], "2015-12-01")
        self.assertEqual(summary["end_date"], "2026-10-23")
        self.assertEqual(len(cleaned), 6)
        self.assertIn(pd.Timestamp("2015-12-02"), cleaned["date"].tolist())
        self.assertTrue(pd.isna(cleaned.loc[1, "precip_mm"]))
        self.assertTrue(pd.isna(cleaned.iloc[-1]["temp_mean_c_available_date"]))

    def test_availability_crossing_month_boundary(self):
        self.df["date"] = pd.date_range("2024-01-27", periods=9)
        self.df.loc[4, "temp_mean_c"] = float("nan")
        cleaned, _ = clean_weather(self.df)
        self.assertEqual(cleaned.loc[4, "date"], pd.Timestamp("2024-01-31"))
        self.assertEqual(cleaned.loc[4, "temp_mean_c_available_date"], pd.Timestamp("2024-02-01"))
        self.assertFalse(cleaned.loc[4, "temp_mean_c_available_date"] < pd.Timestamp("2024-02-01"))
        self.assertEqual(cleaned.loc[3, "temp_mean_c_available_date"], cleaned.loc[3, "date"])

    def test_corrected_mean_inherits_latest_bound_dependency(self):
        self.df.loc[2:4, "temp_mean_c"] = [10.0, float("nan"), 10.0]
        self.df.loc[3, "temp_max_c"] = 7.0
        self.df.loc[3:4, "temp_min_c"] = float("nan")
        cleaned, _ = clean_weather(self.df)
        self.assertEqual(cleaned.loc[3, "temp_mean_c"], 7.0)
        self.assertEqual(cleaned.loc[3, "temp_mean_c_available_date"], self.df.loc[5, "date"])

    def test_calendar_gap_does_not_create_false_short_gap(self):
        self.df = self.df.drop(index=3).reset_index(drop=True)
        self.df.loc[2, "temp_mean_c"] = float("nan")
        cleaned, _ = clean_weather(self.df)
        self.assertEqual(len(cleaned), 8)
        self.assertTrue(pd.isna(cleaned.loc[2, "temp_mean_c"]))
        self.assertTrue(pd.isna(cleaned.loc[2, "temp_mean_c_available_date"]))
        self.assertEqual(cleaned.loc[2, "temp_mean_c_imputed"], 0)

    def test_no_operational_observations_fails_explicitly(self):
        self.df.loc[:, ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]] = float("nan")
        with self.assertRaisesRegex(ValueError, "No valid weather"):
            clean_weather(self.df)

    def test_duplicate_dates_fail_before_interpolation(self):
        self.df.loc[1, "date"] = self.df.loc[0, "date"]
        with self.assertRaisesRegex(ValueError, "Duplicate weather dates"):
            clean_weather(self.df)

    def test_multiple_stations_fail_before_interpolation(self):
        self.df["station_id"] = "station_a"
        self.df.loc[4, "station_id"] = "station_b"
        with self.assertRaisesRegex(ValueError, "single station"):
            clean_weather(self.df)

    def run_notebook_operational_cells(self, source):
        notebook = Path(__file__).resolve().parents[1] / "src/hydrosight/eda/notebooks/03_eda_weather.ipynb"
        data = json.loads(notebook.read_text(encoding="utf-8"))
        markers = [
            "# Review weather data completeness during the modeling period",
            "# Create the cleaned weather dataset",
            "# Enforce temperature consistency for imputed mean values only",
            "# Validate temperature values and temporal availability",
        ]
        namespace = {"df": source.copy(), "pd": pd, "display": lambda *args: None}
        with contextlib.redirect_stdout(io.StringIO()):
            for marker in markers:
                matching = [
                    "".join(cell["source"]) for cell in data["cells"]
                    if cell["cell_type"] == "code"
                    and "".join(cell["source"]).startswith(marker)
                ]
                self.assertEqual(len(matching), 1, marker)
                exec(compile(matching[0], str(notebook), "exec"), namespace)
        return namespace["df_clean"]

    def test_notebook_and_python_operational_cells_are_equivalent(self):
        self.df["date"] = pd.date_range("2024-01-27", periods=9)
        self.df.loc[2:4, "temp_mean_c"] = [10.0, float("nan"), 10.0]
        self.df.loc[3, "temp_max_c"] = 7.0
        self.df.loc[3:4, "temp_min_c"] = float("nan")
        self.df.loc[4, "precip_mm"] = float("nan")
        self.df.loc[8, ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]] = float("nan")
        cleaned, _ = clean_weather(self.df)
        pd.testing.assert_frame_equal(
            self.run_notebook_operational_cells(self.df), cleaned
        )

    def test_notebook_and_python_agree_on_calendar_gaps(self):
        self.df = self.df.drop(index=3).reset_index(drop=True)
        self.df.loc[2, "temp_mean_c"] = float("nan")
        self.df["date"] += pd.Timedelta(hours=12)
        cleaned, _ = clean_weather(self.df)
        notebook_cleaned = self.run_notebook_operational_cells(self.df)
        pd.testing.assert_frame_equal(notebook_cleaned, cleaned)
        self.assertTrue(pd.isna(notebook_cleaned.loc[2, "temp_mean_c"]))

    def test_notebook_and_python_reject_the_same_invalid_inputs(self):
        duplicates = self.df.copy()
        duplicates.loc[1, "date"] = duplicates.loc[0, "date"]
        stations = self.df.assign(station_id="station_a")
        stations.loc[4, "station_id"] = "station_b"
        empty = self.df.copy()
        empty.loc[:, ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]] = float("nan")
        for source, message in [
            (duplicates, "Duplicate weather dates"),
            (stations, "single station"),
            (empty, "No valid weather"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    clean_weather(source)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_notebook_operational_cells(source)


if __name__ == "__main__":
    unittest.main()
