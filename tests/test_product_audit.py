"""Scientific sample accounting and production-field identity safeguards."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validation.product_audit import (
    PRODUCTION_VARIABLES, audit_training_pool, metric_table, nearest_indices,
    production_collocations, read_production_points, regression_metrics, select_dates,
)


class ProductAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = pd.DataFrame({
            "date": ["2003-01-05"] * 3, "AERONET_Site": ["A", "B", "outside"],
            "station_lat": [10.025, 10.075, 40.0],
            "station_lon": [-29.975, -29.925, -29.975],
            "aeronet_aod550": [0.1, 0.2, 0.3], "is_modelling_day": [True] * 3,
        })

    def make_production(self, *, legacy=False):
        values = np.array([[[0.11, 0.12], [0.21, 0.22]]])
        variables = {}
        for index, name in enumerate(PRODUCTION_VARIABLES.values()):
            if legacy and name == "cf_rf_oi_maiac_blending":
                name = "aod_final"
            variables[name] = (("time", "lat", "lon"), values + index)
        data = xr.Dataset(variables, coords={"time": [np.datetime64("2003-01-05")],
                                             "lat": [10.025, 10.075],
                                             "lon": [-29.975, -29.925]},
                          attrs={"date": "2003-01-05"})
        path = self.root / "AOD_CF_RF_OI_2003-01-05.nc"
        data.to_netcdf(path)
        return path

    def test_point_reader_uses_blend_and_paired_indices_without_clamping(self):
        result, meta = read_production_points(self.make_production(), self.reference)
        np.testing.assert_allclose(result.production_blend[:2], [0.11, 0.22])
        np.testing.assert_allclose(result.production_rf_background[:2], [1.11, 1.22])
        self.assertTrue(np.isnan(result.production_blend.iloc[2]))
        self.assertEqual(meta["outside_grid"], 1)
        self.assertEqual(len(result), 3)

    def test_legacy_final_is_not_silently_substituted(self):
        with self.assertRaisesRegex(ValueError, "legacy aliases are not accepted"):
            read_production_points(self.make_production(legacy=True), self.reference)

    def test_wrong_day_is_rejected(self):
        reference = self.reference.copy()
        reference["date"] = "2003-01-06"
        with self.assertRaisesRegex(ValueError, "date attribute"):
            read_production_points(self.make_production(), reference)

    def test_missing_file_is_recorded_as_failure(self):
        actual, manifest = production_collocations(self.root, self.reference, 20)
        self.assertTrue(actual.empty)
        self.assertEqual(manifest["successful_date_count"], 0)
        self.assertEqual(len(manifest["failures"]), 1)

    def test_nearest_grid_boundary_ties_descending_and_nonfinite(self):
        indices, inside = nearest_indices([1.0, 2.0, 3.0], [1.5, 0.5, 0.49, np.nan])
        np.testing.assert_array_equal(indices[:2], [0, 0])
        np.testing.assert_array_equal(inside, [True, True, False, False])
        indices, inside = nearest_indices([3.0, 2.0, 1.0], [2.2])
        self.assertEqual(indices[0], 1)
        self.assertTrue(inside[0])

    def test_metrics_keep_finite_denominator_and_empty_cohorts_explicit(self):
        frame = self.reference.copy()
        frame["model_a"] = [0.2, np.nan, 0.4]
        frame["model_b"] = [0.1, 0.2, np.inf]
        per_model = metric_table(frame, ["model_a", "model_b"], stage="test")
        first = per_model[(per_model.cohort == "all") & (per_model.regime == "all") &
                          (per_model.model_column == "model_a")].iloc[0]
        self.assertEqual(first.n, 2)
        self.assertEqual(first.n_nonfinite, 1)
        common = metric_table(frame, ["model_a", "model_b"], stage="test", common_sample=True)
        both = common[(common.cohort == "all") & (common.regime == "all")]
        self.assertTrue((both.n == 1).all())
        self.assertTrue((both.common_excluded_n == 2).all())
        absent = common[(common.cohort == "non_modelling_days") & (common.regime == "all")]
        self.assertTrue((absent.n == 0).all())
        self.assertTrue(absent.rmse.isna().all())
        self.assertIsNone(regression_metrics([], [])["rmse"])

    def test_training_membership_matches_clean_pool_not_just_date(self):
        pool = pd.DataFrame({"year": [2003, 2003], "doy": [5, 5],
                             "lat": np.array([10.025, 10.075], dtype=np.float32),
                             "lon": np.array([-29.975, -29.925], dtype=np.float32),
                             "predictor": [0.2, np.nan]})
        pool.to_parquet(self.root / "dataset_V2_2003.parquet", index=False)
        reference, metadata = audit_training_pool(self.root, self.reference)
        self.assertEqual(metadata["source_rows"], 2)
        self.assertEqual(metadata["rows_after_dropna"], 1)
        self.assertTrue(reference.is_modelling_day.all())
        self.assertEqual(reference.training_pool_cell_present.tolist(), [True, False, False])

    def test_bounded_dates_include_record_endpoints(self):
        dates = pd.date_range("2003-01-01", periods=100).strftime("%Y-%m-%d")
        selected = select_dates(dates, 20)
        self.assertEqual(len(selected), 20)
        self.assertEqual(selected[0], dates[0])
        self.assertEqual(selected[-1], dates[-1])
        self.assertEqual(len(select_dates(dates, 0)), 100)


if __name__ == "__main__":
    unittest.main()
