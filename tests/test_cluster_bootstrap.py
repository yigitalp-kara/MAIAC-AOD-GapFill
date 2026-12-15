"""Regression checks against an explicit row-concatenation bootstrap."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.cluster_bootstrap import date_cluster_rmse


class DateClusterBootstrapTests(unittest.TestCase):
    def test_matches_explicit_rows_and_preserves_duplicate_date_draws(self):
        truth = np.zeros(6)
        predictions = {"A": np.array([1, 2, 3, 4, 5, 8.]), "B": np.array([4, 3, 2, 1, 0, 1.])}
        dates = ["2020-01-01"] * 4 + ["2020-01-02", "2020-01-03"]
        result = date_cluster_rmse(truth, predictions, dates, n_resamples=40, seed=7)
        groups = [np.arange(4), np.array([4]), np.array([5])]
        rng = np.random.default_rng(7)
        expected = []
        saw_duplicate = False
        for _ in range(40):
            draw = rng.integers(0, 3, size=3)
            saw_duplicate |= len(set(draw)) < 3
            rows = np.concatenate([groups[i] for i in draw])
            expected.append([np.sqrt(np.mean(pred[rows] ** 2)) for pred in predictions.values()])
        self.assertTrue(saw_duplicate)
        np.testing.assert_allclose(result.bootstrap_rmse, expected, rtol=1e-14)
        paired = result.paired_records([("A", "B")])[0]
        delta = np.asarray(expected)[:, 0] - np.asarray(expected)[:, 1]
        np.testing.assert_allclose([paired["CI_Lower"], paired["CI_Upper"]], np.quantile(delta, [.025, .975]))

    def test_common_finite_sample_excludes_nan_and_infinity_for_all_models(self):
        result = date_cluster_rmse(
            [0, 0, 0, 0, np.nan],
            {"A": [1, 100, 3, np.inf, 1], "B": [1, np.nan, 3, 1, 1]},
            ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"],
            n_resamples=20,
        )
        np.testing.assert_array_equal(result.valid_rows, [True, False, True, False, False])
        np.testing.assert_allclose(result.point_rmse, np.sqrt(5))
        self.assertEqual(result.metadata()["n_excluded_rows"], 3)
        self.assertEqual(result.metadata()["n_date_clusters"], 2)
        self.assertEqual(result.paired_records([("A", "B")])[0]["CI_Upper"], 0)

    def test_calendar_dates_group_all_repeat_rows_and_timestamp_hours(self):
        result = date_cluster_rmse(
            [0, 0, 0], {"A": [1, 3, 4]},
            ["2020-01-01T01:00:00Z", "2020-01-01T12:00:00Z", "2020-01-02T12:00:00Z"],
            n_resamples=10,
        )
        self.assertEqual(result.cluster_dates, ("2020-01-01", "2020-01-02"))
        self.assertAlmostEqual(result.point_rmse[0], np.sqrt(26 / 3))

    def test_seed_and_batch_size_reproduce_identical_paired_draws(self):
        kwargs = dict(y_true=[0, 0, 0], predictions={"A": [1, 4, 9]},
                      dates=["2020-01-01", "2020-01-02", "2020-01-03"], n_resamples=61, seed=31)
        one = date_cluster_rmse(**kwargs, batch_size=1)
        many = date_cluster_rmse(**kwargs, batch_size=17)
        np.testing.assert_array_equal(one.bootstrap_rmse, many.bootstrap_rmse)
        self.assertNotAlmostEqual(one.rmse_records()[0]["Point_RMSE"], one.rmse_records()[0]["Bootstrap_Mean_RMSE"])

    def test_one_date_and_bad_dates_fail_instead_of_pixel_bootstrap_fallback(self):
        with self.assertRaisesRegex(ValueError, "At least two dates"):
            date_cluster_rmse([0, 0], {"A": [1, 2]}, ["2020-01-01"] * 2)
        with self.assertRaisesRegex(ValueError, "valid calendar date"):
            date_cluster_rmse([0, 0], {"A": [1, 2]}, ["2020-01-01", None])
        with self.assertRaisesRegex(ValueError, "shape"):
            date_cluster_rmse([0, 0], {"A": [1]}, ["2020-01-01", "2020-01-02"])


if __name__ == "__main__":
    unittest.main()
