import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("subdaily_plan", ROOT / "scripts/plan_subdaily_downloads.py")
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class PlanTests(unittest.TestCase):
    def test_full_calendar_once_per_dataset_and_separate_pilot(self):
        m = plan.make_manifest(["2003-02-07", "2019-09-13"])
        for dataset in ("cams", "era5"):
            jobs = [j for j in m["jobs"] if j["dataset"] == dataset]
            self.assertEqual([j["phase"] for j in jobs[:2]], ["pilot", "pilot"])
            dates = [d for j in jobs if j["phase"] == "archive" for d in j["expected_dates"]]
            self.assertEqual(len(dates), 8401)
            self.assertEqual(len(set(dates)), 8401)
            self.assertIn("2004-02-29", dates)
            self.assertIn("2024-02-29", dates)
            self.assertEqual((min(dates), max(dates)), ("2003-01-01", "2025-12-31"))

    def test_pilot_phase_guard_and_duplicate_guard(self):
        for dates in [["2020-01-01"], ["2025-12-31"], ["2003-01-01"] * 2]:
            with self.assertRaises(ValueError):
                plan.make_manifest(dates)

    def test_cams_brackets_entire_spatial_domain_and_has_all_times(self):
        j = plan.make_job("cams", ["2012-03-20"], "pilot", "2012-03-20")
        self.assertEqual(j["request"]["date"], ["2012-03-20/2012-03-20"])
        self.assertEqual(j["expected_hours"], [f"{h:02}:00" for h in range(0, 24, 3)])
        n, w, s, e = j["request"]["area"]
        self.assertTrue(n >= 50 and w <= -30 and s <= 10 and e >= 70)
        self.assertEqual((e-w)/.75+1, j["expected_grid"]["Ni"])
        self.assertEqual((n-s)/.75+1, j["expected_grid"]["Nj"])

    def test_era5_includes_interval_parameters_and_valid_hours(self):
        j = plan.make_job("era5", ["2012-03-20"], "pilot", "2012-03-20")
        self.assertEqual(len(j["expected_hours"]), 24)
        self.assertIn(235055, j["expected_param_ids"])
        self.assertIn(145, j["expected_param_ids"])
        self.assertEqual(len(j["expected_param_ids"]), 14)
        self.assertEqual(j["request"]["product_type"], ["reanalysis"])

    def test_cams_discontinuous_dates_rejected(self):
        with self.assertRaises(ValueError):
            plan.make_job("cams", ["2012-03-20", "2012-03-22"], "pilot", "bad")

    def test_request_month_boundaries_rejected(self):
        with self.assertRaises(ValueError):
            plan.make_job("era5", ["2012-03-31", "2012-04-01"], "pilot", "bad")


if __name__ == "__main__":
    unittest.main()
