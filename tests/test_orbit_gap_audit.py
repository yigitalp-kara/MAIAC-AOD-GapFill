import unittest

import numpy as np
import pandas as pd

from src.revision.orbit_gap_audit import (VERSION, FEATURES, LAT, LON, SHAPE,
    donor_plan, validate_design, transferred_masks, geometry_centre, sample_targets,
    distance_summary, check_fragment)


class GapAuditTests(unittest.TestCase):
    def test_donors_are_calendar_only_reproducible_other_year_same_season(self):
        dates = [f'{year}-{month}-15' for year in range(2003, 2008) for month in ['02', '05', '08', '11']]
        first = donor_plan(dates, 3, 42)
        self.assertEqual(first, donor_plan(dates[::-1], 3, 42))
        for target, donors in first.items():
            self.assertEqual(len(donors), 3)
            self.assertTrue(all(d[:4] != target[:4] and d[5:7] == target[5:7] for d in donors))

    def test_phase_guard_includes_donors_not_only_requested_subset(self):
        dates = ['2016-02-15', '2022-02-15']
        design = {'version': VERSION, 'input_signature': 'abc', 'dates': dates,
                  'donors_per_date': 1, 'max_sampled_targets': 10, 'circle_radii_km': [100]}
        source = {'state': 'complete', 'signature': 'abc', 'dates': dates, 'completed_dates': dates}
        protocol = {'phase_years': {'development': [2003, 2016]}}
        with self.assertRaisesRegex(ValueError, 'development'):
            validate_design(design, source, protocol, ['2016-02-15'])

    def test_donor_absent_source_geometry_and_holdout_are_not_retrieval_gaps(self):
        target = {'domain': np.array([[1, 1, 1, 1, 1, 0]], bool),
                  'geometry_present': np.ones((1, 6), bool), 'retrieval_present': np.ones((1, 6), bool)}
        donor = {'domain': np.array([[1, 0, 1, 0, 1, 1]], bool),
                 'geometry_present': np.array([[1, 1, 0, 1, 1, 1]], bool),
                 'retrieval_present': np.array([[0, 0, 0, 0, 1, 0]], bool)}
        mask, withheld, retained = transferred_masks(target, donor)
        np.testing.assert_array_equal(mask, [[1, 0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(withheld, mask)
        np.testing.assert_array_equal(retained, [[0, 1, 1, 1, 1, 0]])
        self.assertFalse((mask & retained).any())

    def test_complete_shape_removed_before_target_sampling(self):
        target = {'domain': np.ones((5, 5), bool), 'geometry_present': np.ones((5, 5), bool),
                  'retrieval_present': np.ones((5, 5), bool)}
        donor = {k: v.copy() for k, v in target.items()}
        donor['retrieval_present'][1:4, 1:4] = False
        mask, withheld, retained = transferred_masks(target, donor)
        sampled, p = sample_targets(withheld, 2, 123)
        self.assertEqual(int(withheld.sum()), 9)
        self.assertEqual(len(sampled), 2)
        self.assertAlmostEqual(p, 2/9)
        self.assertAlmostEqual(len(sampled)/p, 9)
        self.assertFalse(retained[1:4, 1:4].any())

    def test_empty_case_is_kept_and_no_support_is_separate_from_finite_bins(self):
        sampled, probability = sample_targets(np.zeros((2, 3), bool), 5, 2)
        self.assertEqual(len(sampled), 0)
        self.assertEqual(probability, 0)
        record = distance_summary(np.array([0, 25, 25.1, 50, 100, 100.1, 200, 200.1, np.inf]))
        self.assertEqual(record['distance_bins_km'], {'0_25': 2, '25_50': 2, '50_100': 1,
                         '100_200': 2, 'over_200_finite': 1, 'no_support': 1})
        self.assertEqual(distance_summary([])['finite_quantiles_km'], {})

    def test_centre_can_be_unobserved_and_is_repeatable(self):
        geometry = np.zeros((5, 5), bool); geometry[2, 3] = True
        self.assertEqual(geometry_centre(geometry, 33), 13)
        self.assertEqual(geometry_centre(geometry, 34), 13)

    def fragment(self):
        f = pd.DataFrame({key: np.ones(3, dtype='f4') for key in FEATURES})
        f['flat_grid_index'] = [0, 1, 2]
        f['lat'] = LAT[0]; f['lon'] = LON[:3]
        f['geometry_native_pixels'] = [5, 5, 5]
        f['observed_native_pixels'] = [3, 2, 0]
        f['cloudy_native_pixels'] = [1, 1, 5]
        f['possible_cloud_native_pixels'] = [1, 1, 0]
        f['training_eligible'] = [1, 0, 1]
        f['maiac_aod'] = [-.02, np.nan, np.nan]
        f['residual'] = f.maiac_aod - f.cams_aod550
        f['retrieval_missing'] = [0, 0, 1]
        f['c_obs'] = [.6, .4, 0]
        f['overpass_utc_ns'] = pd.Timestamp('2003-01-05T06:00:00Z').value
        f['platform_terra'] = 1
        excluded = np.zeros(SHAPE, bool); excluded[0, 1] = True
        return f, excluded

    def test_negative_valid_target_allowed_but_holdout_or_residual_leak_rejected(self):
        frame, excluded = self.fragment()
        check_fragment(frame, '20030050600T', excluded)
        frame.loc[1, 'residual'] = .2
        with self.assertRaisesRegex(ValueError, 'Residual missingness/holdout leak'):
            check_fragment(frame, '20030050600T', excluded)

    def test_geometry_only_row_requires_predictors_even_without_target(self):
        frame, excluded = self.fragment()
        frame.loc[2, 'era5_t2m'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite predictor'):
            check_fragment(frame, '20030050600T', excluded)

    def test_retrieval_flag_does_not_mean_holdout_target_absence(self):
        frame, excluded = self.fragment()
        frame.loc[1, 'retrieval_missing'] = 1
        with self.assertRaisesRegex(ValueError, 'Retrieval flag mismatch'):
            check_fragment(frame, '20030050600T', excluded)


if __name__ == '__main__':
    unittest.main()
