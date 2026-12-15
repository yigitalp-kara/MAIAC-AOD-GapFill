import unittest
import numpy as np
import pandas as pd

from src.revision.orbit_grid_builder import (expand_geometry, aggregate_fragment,
    finalize_fragment, gap_statistics, validate_design, VERSION, SHAPE)


class OrbitGridTests(unittest.TestCase):
    def setUp(self):
        self.aod = {'_FillValue': -28672, 'valid_range': [-100, 6000], 'scale_factor': .001}
        self.qa = {'_FillValue': 0, 'valid_range': [1, 65535]}

    def test_nested_footprints_do_not_shift_at_edges(self):
        small = np.array([[True, False], [False, True]])
        large = expand_geometry(small, (10, 10))
        self.assertTrue(large[:5, :5].all())
        self.assertFalse(large[:5, 5:].any())
        self.assertTrue(large[5:, 5:].all())
        with self.assertRaises(ValueError):
            expand_geometry(small, (9, 10))

    def test_clouds_fill_and_missing_targets_leave_geometry_rows(self):
        raw = np.array([[-100, 6001, 300, 800, -28672, 700]])
        qa = np.array([[1, 1, 1, 3, 1, 1]], dtype='u2')
        geom = np.array([[1, 1, 0, 1, 1, 1]], dtype=bool)
        # Three grid cells, two native pixel centres each.
        cells, inv = np.array([0, 1, 2]), np.array([0, 0, 1, 1, 2, 2])
        f, outside = aggregate_fragment(raw, qa, geom, self.aod, self.qa,
                                       np.arange(6), cells, inv)
        np.testing.assert_array_equal(f.geometry_native_pixels, [2, 1, 2])
        np.testing.assert_array_equal(f.observed_native_pixels, [1, 0, 1])
        np.testing.assert_allclose(f.aod_sum, [-.1, 0, .7])
        self.assertEqual(outside, 1)
        f2, _ = aggregate_fragment(np.full_like(raw, -28672), qa, geom, self.aod,
                                   self.qa, np.arange(6), cells, inv)
        np.testing.assert_array_equal(f2.flat_grid_index, f.flat_grid_index)
        np.testing.assert_array_equal(f2.geometry_native_pixels, f.geometry_native_pixels)
        self.assertEqual(f2.observed_native_pixels.sum(), 0)

    def test_tile_fragments_merge_counts_before_means_and_holdout_is_not_a_target(self):
        frame = pd.DataFrame({'flat_grid_index': [0, 0, 1, 2], 'aod_sum': [.2, 1.6, 0., .7],
                              'geometry_native_pixels': [1, 3, 2, 1],
                              'observed_native_pixels': [1, 2, 0, 1],
                              'cloudy_native_pixels': [0, 1, 2, 0],
                              'possible_cloud_native_pixels': [0, 0, 0, 0]})
        excluded = np.zeros(np.prod(SHAPE), dtype=bool); excluded[2] = True
        result = finalize_fragment(frame, excluded)
        self.assertAlmostEqual(result.maiac_aod.iloc[0], .6, places=6)
        self.assertAlmostEqual(result.c_obs.iloc[0], .75)
        self.assertTrue(np.isnan(result.maiac_aod.iloc[1:]).all())
        np.testing.assert_array_equal(result.training_eligible, [1, 1, 0])
        np.testing.assert_array_equal(result.retrieval_missing, [0, 1, 0])

    def test_spatial_gaps_do_not_treat_absent_geometry_as_cloud_failure(self):
        shape = (3, 5)
        g = np.ones(shape, bool); g[:, -1] = False
        obs = np.zeros(shape, bool); obs[:, 0] = True
        exclude = np.zeros(shape, bool); exclude[1, 2] = True
        table, distance, summary = gap_statistics(g, obs, np.ones(shape, bool), exclude,
                                                  lat=np.array([10., 11., 12.]),
                                                  lon=np.array([0., 1., 2., 3., 4.]))
        self.assertEqual(summary['retrieval_gap_cells'], 8)
        self.assertEqual(summary['no_geometry_cells'], 3)
        self.assertTrue(np.isnan(distance[:, -1]).all())
        self.assertTrue(np.isnan(distance[1, 2]))
        self.assertGreater(distance[0, 3], 300)
        self.assertTrue(table.touches_analysis_or_geometry_boundary.all())

    def test_no_support_is_infinite_distance_not_zero_and_zero_gaps_is_valid(self):
        grid = np.ones((2, 2), bool)
        _, dist, summary = gap_statistics(grid, ~grid, grid, ~grid,
                                          lat=np.array([10., 11.]), lon=np.array([0., 1.]))
        self.assertTrue(np.isinf(dist).all())
        self.assertEqual(summary['gap_cells_without_any_observed_support'], 4)
        components, _, summary = gap_statistics(grid, grid, grid, ~grid,
                                                 lat=np.array([10., 11.]), lon=np.array([0., 1.]))
        self.assertEqual(len(components), 0)
        self.assertEqual(summary['retrieval_gap_cells'], 0)

    def test_phase_guard_precedes_data_reads(self):
        design = {'version': VERSION, 'purpose': 'development_grid_inputs',
                  'dates': ['2016-08-24', '2022-08-24']}
        protocol = {'phase_years': {'development': [2003, 2016]}}
        validate_design(design, protocol, ['2016-08-24'])
        with self.assertRaisesRegex(ValueError, 'development'):
            validate_design(design, protocol, ['2022-08-24'])
        with self.assertRaises(ValueError):
            validate_design(design, protocol, ['2016-08-24', '2016-08-24'])


if __name__ == '__main__':
    unittest.main()
