import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.revision.target_weight_ablation import (edge_fields, edge_factor, scaled_valid,
    weight_matrix, select_geometry_measurement, aggregate_predictions, summarize, validate_design,
    validate_reference, VERSION)


def variants():
    return [{'id': 'equal', 'angle': False, 'uncertainty': False, 'uncertainty_scale': .1,
             'edge_width_pixels': 0, 'transform': 'raw'},
            {'id': 'angle', 'angle': True, 'uncertainty': False, 'uncertainty_scale': .1,
             'edge_width_pixels': 0, 'transform': 'raw'},
            {'id': 'unc', 'angle': False, 'uncertainty': True, 'uncertainty_scale': .1,
             'edge_width_pixels': 0, 'transform': 'raw'}]


class WeightTests(unittest.TestCase):
    def test_all_valid_tile_has_no_invented_edge_and_unknown_border_is_flagged(self):
        distance, unknown = edge_fields(np.ones((10, 10), bool), 3)
        self.assertTrue(np.isinf(distance).all())
        factor = edge_factor(distance, unknown, 3)
        self.assertEqual(factor[4, 4], 1.)
        self.assertTrue(np.isnan(factor[0, :]).all())

    def test_known_invalid_pixel_distance_and_width_sensitivity(self):
        geometry = np.ones((20, 20), bool); geometry[:, 0] = False
        distance, unknown = edge_fields(geometry, 6)
        self.assertEqual(distance[10, 1], 1.)
        self.assertAlmostEqual(edge_factor(distance, unknown, 3)[10, 1], (1/3)**2*(3-2/3))
        self.assertTrue(np.isnan(edge_factor(distance, unknown, 6)[0, 10]))
        self.assertEqual(edge_factor(distance, unknown, 3)[10, 10], 1.)
        np.testing.assert_equal(edge_factor(distance, unknown, 0), np.ones_like(distance))

    def test_exact_known_edge_tied_with_unknown_is_determinate(self):
        value = edge_factor(np.array([2., 3.]), np.array([2., 2.]), 5)
        self.assertTrue(np.isfinite(value[0])); self.assertTrue(np.isnan(value[1]))

    def test_packed_metadata_keeps_negative_aod_but_rejects_fill_and_out_of_range(self):
        a = {'valid_range': [-100, 6000], '_FillValue': -28672, 'scale_factor': .001}
        result = scaled_valid([-100, 6000, 6001, -28672], a)
        np.testing.assert_allclose(result[:2], [-.1, 6.])
        self.assertTrue(np.isnan(result[2:]).all())

    def test_nearest_geometry_measurement_selected_before_target_validity(self):
        clock = pd.Timestamp('2003-01-05T10:00:00Z')
        f = pd.DataFrame({'pixel_id': ['a', 'a'], 'token': ['first', 'second'],
                          'timestamp_ns': [clock.value, (clock+pd.Timedelta(minutes=5)).value],
                          'aod': [np.nan, 1.2]})
        result, duplicates = select_geometry_measurement(f, clock)
        self.assertEqual(duplicates, 1)
        self.assertTrue(np.isnan(result.aod.iloc[0]))

    def test_unavailable_uncertainty_not_zero_and_confidence_transform_is_stable(self):
        f = pd.DataFrame({'cos_vza': [.5, .5], 'uncertainty470': [np.nan, .2]})
        result = weight_matrix(f, variants())
        np.testing.assert_allclose(result[:, 0], 1.)
        np.testing.assert_allclose(result[:, 1], .25)
        self.assertTrue(np.isnan(result[0, 2]))
        self.assertAlmostEqual(result[1, 2], np.exp(-2))
        variant = {**variants()[2], 'transform': 'one_minus_exp_negative_weight'}
        value = weight_matrix(f, [variant])
        self.assertAlmostEqual(value[1, 0], -np.expm1(-np.exp(-2)))

    def fixture(self):
        pixels = pd.DataFrame({'pixel_id': ['a', 'b', 'c'], 'aod': [0., 0., 1.],
            'uncertainty470': [.1, np.nan, .1], 'cos_vza': [1., 1., .5],
            'edge_distance': [np.inf, np.inf, np.inf], 'unknown_distance': [100., 100., 100.],
            'grid_i': [0, 0, 0], 'grid_j': [0, 0, 1], 'distance_km': [1., 2., 4.]})
        row = pd.Series({'station_lat': 10.025, 'station_lon': -29.975})
        design = {'variants': variants(), 'radii_km': [25], 'minimum_native_pixels': 1,
                  'seed': 42, 'bootstrap_repetitions': 20}
        return pixels, row, design

    def test_grid_cell_means_differ_from_native_pixel_mean_and_common_pixels_are_shared(self):
        pixels, row, design = self.fixture()
        results = pd.DataFrame(aggregate_predictions(pixels, row, design))
        equal = results[(results.variant == 'equal') & (results.pixel_policy == 'method_available_pixels')].set_index('support')
        self.assertAlmostEqual(equal.loc['native_25km', 'prediction'], 1/3)
        self.assertAlmostEqual(equal.loc['grid_25km', 'prediction'], .5)
        self.assertAlmostEqual(equal.loc['single_cell', 'prediction'], 0.)
        common = results[(results.support == 'native_25km') & (results.pixel_policy == 'common_pixels')]
        self.assertTrue((common.used_native_pixels == 2).all())
        self.assertAlmostEqual(common[common.variant == 'equal'].prediction.iloc[0], .5)
        self.assertTrue((common.support_valid_target_pixels == 3).all())
        self.assertTrue((common.support_invalid_uncertainty_pixels == 1).all())

    def test_edge_exclusion_reason_is_reported_within_each_spatial_support(self):
        pixels, row, design = self.fixture()
        pixels.loc[0, 'unknown_distance'] = 1
        design['variants'].append({**variants()[0], 'id': 'edge30', 'edge_width_pixels': 30})
        results = pd.DataFrame(aggregate_predictions(pixels, row, design))
        native = results[results.support == 'native_25km']
        self.assertTrue((native.support_unknown_edge_pixels_w30 == 1).all())

    def test_no_target_rows_remain_in_report_and_missing_references_are_counted(self):
        pixels, row, design = self.fixture()
        values = aggregate_predictions(pixels, row, design)
        records = []
        for i, truth in enumerate([.2, np.nan]):
            for result in values:
                records.append({'date': '2003-01-05', 'AERONET_Site': f'site{i}',
                    'overpass_utc': '2003-01-05T10:00:00Z', 'platform': 'Terra',
                    'station_geometry_covered': True, 'aeronet_aod550': truth, **result})
        with tempfile.TemporaryDirectory() as directory:
            summarize(pd.DataFrame(records), design, Path(directory))
            metrics = pd.read_csv(Path(directory)/'metrics.csv')
            overall = metrics[(metrics.stratum == 'overall')]
            self.assertTrue((overall.geometry_clock_rows == 2).all())
            self.assertTrue((overall.reference_rows == 1).all())

    def test_phase_guard_validates_full_calendar_before_reads(self):
        dates = ['2016-02-01', '2022-02-01']
        design = {'version': VERSION, 'dates': dates, 'source_signature': 'x', 'variants': variants()}
        source = {'state': 'complete', 'signature': 'x', 'completed_dates': dates}
        with self.assertRaisesRegex(ValueError, 'development'):
            validate_design(design, source, {'phase_years': {'development': [2003, 2016]}}, dates[:1])

    def test_same_nominal_utc_on_two_platforms_is_two_distinct_references(self):
        base = pd.DataFrame({'AERONET_Site': ['Moldova']*2,
            'overpass_utc': ['2003-02-07T10:05:00Z']*2, 'platform': ['Terra', 'Aqua'],
            'clock_uses_aod_or_qa': [False]*2})
        validate_reference(base)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_reference(pd.concat([base, base.iloc[:1]]))
        pixels, row, design = self.fixture()
        values = aggregate_predictions(pixels, row, design)
        records = [{**b, 'date': '2003-02-07', 'station_geometry_covered': True,
                    'aeronet_aod550': .2, **value}
                   for b in base.to_dict('records') for value in values]
        with tempfile.TemporaryDirectory() as directory:
            summarize(pd.DataFrame(records), design, Path(directory))
            metrics = pd.read_csv(Path(directory)/'metrics.csv')
            overall = metrics[metrics.stratum == 'overall']
            self.assertTrue((overall.n == 2).all())
            self.assertTrue((overall.dates == 1).all())


if __name__ == '__main__':
    unittest.main()
