"""Small synthetic-array checks; these do not execute the real-data pilot."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import netCDF4
import numpy as np
import pandas as pd

from src.revision import run_experiments as experiment


PROJECT = Path(__file__).resolve().parents[1]


class RevisionExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=PROJECT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.daily = self.root / 'daily'
        self.daily.mkdir()
        self.protocol = json.loads((PROJECT / 'config/revision_protocol.json').read_text())
        self.manifest = {
            'development_dates': ['2003-03-01', '2012-03-20'],
            'tuning_cases': [
                {'target_date': '2017-03-11', 'donor_date': '2017-03-04'},
                {'target_date': '2018-03-21', 'donor_date': '2018-03-14'},
            ],
        }

    def daily_fixture(self, date, *, donor=False, timing=False):
        lat, lon = np.arange(23., 29.), np.arange(17., 23.)
        values = np.arange(36, dtype=np.float32).reshape(6, 6)
        path = self.daily / f'{date}.nc'
        with netCDF4.Dataset(path, 'w') as ds:
            ds.createDimension('lat', len(lat))
            ds.createDimension('lon', len(lon))
            ds.createVariable('lat', 'f8', ('lat',))[:] = lat
            ds.createVariable('lon', 'f8', ('lon',))[:] = lon
            ds.date = date
            names = [f for f in experiment.FEATURES if f not in ('lat', 'lon')]
            names += ['maiac_aod', 'legacy_maiac_aod', 'c_obs']
            for index, name in enumerate(dict.fromkeys(names)):
                field = ds.createVariable(name, 'f4', ('lat', 'lon'), fill_value=np.nan)
                field[:] = .01 * values + index * .001
                if name == 'cams_aod550':
                    field[:] = .2 + .002 * values
                elif name in ('maiac_aod', 'legacy_maiac_aod'):
                    field[:] = .05 + .02 * values
                    if donor:
                        field[:, 1:4] = np.nan
                elif name == 'c_obs':
                    field[:] = .6
            # The builder writes unsigned counts, including masked/fill values.
            count = ds.createVariable('observation_count', 'u4', ('lat', 'lon'), fill_value=np.uint32(4294967295))
            count[:] = np.ones((6, 6), dtype=np.uint32)
            if donor:
                count[:, 1:4] = 0
            count[0, 0] = np.uint32(4294967295)
            if timing:
                field = ds.createVariable(experiment.TIMING_FIELD, 'f4', ('lat', 'lon'), fill_value=np.nan)
                field[:] = np.tile([-.5, 1., -3., 3.1, 0., 5.], (6, 1))
        return path

    def plan_files(self):
        protocol_path, manifest_path = self.root / 'protocol.json', self.root / 'manifest.json'
        protocol_path.write_text(json.dumps(self.protocol))
        manifest_path.write_text(json.dumps(self.manifest))
        return protocol_path, manifest_path

    def arguments(self, out):
        protocol, manifest = self.plan_files()
        return ['--daily-dir', str(self.daily), '--protocol', str(protocol),
                '--manifest', str(manifest), '--out-dir', str(out), '--candidate-set', 'fast',
                '--train-samples-per-day', '9', '--test-samples-per-mask', '4',
                '--n-jobs', '1', '--bootstrap-reps', '25', '--seed', '42']

    def populate_daily(self):
        for date in self.manifest['development_dates']:
            self.daily_fixture(date)
        for index, case in enumerate(self.manifest['tuning_cases']):
            self.daily_fixture(case['target_date'], timing=(index == 0))
            self.daily_fixture(case['donor_date'], donor=True)

    def test_phase_guard_precedes_all_array_access(self):
        for phase, date in [('calibration', '2020-03-01'), ('final_test', '2022-03-01')]:
            for field in ['development_dates', 'target_date', 'donor_date']:
                with self.subTest(phase=phase, field=field):
                    original = deepcopy(self.manifest)
                    if field == 'development_dates':
                        self.manifest[field][0] = date
                    else:
                        self.manifest['tuning_cases'][0][field] = date
                    with patch.object(experiment.netCDF4, 'Dataset') as reader:
                        with self.assertRaisesRegex(ValueError, 'not permitted'):
                            experiment.main(self.arguments(self.root / 'forbidden'))
                        reader.assert_not_called()
                    self.manifest = original
        with patch.object(experiment.netCDF4, 'Dataset') as reader:
            with self.assertRaisesRegex(ValueError, 'not authorised'):
                experiment.read_daily(self.daily, '2022-01-01', {'2003-01-01'})
            reader.assert_not_called()

    def test_protocol_cannot_relabel_final_dates_as_development(self):
        self.protocol['phase_years']['development'] = [2003, 2025]
        with self.assertRaisesRegex(ValueError, 'frozen'):
            experiment.validate_plan(self.protocol, self.manifest)

    def test_donor_must_differ_and_repeated_cases_rejected(self):
        self.manifest['tuning_cases'][0]['donor_date'] = self.manifest['tuning_cases'][0]['target_date']
        with self.assertRaisesRegex(ValueError, 'differ'):
            experiment.validate_plan(self.protocol, self.manifest)
        self.manifest['tuning_cases'] = [self.manifest['tuning_cases'][1]] * 2
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            experiment.validate_plan(self.protocol, self.manifest)

    def test_unsigned_masked_counts_and_optional_timing(self):
        date = '2017-03-11'
        self.daily_fixture(date, timing=True)
        grid = experiment.read_daily(self.daily, date, {date})
        self.assertTrue(np.isnan(grid.fields['observation_count'][0, 0]))
        self.assertFalse(experiment.observed(grid)[0, 0])
        self.assertEqual(grid.identity['timing_offset_status'], 'available')
        self.assertEqual(grid.feature('lat').shape, (6, 6))
        other = '2018-03-21'
        self.daily_fixture(other)
        self.assertEqual(experiment.read_daily(self.daily, other, {other}).identity['timing_offset_status'], 'not_available')

    def test_spherical_holdout_buffer_and_half_open_region(self):
        bounds = self.protocol['spatial_holdout']
        lat = np.array([30., 30., 30., 24.5, 23., 35.])
        lon = np.array([25., 19., 18., 25., 25., 25.])
        np.testing.assert_array_equal(experiment.training_exclusion(lat, lon, bounds),
                                      [True, True, False, True, False, True])
        self.assertFalse(experiment.inside_region(np.array([35.]), np.array([25.]), bounds)[0])

    def test_uniform_sample_weights_restore_population(self):
        eligible = np.arange(100).reshape(10, 10) % 3 == 0
        selected, weight, population = experiment.sample_indices(eligible, 7, 42)
        np.testing.assert_array_equal(selected, experiment.sample_indices(eligible, 7, 42)[0])
        self.assertEqual(len(np.unique(selected)), 7)
        self.assertTrue(eligible.ravel()[selected].all())
        self.assertEqual(population, eligible.sum())
        self.assertAlmostEqual(weight * len(selected), population)

    def test_entire_gap_removed_from_support_before_subsampling(self):
        gap = np.zeros((8, 8), dtype=bool)
        gap[:, 2:6] = True
        observed = np.ones_like(gap)
        withheld, retained = experiment.mask_partition(observed, observed, gap, np.ones(gap.shape))
        selected, _, _ = experiment.sample_indices(withheld, 3, 42)
        self.assertEqual(withheld.sum(), 32)
        self.assertEqual(len(selected), 3)
        self.assertFalse((retained & gap).any())
        self.assertFalse(retained.ravel()[selected].any())

    def test_spherical_nearest_distance_and_no_support(self):
        distance = experiment.nearest_distance(np.array([60.]), np.array([1.]), np.array([60.]), np.array([0.]))
        expected = experiment.great_circle_distance_km(60., 1., 60., 0.)
        self.assertAlmostEqual(distance[0], expected)
        self.assertTrue(np.isinf(experiment.nearest_distance(np.array([0.]), np.array([0.]), [], [])[0]))

    def test_weighted_bootstrap_matches_explicit_repeated_date_rows(self):
        truth = np.array([0., 1., 2., 3.])
        predictions = {'A': np.array([1., 2., 6., 5.]), 'B': np.array([2., 1., 7., 2.])}
        dates = np.array(['a', 'a', 'b', 'c'])
        weights = np.array([2., 2., 8., 3.])
        result = experiment.weighted_date_bootstrap(truth, predictions, dates, weights, 31, 13)
        expected = []
        for draw in np.random.default_rng(13).integers(3, size=(31, 3)):
            rows = np.concatenate([np.flatnonzero(dates == ['a', 'b', 'c'][index]) for index in draw])
            expected.append([np.sqrt(np.average((prediction[rows] - truth[rows]) ** 2, weights=weights[rows]))
                             for prediction in predictions.values()])
        np.testing.assert_allclose(result['samples'], expected)
        np.testing.assert_allclose(result['point'], [np.sqrt(np.average((p-truth)**2, weights=weights)) for p in predictions.values()])
        self.assertEqual(result['n_dates'], 3)
        self.assertFalse(np.allclose(result['point'], result['samples'].mean(axis=0)))

    def test_bootstrap_common_finite_sample_and_insufficient_dates(self):
        result = experiment.weighted_date_bootstrap([0, 0, 0], {'A': [1, np.nan, 4], 'B': [1, 8, 4]},
                                                   ['a', 'a', 'b'], [2, 8, 4], 11, 42)
        self.assertEqual(result['n_rows'], 2)
        np.testing.assert_array_equal(result['samples'][:, 0], result['samples'][:, 1])
        result = experiment.weighted_date_bootstrap([0, 0], {'A': [1, 2]}, ['a', 'a'], [2, 8], 11, 42)
        self.assertEqual(result['status'], 'insufficient_dates')
        self.assertNotIn('samples', result)

    def test_timing_metric_boundaries_and_unavailable_are_not_invented(self):
        frame = pd.DataFrame({'date': ['2017-03-11'] * 6, 'mask_type': ['natural'] * 6,
                              'region': ['other'] * 6, 'maiac_true': [0.] * 6,
                              'sample_weight': [1., 2., 3., 4., 5., 6.], 'distance_km': [0.] * 6,
                              'CAMS': [1.] * 6, experiment.TIMING_FIELD: [.5, -1., 3., -3.1, np.nan, np.inf]})
        rows = pd.DataFrame(experiment.metric_records(frame))
        rows = rows[(rows.mask_type == 'all') & (rows.region == 'all')
                    & (rows.stratum_axis == 'absolute_timing_offset_hours')].set_index('stratum')
        self.assertEqual(rows.loc['<1', 'n_sampled_rows'], 1)
        self.assertEqual(rows.loc['1-3', 'n_sampled_rows'], 2)
        self.assertEqual(rows.loc['>3', 'n_sampled_rows'], 1)
        self.assertEqual(rows.loc['1-3', 'represented_grid_cell_occurrences'], 5.)

    def test_dry_run_never_opens_arrays_or_creates_outputs(self):
        self.populate_daily()
        output = self.root / 'dry'
        with patch.object(experiment.netCDF4, 'Dataset') as reader, patch.object(experiment.RandomForestRegressor, 'fit') as fit:
            self.assertEqual(experiment.main(self.arguments(output) + ['--dry-run']), 0)
            reader.assert_not_called()
            fit.assert_not_called()
        self.assertFalse(output.exists())

    def test_small_end_to_end_immutable_fresh_fit_and_full_mask_outputs(self):
        self.populate_daily()
        output = self.root / 'experiment'
        self.assertEqual(experiment.main(self.arguments(output)), 0)
        status = json.loads((output / 'status.json').read_text())
        self.assertEqual(status['state'], 'complete')
        self.assertEqual(status['models_fit'], 6)
        self.assertFalse(status['final_test_accessed'])
        self.assertFalse(status['calibration_accessed'])
        training = pd.read_parquet(output / 'training_samples.parquet')
        self.assertEqual(set(training.date), set(self.manifest['development_dates']))
        self.assertFalse(experiment.training_exclusion(training.lat.to_numpy(), training.lon.to_numpy(), self.protocol['spatial_holdout']).any())
        for path in (output / 'models').glob('*.joblib'):
            bundle = joblib.load(path)
            self.assertEqual(bundle['metadata']['rf_parameters'], bundle['model'].get_params())
            self.assertEqual(bundle['metadata']['training_dates'], sorted(self.manifest['development_dates']))
            self.assertEqual(bundle['type'], 'direct' if path.name.startswith('M6') else 'residual')
            if path.name.startswith('S1'):
                self.assertNotIn('lat', bundle['features'])
                self.assertNotIn('lon', bundle['features'])
                self.assertEqual(bundle['metadata']['target'], 'residual')
        records = json.loads((output / 'mask_manifest.json').read_text())
        self.assertEqual(len(records), 6)
        for record in records:
            mask = np.load(output / 'masks' / f'{record["case_id"]}.npz')
            self.assertFalse((mask['full_gap'] & mask['retained']).any())
            self.assertTrue(mask['withheld'].ravel()[mask['sampled_flat_indices']].all())
            self.assertAlmostEqual(record['sample_count'] * record['sampling_weight'], record['mask_population'])
        predictions = pd.read_parquet(output / 'all_tuning_predictions.parquet')
        first = predictions.date == self.manifest['tuning_cases'][0]['target_date']
        self.assertTrue(predictions.loc[first, experiment.TIMING_FIELD].notna().all())
        self.assertTrue(predictions.loc[~first, experiment.TIMING_FIELD].isna().all())
        self.assertTrue(any(r['timing_offset_status'] == 'not_available' for r in records))
        self.assertEqual(len(experiment.prediction_columns(predictions)), 13)
        paired = pd.read_csv(output / 'date_bootstrap_paired.csv')
        self.assertTrue(paired.few_dates_caution.all())
        self.assertFalse(paired.final_validation.any())
        self.assertTrue((paired.model_A.str.startswith('M6__') & paired.model_B.str.contains('__oi_')).any())
        with patch.object(experiment.netCDF4, 'Dataset') as reader:
            with self.assertRaisesRegex(FileExistsError, 'immutable'):
                experiment.main(self.arguments(output))
            reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
