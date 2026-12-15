import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.revision import time_alignment_experiment as experiment


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.design = json.loads((experiment.PROJECT/'config/time_alignment_development_v2.json').read_text())
        self.protocol = json.loads((experiment.PROJECT/'config/revision_protocol.json').read_text())

    def test_phase_guard_precedes_raw_reads(self):
        dates, years = experiment.validate_dates(self.design, self.protocol)
        self.assertEqual(len(dates), 75)
        self.assertTrue(set(range(2003, 2017)) == years)
        with self.assertRaisesRegex(ValueError, 'Non-development'):
            experiment.validate_dates({**self.design, 'dates': ['2022-03-01']}, self.protocol)
        old_design = json.loads((experiment.PROJECT/'config/time_alignment_development_v1.json').read_text())
        with self.assertRaisesRegex(ValueError, 'overpass_only'):
            experiment.validate_dates(old_design, self.protocol)

    def test_geometry_clock_survives_missing_native_target(self):
        obs = pd.DataFrame({'AERONET_Site': ['Dahkla']*4, 'station_lat': [23.7]*4, 'station_lon': [-16.]*4,
                            'datetime_utc': pd.to_datetime(['2012-04-18T10:55Z','2012-04-18T11:05Z',
                                                           '2012-04-18T13:55Z','2012-04-18T14:05Z']),
                            'aeronet_aod550': [.1, .2, .3, .4]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'raw.hdf'
            path.write_bytes(b'fixture')
            geometry = [{'site': 'Dahkla', 'platform': platform, 'token': token, 'path': str(path),
                         'time': pd.Timestamp(stamp), 'geometry_pixels_5km': 10, 'station_geometry_covered': True}
                        for platform, token, stamp in [('Terra','a','2012-04-18T11:00Z'), ('Aqua','b','2012-04-18T14:00Z')]]
            with patch.object(experiment, 'raw_files', return_value=[path]), \
                 patch.object(experiment, 'extract_geometry', return_value=geometry), \
                 patch.object(experiment.nc, 'extract_tile', return_value=([], [], {})):
                frame, record = experiment.collect_day('2012-04-18', obs, self.protocol, self.design)
            self.assertEqual(len(frame), 2)
            self.assertTrue(frame.native_aod550_r25.isna().all())
            self.assertTrue((frame.aeronet_n == 2).all())
            self.assertFalse(frame.clock_uses_aod_or_qa.any())
            self.assertEqual(frame.platform.tolist(), ['Terra','Aqua'])

    def test_predictors_use_same_clock_for_empty_and_observed_target(self):
        calls = []
        class Reader:
            def raw_features(self, stamp, lat, lon):
                calls.append(stamp)
                return {'cams': {'aod550': np.full(len(lat), .2)}}, {}
        frame = pd.DataFrame({'date': ['2012-04-18']*2, 'station_lat':[25., 24.], 'station_lon':[-16.,-17.],
                              'overpass_utc':['2012-04-18T11:05:00+00:00']*2,
                              'native_aod550_r25':[np.nan, .8]})
        augmented, _ = experiment.add_predictors(frame, Reader())
        self.assertEqual(calls, ['2012-04-18T11:05:00+00:00'])
        np.testing.assert_allclose(augmented.aligned_cams_aod550, [.2,.2])
        self.assertFalse(any(name.startswith('noon_') for name in augmented.columns))

    def test_date_bootstrap_repeated_rows_do_not_inflate_cluster_count(self):
        f = pd.DataFrame({'date': ['2012-04-18']*100, 'aeronet_aod550':[.2]*100,
                          'aligned_cams_aod550':[.2]*100})
        result = experiment.date_bootstrap(f, 100, 42)
        self.assertEqual(result['dates'], 1)
        self.assertEqual(result['status'], 'fewer_than_30_development_dates')

    def test_availability_does_not_hide_large_native_error(self):
        f = pd.DataFrame({'date':['2012-04-18']*2,'AERONET_Site':['a','b'],'platform':['Terra','Aqua'],
                          'station_lon':[-16.,-15.],
                          'aeronet_aod550':[.1,.1], 'native_aod550_r25':[.1,2.],
                          'single_cell_equal_aod550_r25':[.1,np.nan],
                          'grid_neighbourhood_equal_aod550_r25':[.1,.1],
                          'single_cell_legacy_weighted_aod550_r25':[.1,np.nan],
                          'aligned_cams_aod550':[.1,.1]})
        metrics = experiment.paired_metrics(f, {**self.design, 'radii_km':[25]})
        native = metrics[(metrics.stratum=='overall') & (metrics.method=='native_aod550_r25')].set_index('sample_definition')
        self.assertEqual(native.loc['common','n'], 1)
        self.assertEqual(native.loc['method_available','n'], 2)
        self.assertGreater(native.loc['method_available','rmse'], 1.)
        self.assertEqual(native.loc['common','excluded_estimator_rows'], 1)
        self.assertNotIn('cams_timing', set(metrics.comparison))
        self.assertFalse(metrics.method.str.startswith('noon_').any())

    def test_bootstrap_reports_aligned_accuracy_without_noon_comparator(self):
        f = pd.DataFrame({'date':pd.date_range('2012-01-01', periods=30).strftime('%Y-%m-%d'),
                          'aeronet_aod550':[.2]*30,'aligned_cams_aod550':[.3]*30})
        result = experiment.date_bootstrap(f, 100, 42)
        self.assertAlmostEqual(result['estimate'], .1)
        np.testing.assert_allclose(result['percentile_95_interval'], [.1,.1])
        self.assertNotIn('difference', result)


if __name__ == '__main__':
    unittest.main()
