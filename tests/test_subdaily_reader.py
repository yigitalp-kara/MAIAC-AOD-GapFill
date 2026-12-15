from datetime import datetime, timezone
import json

import eccodes as ec
import numpy as np
import unittest
import tempfile
from pathlib import Path

from src.revision.subdaily import (SubdailyReader, build_index, index_path, stat_identity,
    temporal_support, validate_semantics)


def message(hour, value, *, day=20120101, param=165, forecast=False):
    h = ec.codes_grib_new_from_samples('regular_ll_sfc_grib1')
    try:
        settings = {'Ni': 3, 'Nj': 3, 'latitudeOfFirstGridPointInDegrees': 10.,
                    'latitudeOfLastGridPointInDegrees': 0., 'longitudeOfFirstGridPointInDegrees': 330.,
                    'longitudeOfLastGridPointInDegrees': 340., 'iDirectionIncrementInDegrees': 5.,
                    'jDirectionIncrementInDegrees': 5., 'dataDate': day, 'dataTime': 600 if forecast else hour*100,
                    'paramId': param, 'step': hour-6 if forecast else 0}
        for k, v in settings.items():
            ec.codes_set(h, k, v)
        # Known plane at lat=[10,5,0], lon=[-30,-25,-20].
        vals = value + np.array([10., 5., 0.])[:, None] + np.array([-30., -25., -20.])[None, :]
        ec.codes_set_values(h, vals.ravel())
        return ec.codes_get_message(h)
    finally:
        ec.codes_release(h)


def source(tmp_path, messages, hours, *, duplicates=False, dataset='era5', params=(165,)):
    p = tmp_path/'sample.grib'
    p.write_bytes(b''.join(messages))
    return {'id': 'sample', 'dataset': dataset, **stat_identity(p), 'recorded_sha256': None,
            'expected_count': len(messages), 'dates': ['2012-01-01'], 'hours': hours,
            'params': list(params), 'grid': {'gridType': 'regular_ll', 'Ni': 3, 'Nj': 3,
                                          'longitudeOfFirstGridPointInDegrees': -30.},
            'allow_identical_duplicates': duplicates}


class SubdailyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_validity_forecast_space_time_and_no_extrapolation(self):
        tmp_path = self.tmp_path
        s = source(tmp_path, [message(9, 100, forecast=True), message(10, 200, forecast=True)], ['09:00', '10:00'])
        build_index(s, tmp_path)
        with SubdailyReader([s], tmp_path, allowed_years=[2012]) as reader:
            v, info = reader.sample('era5', 165, '2012-01-01T09:30:00Z', 7.5, -27.5)
            np.testing.assert_allclose(v, 130., atol=1e-7)
            assert info[0]['dataTime'] == 600
            assert info[0]['validityTime'] == 900
            with self.assertRaisesRegex(ValueError, 'No acquired support'):
                reader.sample('era5', 165, '2012-01-01T10:01:00Z', 7.5, -27.5)
            with self.assertRaises(ValueError):
                reader.sample('era5', 165, '2012-01-01T09:30:00Z', 15., -27.5)
            with self.assertRaisesRegex(ValueError, 'not authorised'):
                reader.sample('era5', 165, '2022-01-01T09:30:00Z', 7.5, -27.5)


    def test_identical_duplicates_single_record_conflicts_rejected(self):
        tmp_path = self.tmp_path
        msg = message(12, 100.)
        s = source(tmp_path, [msg, msg], ['12:00'], duplicates=True)
        result = build_index(s, tmp_path)
        assert result['identical_duplicates'] == 1
        assert result['unique_coordinates'] == 1
        with SubdailyReader([s], tmp_path, allowed_years=[2012]) as reader:
            v, info = reader.sample('era5', 165, '2012-01-01T12:00:00Z', 5, -25)
            np.testing.assert_allclose(v, 80, atol=1e-7)
            assert info[0]['message_offset'] == 0
        index_path(s, tmp_path).unlink()
        s = source(tmp_path, [msg, message(12, 200.)], ['12:00'], duplicates=True)
        with self.assertRaisesRegex(ValueError, 'Conflicting duplicate'):
            build_index(s, tmp_path)
        assert not index_path(s, tmp_path).exists()


    def test_unexpected_duplicate_and_missing_coordinate_rejected(self):
        tmp_path = self.tmp_path
        msg = message(12, 1.)
        s = source(tmp_path, [msg, msg], ['12:00'])
        with self.assertRaisesRegex(ValueError, 'Unexpected duplicate'):
            build_index(s, tmp_path)
        s = source(tmp_path, [msg], ['12:00', '13:00'])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            build_index(s, tmp_path)


    def test_source_change_invalidates_even_cached_values(self):
        tmp_path = self.tmp_path
        s = source(tmp_path, [message(12, 100.)], ['12:00'])
        build_index(s, tmp_path)
        with SubdailyReader([s], tmp_path, allowed_years=[2012]) as reader:
            reader.sample('era5', 165, '2012-01-01T12:00:00Z', 5, -25)
            with open(s['path'], 'ab') as f:
                f.write(b'x')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                reader.sample('era5', 165, '2012-01-01T12:00:00Z', 5, -25)


    def test_midnight_and_interval_semantics(self):
        support = temporal_support('2012-01-01T23:30:00Z', 3)
        assert support[0][0].isoformat() == '2012-01-01T21:00:00+00:00'
        assert support[1][0].isoformat() == '2012-01-02T00:00:00+00:00'
        np.testing.assert_allclose(support[1][1], 5/6, atol=1e-7)
        interval = temporal_support('2012-01-01T23:30:00Z', 1, interval=True)
        assert interval == [(datetime(2012, 1, 2, tzinfo=timezone.utc), 1.)]
        assert temporal_support('2012-01-01T12:00:00Z', 1, interval=True)[0][0].hour == 12
        header = {'stepType': 'accum', 'stepUnits': 1, 'startStep': 5, 'endStep': 6, 'typeOfLevel': 'surface', 'level': 0}
        validate_semantics(header, 145)
        with self.assertRaisesRegex(ValueError, 'one-hour'):
            validate_semantics({**header, 'startStep': 0}, 145)
        with self.assertRaisesRegex(ValueError, 'one-hour'):
            validate_semantics(header, 235055)

    def test_soil_layer_is_not_a_surface_level(self):
        header = {'stepType': 'instant', 'typeOfLevel': 'depthBelowLandLayer', 'level': 0,
                  'topLevel': 0, 'bottomLevel': 7}
        validate_semantics(header, 39)
        with self.assertRaisesRegex(ValueError, 'soil layer'):
            validate_semantics({**header, 'bottomLevel': 28}, 39)


    def test_interpolate_wind_components_before_speed(self):
        tmp_path = self.tmp_path
        # At this point (-20 spatial plane), winds reverse across the interval.
        s = source(tmp_path, [message(9, 30), message(10, 10), message(9, 20, param=166),
                              message(10, 20, param=166)], ['09:00', '10:00'], params=(165, 166))
        build_index(s, tmp_path)
        with SubdailyReader([s], tmp_path, allowed_years=[2012]) as reader:
            u, _ = reader.sample('era5', 165, '2012-01-01T09:30:00Z', 5, -25)
            v, _ = reader.sample('era5', 166, '2012-01-01T09:30:00Z', 5, -25)
            np.testing.assert_allclose(np.hypot(u, v), 0, atol=1e-7)


    def test_ambiguous_sources_rejected(self):
        tmp_path = self.tmp_path
        s = source(tmp_path, [message(12, 100.)], ['12:00'])
        build_index(s, tmp_path)
        with self.assertRaisesRegex(ValueError, 'Ambiguous source'):
            SubdailyReader([s, s], tmp_path, allowed_years=[2012])

if __name__ == "__main__":
    unittest.main()
