import unittest
import numpy as np
import pandas as pd
from src.revision.geometry_clock import geometry_mask, clocks_for_site


class GeometryClockTests(unittest.TestCase):
    def test_clock_has_no_aod_qa_input_and_rejects_night_fill_range(self):
        attrs = {'valid_range': [0, 10000], '_FillValue': -28672, 'scale_factor': .0001}
        view = np.array([[[5000, 5000, -28672, 10001, 5000]]])
        sun = np.array([[[5000, 0, 5000, 5000, -10]]])
        np.testing.assert_array_equal(geometry_mask(view, attrs, sun, attrs), [[[True, False, False, False, False]]])

    def test_same_platform_bounded_span_and_sites(self):
        parts = [{'site': site, 'platform': platform, 'time': pd.Timestamp(t, tz='UTC')}
                 for site, platform, t in [('a', 'Terra', '2012-01-01T10:00'),
                                          ('a', 'Terra', '2012-01-01T10:08'),
                                          ('a', 'Terra', '2012-01-01T10:16'),
                                          ('a', 'Aqua', '2012-01-01T10:02'),
                                          ('b', 'Terra', '2012-01-01T10:04')]]
        groups = clocks_for_site(parts, 'a', 10)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 2])
        self.assertTrue(all(len({p['platform'] for p in g}) == 1 for g in groups))


if __name__ == '__main__':
    unittest.main()
