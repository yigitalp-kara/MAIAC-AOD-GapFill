import unittest
import numpy as np
import pandas as pd
from src.revision.daily_target_audit import temporal_weights, compose, collapse


class DailyTargetTests(unittest.TestCase):
    def test_platform_balance_differs_from_pass_and_geometry_balance(self):
        n, p = [1, 3, 2], ['Terra', 'Terra', 'Aqua']
        np.testing.assert_allclose(temporal_weights(n, p, 'equal_overpasses'), [1/3]*3)
        np.testing.assert_allclose(temporal_weights(n, p, 'geometry_pixel_overpasses'), [1/6, 1/2, 1/3])
        np.testing.assert_allclose(temporal_weights(n, p, 'equal_platforms'), [.25, .25, .5])

    def test_missing_prediction_does_not_renormalize_complete_target_or_reference(self):
        r = compose([[.2, .2], [np.nan, .8]], [.1, .7], [1, 3], ['Terra', 'Aqua'], 'geometry_pixel_overpasses')
        self.assertTrue(np.isnan(r[0]['prediction']))
        self.assertAlmostEqual(r[0]['available_passes_diagnostic'], .2)
        self.assertAlmostEqual(r[0]['missing_geometry_weight'], .75)
        self.assertAlmostEqual(r[0]['reference_aod550'], .55)
        self.assertAlmostEqual(r[1]['reference_aod550'], .55)
        self.assertAlmostEqual(r[1]['prediction'], .65)

    def test_missing_reference_and_zero_geometry_stay_missing(self):
        r = compose([[.2], [.4]], [.1, np.nan], [1, 1], ['Terra', 'Aqua'], 'equal_overpasses')[0]
        self.assertTrue(np.isnan(r['reference_aod550']))
        self.assertAlmostEqual(r['prediction'], .3)
        r = compose([[.2], [.4]], [.1, .2], [0, 0], ['Terra', 'Aqua'], 'equal_overpasses')[0]
        self.assertEqual(r['required_passes'], 0)
        self.assertTrue(np.isnan(r['prediction']))
        self.assertTrue(np.isnan(r['available_passes_diagnostic']))

    def test_no_geometry_pass_is_excluded_by_geometry_and_negative_aod_retained(self):
        r = compose([[-.02], [np.nan]], [-.01, np.nan], [2, 0], ['Terra', 'Aqua'], 'equal_platforms')[0]
        self.assertEqual(r['prediction'], -.02)
        self.assertEqual(r['reference_aod550'], -.01)
        self.assertTrue(r['prediction_complete'])

    def test_same_utc_platforms_survive_collapse_and_method_dependent_geometry_rejected(self):
        rows = [{'date': '2003-02-07', 'AERONET_Site': 'Moldova', 'support': 'single_cell',
                 'pixel_policy': 'common_pixels', 'platform': p, 'overpass_utc': '10:05',
                 'support_geometry_native_pixels': 1, 'aeronet_aod550': .2,
                 'variant': v, 'prediction': prediction}
                for p,prediction in [('Terra', .1), ('Aqua', .5)] for v in ['equal','angle']]
        design = {'supports': ['single_cell'], 'variants': ['equal','angle'], 'temporal_rules': ['equal_overpasses']}
        f = pd.DataFrame(rows); result = collapse(f, design)
        self.assertTrue((result.required_passes == 2).all())
        np.testing.assert_allclose(result.prediction, .3)
        f.loc[0, 'support_geometry_native_pixels'] = 2
        with self.assertRaisesRegex(ValueError, 'depends'):
            collapse(f, design)


if __name__ == '__main__':
    unittest.main()
