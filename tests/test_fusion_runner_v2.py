import unittest
import pandas as pd
from scripts.run_fusion_tuning_v2 import validate_cases


class FusionCaseIdentityTests(unittest.TestCase):
    def example(self):
        ids = [f'case_{i}' for i in range(31)]
        return pd.DataFrame({'case_id': sorted(ids), 'date': ['2017-01-15']*31, 'pool': ['primary']*31}), dict.fromkeys(ids)

    def test_different_container_orders_preserve_membership_row_order(self):
        cases, masks = self.example(); before = cases.copy()
        self.assertNotEqual(cases.case_id.tolist(), list(masks))
        validate_cases(cases, masks, '2017-01-15', 'primary')
        pd.testing.assert_frame_equal(cases, before)

    def test_duplicate_or_missing_mask_is_rejected(self):
        cases, masks = self.example(); cases.loc[0, 'case_id'] = cases.loc[1, 'case_id']
        with self.assertRaisesRegex(ValueError, 'population'): validate_cases(cases, masks, '2017-01-15', 'primary')
        cases, masks = self.example(); masks['foreign'] = masks.pop('case_1')
        with self.assertRaisesRegex(ValueError, 'population'): validate_cases(cases, masks, '2017-01-15', 'primary')

    def test_wrong_date_or_geography_is_rejected(self):
        cases, masks = self.example()
        for day, pool in [('2017-01-16', 'primary'), ('2017-01-15', 'west')]:
            with self.assertRaisesRegex(ValueError, 'population'): validate_cases(cases, masks, day, pool)
