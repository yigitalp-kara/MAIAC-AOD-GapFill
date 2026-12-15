import unittest
import numpy as np
import pandas as pd
from src.revision.tuning_min5_inputs import evaluation_block


class Min5InputTests(unittest.TestCase):
    def fixture(self):
        day = '2017-01-15'
        f = pd.DataFrame({'target_id': [0, 1, 2, 3], 'flat_grid_index': [0, 1, 2, 3],
            'orbit_token': ['20170151200T']*4, 'maiac_aod': [-.1, .2, .3, .4],
            'observed_native_pixels': [1, 5, 8, 5], 'geometry_native_pixels': [10]*4,
            'overpass_utc_ns': [pd.Timestamp(day+' 12:00').value]*4, 'cams_aod550': [.2]*4})
        m = pd.DataFrame({'case_id': ['z', 'z', 'z', 'z', 'a'], 'pool': ['primary']*5,
            'minimum_native': [1, 1, 5, 5, 5], 'sample_rank': [1, 2, 1, 2, 1], 'target_id': [0, 1, 2, 3, 2]})
        pop = pd.DataFrame([{'case_id': c, 'pool': 'primary', 'minimum_native': native, 'N': N,
            'n_256': min(N,256), 'ipw_256': N/min(N,256) if N else np.nan}
            for native in (1,5) for c,N in [('z', 2), ('a', 1), ('empty', 0)]] )
        cases = pd.DataFrame({'case_id': ['z', 'empty', 'a'], 'arm': ['calendar', 'circle', 'weather']})
        d = pd.DataFrame({'membership_row': np.arange(5)})
        for w, distance in [(0, 30.), (10, 20.), (30, 10.)]:
            d[f'distance_km_{w}'] = [distance]*4+[np.inf]; d[f'support_cells_{w}'] = [w+1]*4+[0]; d[f'nearest_grid_index_{w}'] = [0]*4+[-1]
        masks = {c: np.ones(4,bool) for c in cases.case_id}
        return [f,m,pop,cases,d,'primary',np.ones(4,bool),day,masks,['cams_aod550']]

    def test_uses_own_min5_sample_with_empty_cases_and_original_distance_rows(self):
        t,l,c = evaluation_block(*self.fixture())
        np.testing.assert_array_equal(t.target_id, [2,3])
        np.testing.assert_array_equal(l.membership_row, [2,3,4])
        np.testing.assert_array_equal(l.eval_row, [0,1,0])
        np.testing.assert_array_equal(c.case_id, ['a','empty','z'])
        np.testing.assert_array_equal(l.case_row, [2,2,0])
        self.assertTrue(np.isinf(l.distance_km_30.iloc[-1])); self.assertEqual(c.N.eq(0).sum(),1)

    def test_rejects_misaligned_distance_identity_and_missing_rank(self):
        a = self.fixture(); a[4].loc[2,'membership_row']=1
        with self.assertRaisesRegex(ValueError,'identity'): evaluation_block(*a)
        a = self.fixture(); a[1].loc[2,'sample_rank']=2
        with self.assertRaisesRegex(ValueError,'rank prefix'): evaluation_block(*a)

    def test_rejects_native_geographic_mask_and_wrong_date_leaks(self):
        for change, message in [
            (lambda a: a[0].__setitem__('observed_native_pixels', [1,5,4,5]), 'Native'),
            (lambda a: a[6].__setitem__(2,False), 'Geographic'),
            (lambda a: a[8]['z'].__setitem__(2,False), 'withheld mask'),
            (lambda a: a[0].__setitem__('orbit_token',['20180151200T']*4), 'Orbit date'),
            (lambda a: a.__setitem__(7,'2022-01-15'), 'Forbidden')]:
            a=self.fixture(); change(a)
            with self.assertRaisesRegex(ValueError,message): evaluation_block(*a)

    def test_rejects_weights_nonfinite_features_and_false_no_support(self):
        a=self.fixture(); a[2].loc[(a[2].minimum_native==5)&(a[2].case_id=='z'),'ipw_256']=2
        with self.assertRaisesRegex(ValueError,'weight'): evaluation_block(*a)
        a=self.fixture(); a[0].loc[2,'cams_aod550']=np.nan
        with self.assertRaisesRegex(ValueError,'Nonfinite'): evaluation_block(*a)
        a=self.fixture(); a[4].loc[2,'distance_km_10']=np.inf
        with self.assertRaisesRegex(ValueError,'Support/no-support'): evaluation_block(*a)

    def test_rejects_non_nested_population_and_reversed_support_windows(self):
        a=self.fixture(); a[2].loc[(a[2].minimum_native==1)&(a[2].case_id=='z'),'N']=1
        with self.assertRaisesRegex(ValueError,'not nested'): evaluation_block(*a)
        a=self.fixture(); a[4].loc[2,'distance_km_10']=40
        with self.assertRaisesRegex(ValueError,'Nested temporal'): evaluation_block(*a)


if __name__ == '__main__': unittest.main()
