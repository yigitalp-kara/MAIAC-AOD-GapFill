import unittest
import numpy as np
import pandas as pd
from src.revision.streaming_samples import reservoirs


class ReservoirTests(unittest.TestCase):
    def data(self):
        f=pd.DataFrame({'orbit_token':['t']*20,'flat_grid_index':np.arange(20),
                        'maiac_aod':np.arange(20,dtype=float),'observed_native_pixels':np.tile([1,6],10)})
        f.loc[0,'maiac_aod']=np.nan
        return f

    def test_exact_pools_and_nested_prefixes_with_geographic_exclusion(self):
        f=self.data();primary=np.zeros(20,bool);primary[1:3]=True
        west=primary.copy();west[10:]=True
        result,pop=reservoirs(f,{'primary':primary,'west':west},123,5,[1,5])
        self.assertEqual(pop['primary_n1']['N'],17);self.assertEqual(pop['west_n1']['N'],7)
        self.assertEqual(pop['west_n5']['N'],4);self.assertEqual(pop['west_n5']['inclusion_probability'],1)
        for name,meta in pop.items():
            rank=result['rank_'+name];chosen=result[rank>0]
            self.assertEqual(set(rank[rank>0]),set(range(1,meta['n']+1)))
            self.assertFalse(chosen.flat_grid_index.isin([0,1,2]).any())
            if name.startswith('west'):self.assertTrue((chosen.flat_grid_index<10).all())
            if name.endswith('n5'):self.assertTrue((chosen.observed_native_pixels>=5).all())
            self.assertAlmostEqual(meta['inclusion_probability']*meta['inverse_probability_weight'],1)
            self.assertEqual(int(((rank>0)&(rank<=2)).sum()),min(2,meta['N']))

    def test_stable_input_order_and_cap_prefix(self):
        f=self.data();exclude={'primary':np.zeros(20,bool)}
        a,_=reservoirs(f,exclude,42,4,[1]);b,_=reservoirs(f.iloc[::-1],exclude,42,8,[1])
        small=b[b.rank_primary_n1<=4].reset_index(drop=True)
        pd.testing.assert_frame_equal(a,small)

    def test_empty_pool_explicit_and_duplicates_rejected(self):
        f=self.data();a,p=reservoirs(f,{'empty':np.ones(20,bool)},42,8,[1])
        self.assertTrue(a.empty);self.assertIsNone(p['empty_n1']['inclusion_probability'])
        with self.assertRaises(ValueError):reservoirs(pd.concat([f,f]),{'p':np.zeros(20,bool)},42,8,[1])


if __name__=='__main__':unittest.main()
