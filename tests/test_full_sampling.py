import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.revision.full_sampling import quotas,strata,select_samples
from src.revision.streaming_samples import reservoirs


class FullSamplingTests(unittest.TestCase):
    def setUp(self):
        self.design=json.loads((Path(__file__).resolve().parents[1]/'config/full_development_samples_v1.json').read_text())

    def test_stratum_boundaries_negative_values_and_missing(self):
        np.testing.assert_array_equal(strata([-.1,.2,.5,.8,.8001,1,1.01,np.nan],[0,1,0,1,1,0,0,0]),[0,3,1,5,6,6,7,-1])

    def test_budget_is_filled_positive_and_caps_respected(self):
        rng=np.random.default_rng(17)
        for _ in range(250):
            counts=rng.integers(0,10000,8)
            for budget in [256,1024,2048]:
                q=quotas(counts,[2]*7+[1],budget)
                self.assertEqual(int(q.sum()),min(budget,int(counts.sum())))
                self.assertTrue((q<=counts).all());self.assertTrue((q[counts>0]>0).all())
                self.assertAlmostEqual(float(np.sum(q[counts>0]*counts[counts>0]/q[counts>0])),float(counts.sum()))
        np.testing.assert_array_equal(quotas([0,1,2],[2,2,1],256),[0,1,2])
        with self.assertRaises(ValueError):quotas([10]*8,[1]*8,4)

    def test_natural_sample_unchanged_and_weather_includes_failed_retrievals(self):
        n=40;f=pd.DataFrame({'orbit_token':['t']*n,'flat_grid_index':np.arange(n),'maiac_aod':np.linspace(-.1,2,n),'observed_native_pixels':np.full(n,6)})
        f.loc[::2,'maiac_aod']=np.nan;f.loc[::2,'observed_native_pixels']=0
        ex={name:np.zeros(n,bool) for name in self.design['pools']};ex['primary'][:2]=True
        for name in ex:ex[name][:2]=True
        d=self.design;d['natural_reservoir_cap']=8
        actual,info=select_samples(f,ex,np.arange(n)%2,42,d)
        expected,pop=reservoirs(f,ex,42,8,[1,5])
        self.assertEqual(info['natural'],pop)
        for col in expected.filter(regex='^rank_'):
            a=actual[actual[col]>0].set_index('flat_grid_index')[col]
            b=expected[expected[col]>0].set_index('flat_grid_index')[col]
            pd.testing.assert_series_equal(a,b)
        weather=actual[actual.weather_sample]
        self.assertTrue(weather.maiac_aod.isna().any());self.assertFalse(weather.flat_grid_index.isin([0,1]).any())
        purged,meta=select_samples(f,ex,np.arange(n)%2,42,d,False)
        self.assertFalse(purged.training_sample.any());self.assertTrue(purged.weather_sample.all())
        self.assertTrue(all(x['N']==0 and x['phase_purged'] for x in meta['natural'].values()))


if __name__=='__main__':unittest.main()
