import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from src.revision.fusion_inputs import aligned_innovations,audit_innovations
from scripts.prepare_fusion_innovations import make_plan,PROJECT


class FakeReader:
    def field(self,dataset,param,time):
        self_check=(dataset=='cams' and param==210207)
        if not self_check:raise ValueError('Unexpected predictor')
        y=np.array([10.,20.,30.]);x=np.array([-10.,0.,10.]);values=y[:,None]*.01+x[None,:]*.02+time.hour*.1
        return RegularGridInterpolator((y,x),values),{'valid_time':time.isoformat()}

    def sample(self,dataset,param,time,lat,lon):
        from src.revision.subdaily import temporal_support
        value=np.zeros(len(lat));provenance=[]
        for when,weight in temporal_support(time,3):
            f,meta=self.field(dataset,param,when);value+=weight*f(np.column_stack([lat,lon]));provenance.append({**meta,'weight':weight})
        return value,provenance


class FusionInputTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame(dict(orbit_token=['20170011030T','20170010900T','20170011030T'],flat_grid_index=[0,1,3],
            observed_native_pixels=[1,5,2],geometry_native_pixels=[3,5,6],maiac_aod=np.array([-.05,.5,.8],dtype='f4')))

    def test_own_clock_signed_innovation_identity_and_independent_audit(self):
        f=self.fixture();lat=np.array([15.,25.]);lon=np.array([-5.,5.]);d,p=aligned_innovations(f,FakeReader(),lat,lon,'2017-01-01')
        expected=np.array([.15-.1+1.05,.15+.1+.9,.25+.1+1.05],dtype='f4');np.testing.assert_array_equal(d.cams_aod550,expected)
        np.testing.assert_array_equal(d.innovation,f.maiac_aod.to_numpy(dtype='f8')-expected.astype('f8'))
        features=f[['orbit_token','flat_grid_index']].copy();features['cams_aod550']=expected
        a=audit_innovations(f,d,p,FakeReader(),lat,lon,features);self.assertEqual(a['independent_clock_bilinear_checks'],3)
        self.assertTrue((d.innovation<0).all())
        changed=d.copy();changed.loc[0,'innovation']+=.1
        with self.assertRaises(AssertionError):audit_innovations(f,changed,p,FakeReader(),lat,lon,features)

    def test_forbidden_dates_duplicate_counts_and_nonfinite_rejected(self):
        f=self.fixture();lat=np.array([15.,25.]);lon=np.array([-5.,5.]);reader=FakeReader()
        for frame,day in [(f,'2022-01-01'),(f,'2017-01-02'),(pd.concat([f,f.iloc[:1]]),'2017-01-01'),
                          (f.assign(observed_native_pixels=9),'2017-01-01'),(f.assign(maiac_aod=np.nan),'2017-01-01')]:
            with self.assertRaises(ValueError):aligned_innovations(frame,reader,lat,lon,day)

    def test_full_source_plan_and_calibration_test_guard(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_06/tuning_features_v1/plan.json').is_file():
            self.skipTest('Requires the generated tuning_features_v1 study plan')
        config=PROJECT/'config/fusion_numerics_v1.json';p=make_plan(config)
        self.assertEqual(len(p['dates']),1067);self.assertFalse(p['verification_subset'])
        self.assertEqual(p['L_km'],[20,40,80,120]);self.assertEqual(p['aspect_ratios'],[1,2,4])
        with self.assertRaisesRegex(ValueError,'Invalid verification'):make_plan(config,['2022-01-01'])


if __name__=='__main__':unittest.main()
