import unittest
import numpy as np
import pandas as pd
from src.revision.temporal_support import retained_support, nearest_distance_km, sample_mask_targets, compose_daily
from src.revision.tuning_preparation import weather_sample


class TemporalSupportTests(unittest.TestCase):
    def test_other_platform_time_date_and_whole_mask_removed(self):
        tokens=['20170011000T','20170011005T','20170011030T','20170011035T','20170011000A','20170021000T']
        obs=np.packbits(np.eye(6,8,dtype=bool),axis=1,bitorder='little')
        mask=np.packbits([1,1,0,0,0,0,0,0],bitorder='little')
        allowed=np.array([255],dtype='u1')
        i,_,union=retained_support(tokens,obs,tokens[0],mask,allowed,30)
        self.assertEqual(i.tolist(),[0,1,2]);self.assertEqual(int(union[0]),4)
        _,_,union=retained_support(tokens,obs,tokens[0],mask,allowed,10)
        self.assertEqual(int(union[0]),0)
        with self.assertRaisesRegex(ValueError,'Unregistered'):retained_support(tokens,obs,tokens[0],mask,allowed,60)

    def test_spherical_distance_against_independent_cosine_and_empty(self):
        lat=np.array([10.,30.,50.]);lon=np.array([-29.,20.,69.]);slat=np.array([25.,49.]);slon=np.array([-25.,65.])
        a,b=np.deg2rad(lat)[:,None],np.deg2rad(slat)[None,:]
        angle=np.arccos(np.clip(np.sin(a)*np.sin(b)+np.cos(a)*np.cos(b)*np.cos(np.deg2rad(lon[:,None]-slon[None,:])),-1,1))
        np.testing.assert_allclose(nearest_distance_km(lat,lon,slat,slon),6371.0088*angle.min(axis=1),atol=1e-9)
        self.assertTrue(np.isinf(nearest_distance_km(lat,lon,[],[])).all())
        self.assertEqual(nearest_distance_km([0],[0],[0],[0])[0],0)

    def test_mask_conditional_sampling_weights_negative_values_and_nesting(self):
        f=pd.DataFrame({'orbit_token':['20170011000T']*8,'flat_grid_index':np.arange(8),'maiac_aod':[-.05,.1,.2,.3,.4,.5,np.nan,.7],'observed_native_pixels':[1,5,5,1,8,4,0,5]})
        mask=np.array([255],dtype='u1');allowed=np.array([1,1,1,1,1,1,1,0],bool)
        small,_=sample_mask_targets(f,mask,allowed,1,2,42);large,meta=sample_mask_targets(f,mask,allowed,1,20,42)
        self.assertEqual(meta['N'],6);self.assertEqual(meta['n'],6);self.assertIn(-.05,large.maiac_aod.tolist())
        self.assertEqual(small.flat_grid_index.tolist(),large.flat_grid_index.tolist()[:2])
        _,m=sample_mask_targets(f,mask,allowed,5,2,42);self.assertEqual(m['N'],3);self.assertEqual(m['inverse_probability_weight'],1.5)
        empty,m=sample_mask_targets(f,np.zeros(1,'u1'),allowed,1,2,42);self.assertTrue(empty.empty);self.assertIsNone(m['inverse_probability_weight'])

    def test_daily_incomplete_not_renormalized_or_fabricated(self):
        v=np.array([[1,1,np.nan,-.1,1],[3,np.nan,np.nan,.1,2]])
        g=np.array([[1,1,0,1,1],[3,1,0,1,1]])
        r=compose_daily(v,g,[1,1,1,1,0]);self.assertEqual(r['flag'].tolist(),[0,2,1,0,3])
        self.assertEqual(r['value'][0],2.5);self.assertEqual(r['value'][3],0)
        self.assertTrue(np.isnan(r['value'][[1,2,4]]).all());self.assertEqual(r['partial_diagnostic'][1],1)

    def test_weather_sampling_independent_of_target_and_qa(self):
        f=pd.DataFrame({'orbit_token':['20170011000T']*8,'flat_grid_index':np.arange(8),'maiac_aod':np.arange(8.)})
        excluded=np.array([0,0,1,0,0,0,1,0],bool)
        a,ma=weather_sample(f,excluded,123,3);f.maiac_aod=np.nan
        b,mb=weather_sample(f,excluded,123,3);self.assertEqual(a.flat_grid_index.tolist(),b.flat_grid_index.tolist());self.assertEqual(ma,mb)
        self.assertEqual(ma['N'],6);self.assertEqual(ma['inverse_probability_weight'],2)


if __name__=='__main__':unittest.main()
