import unittest
import numpy as np
import pandas as pd
from src.revision.tuning_inputs import membership_distances,audit_distances,target_features,support_pools
from src.revision.subdaily import VARIABLES


class TuningInputTests(unittest.TestCase):
    def fixture(self):
        lat=np.linspace(10,50,6);lon=np.linspace(-30,70,8);size=len(lat)*len(lon)
        tokens=['20170151000T','20170151005T','20170151025T','20170151000A','20170161000T']
        rng=np.random.default_rng(42);obs=rng.random((5,size))>.4
        obs5=obs & (rng.random((5,size))>.3)
        observed={1:np.packbits(obs,axis=1,bitorder='little'),5:np.packbits(obs5,axis=1,bitorder='little')}
        mask=np.arange(size)%4==0
        masks={'partial':np.packbits(mask,bitorder='little'),'all':np.packbits(np.ones(size,bool),bitorder='little')}
        targets=pd.DataFrame({'target_id':np.arange(5),'orbit_token':tokens[:3]+tokens[:2],'flat_grid_index':[0,4,8,12,16]})
        members=pd.DataFrame([{'case_id':c,'pool':p,'minimum_native':n,'target_id':i,'sample_rank':i+1}
                             for c in masks for p in ['primary','held'] for n in [1,5] for i in range(5)])
        allowed={'primary':np.ones(size,bool),'held':np.arange(size)>size//2}
        return targets,members,tokens,observed,masks,allowed,lat,lon

    def test_all_rows_against_full_haversine_and_empty_support(self):
        args=self.fixture();dist,detail=membership_distances(*args)
        comparisons=audit_distances(args[0],args[1],dist,*args[2:],count=len(args[1]))
        self.assertEqual(comparisons,len(args[1])*3)
        no=args[1].case_id.eq('all')
        self.assertTrue(np.isinf(dist.loc[no,'distance_km_30']).all())
        self.assertTrue((dist.loc[no,'nearest_grid_index_30']==-1).all())

    def test_wrong_platform_next_date_and_masked_observations_cannot_affect_distances(self):
        args=list(self.fixture());a,_=membership_distances(*args)
        changed={k:v.copy() for k,v in args[3].items()}
        for v in changed.values():v[3:]=255
        args[3]=changed;b,_=membership_distances(*args)
        pd.testing.assert_frame_equal(a,b)
        corrupt=b.copy();corrupt.loc[0,'distance_km_30']=0
        with self.assertRaisesRegex(ValueError,'haversine'):
            audit_distances(args[0],args[1],corrupt,*args[2:],count=len(args[1]))

    def test_held_band_support_uses_exclusion_not_validation_core(self):
        z={'primary_excluded':np.array([False,False,True,False]),
           'west_excluded':np.array([True,True,False,False]),
           'central_excluded':np.array([False,True,True,False]),
           'east_excluded':np.array([False,False,False,True])}
        p=support_pools(z)
        np.testing.assert_array_equal(p['west'],[False,False,False,True])
        np.testing.assert_array_equal(p['east'],[True,True,False,False])

    def test_feature_identity_negative_targets_and_own_token_time(self):
        class Reader:
            def raw_features(self,stamp,lat,lon):
                raw={d:{n:np.full(len(lat),stamp.hour+stamp.minute/60) for n in v.values()} for d,v in VARIABLES.items()}
                return raw,{'time':str(stamp)}
        targets=pd.DataFrame({'target_id':[5,2],'orbit_token':['20170151030T','20170151300A'],
                              'flat_grid_index':[0,3],'maiac_aod':np.array([-.05,.2],dtype='f4')})
        result,provenance=target_features(targets,Reader(),np.array([20.,30.]),np.array([0.,10.]),'2017-01-15')
        np.testing.assert_array_equal(result.target_id,[2,5])
        np.testing.assert_allclose(result.cams_aod550,[13.,10.5])
        np.testing.assert_allclose(result.maiac_aod,[.2,-.05])
        np.testing.assert_array_equal(result.platform_terra,[0,1])
        with self.assertRaisesRegex(ValueError,'Cross-date'):
            target_features(targets,Reader(),np.array([20.,30.]),np.array([0.,10.]),'2017-01-16')


if __name__=='__main__':unittest.main()
