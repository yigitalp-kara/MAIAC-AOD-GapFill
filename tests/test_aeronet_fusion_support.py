import unittest
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from src.revision.aeronet_fusion_support import station_kernel_family, masked_nearest, queries
from src.revision.fusion_numerics import kernel_moments, R
from src.revision.fusion_family import KERNELS
from src.revision.temporal_support import unit_xyz
from src.revision.build_daily_features import LAT, LON


def distance(a,b,c,d):
    a,b,c,d = [np.deg2rad(np.asarray(v,float)) for v in (a,b,c,d)]
    h = np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))


class StationKernelTests(unittest.TestCase):
    def test_all_kernels_against_individually_masked_sources(self):
        rng=np.random.default_rng(872)
        slat,slon=rng.uniform(27,33,1600),rng.uniform(-3,3,1600)
        qlat=np.array([30.,30.01,29.,10.]);qlon=np.array([0.,.01,1.,80.])
        clat,clon=qlat+np.array([.02,-.02,.01,0]),qlon+np.array([-.02,.02,0,0])
        u,v=np.array([5.,.1,np.nan,4.]),np.array([2.,.1,2.,1.])
        inn,obs,quality=rng.normal(0,.3,1600),rng.normal(.2,.3,1600),rng.uniform(.01,1,1600)
        for chunk in [1,3]:
            actual=station_kernel_family(qlat,qlon,u,v,clat,clon,slat,slon,inn,obs,quality,chunk)
            for j in range(len(qlat)):
                keep=distance(clat[j],clon[j],slat,slon)>50
                for k,(L,a) in enumerate(KERNELS):
                    oracle=kernel_moments(qlat[j:j+1],qlon[j:j+1],u[j:j+1],v[j:j+1],slat[keep],slon[keep],inn[keep],obs[keep],quality[keep],L,a)
                    for name,value in oracle.items():
                        np.testing.assert_allclose(actual[name][k,j],value[0],rtol=3e-12,atol=2e-12)

    def test_dense_mask_nearest_expands_and_does_not_use_station_distance(self):
        slat=np.linspace(29.99,30.01,300);slon=np.linspace(-.01,.01,300)
        slat=np.r_[slat,30.,30.];slon=np.r_[slon,.54,1.2]
        qlat=np.array([30.]);qlon=np.array([.03]);clat=np.array([30.]);clon=np.array([0.])
        tree=cKDTree(unit_xyz(slat,slon))
        actual=masked_nearest(tree,unit_xyz(qlat,qlon),slat,slon,clat,clon,50.)
        keep=distance(clat[0],clon[0],slat,slon)>50
        expected=distance(qlat[0],qlon[0],slat[keep],slon[keep]).min()
        np.testing.assert_allclose(actual,[expected],atol=1e-9)
        self.assertLess(actual[0],50.)

    def test_empty_and_all_masked_sources_preserve_flags(self):
        for slat,slon in [([],[]),([30.],[0.])]:
            n=len(slat)
            actual=station_kernel_family([30.,30.],[0.,0.],[.1,np.nan],[.1,2.],[30.,30.],[0.,0.],slat,slon,np.ones(n),np.ones(n),np.ones(n))
            self.assertTrue(np.isinf(actual['nearest_km']).all())
            self.assertTrue((actual['count']==0).all())
            self.assertTrue(actual['skipped_beyond_taper'].all())
            self.assertTrue(actual['calm_fallback'][1,0])
            self.assertTrue(actual['missing_wind_fallback'][1,1])

    def test_different_station_centres_are_not_union_masked(self):
        actual=station_kernel_family([30.,30.],[0.,.01],[5.,5.],[0.,0.],
            [30.,30.],[-.02,.02],[30.,30.],[-.53,.53],[1.,-1.],[.4,.8],[1.,1.])
        self.assertLess(actual['innovation'][3,0],0.)
        self.assertGreater(actual['innovation'][3,1],0.)

    def test_invalid_dimensions_and_duplicate_support_fail(self):
        args=([30.],[0.],[5.],[1.],[30.],[0.],[30.,30.],[1.,1.],[1.,1.],[1.,1.],[1.,1.])
        with self.assertRaisesRegex(ValueError,'Duplicate'):station_kernel_family(*args)
        args=list(args);args[0]=[30.,31.]
        with self.assertRaisesRegex(ValueError,'lengths'):station_kernel_family(*args)

    def test_queries_preserve_shared_cell_missing_reference_and_model_row(self):
        gid=300*len(LON)+600
        refs=pd.DataFrame([dict(reference_row=i,date='2017-01-15',site='s'+str(i),location_id='l'+str(i),component='c',
            station_lat=float(LAT[300]),station_lon=float(LON[600])+i*.01,target_id=2,flat_grid_index=gid,
            orbit_token='20170151000T',platform='Terra',source_complete=True,observed_native_pixels=0,geometry_native_pixels=20,
            aeronet_aod550=np.nan) for i in range(2)])
        features=pd.DataFrame([dict(date='2017-01-15',target_id=2,flat_grid_index=gid,orbit_token='20170151000T',era5_u10=2.,era5_v10=3.)])
        matrix=features.drop(columns=['era5_u10','era5_v10']).assign(matrix_row=91)
        q=queries(refs,features,matrix)
        self.assertEqual(len(q),2);self.assertEqual(q.matrix_row.tolist(),[91,91])
        self.assertEqual(q.reference_row.tolist(),[0,1]);self.assertNotEqual(q.station_lon.iloc[0],q.station_lon.iloc[1])
        with self.assertRaisesRegex(ValueError,'Duplicate'):queries(pd.concat([refs,refs.iloc[:1]]),features,matrix)


if __name__=='__main__':unittest.main()
