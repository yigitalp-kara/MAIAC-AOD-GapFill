import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from src.revision.native_target_recheck import aggregate_native, predictions, local_cells, bit_at
from src.revision.build_daily_features import LAT, LON, SHAPE


class NativeTargetRecheckTests(unittest.TestCase):
    def test_raw_aggregation_retains_geometry_missing_and_negative_aod(self):
        f=pd.DataFrame({'pixel_id':['a','b','c','d','e'],'orbit_token':['t']*4+['u'],
                        'flat_grid_index':[1,1,2,2,1],'aod':[-.1,.3,np.nan,np.nan,.8]})
        a=aggregate_native(f).set_index(['orbit_token','flat_grid_index'])
        self.assertEqual(a.loc[('t',1),'geometry_native_pixels'],2)
        self.assertEqual(a.loc[('t',1),'observed_native_pixels'],2)
        self.assertAlmostEqual(a.loc[('t',1),'maiac_aod'],.1)
        self.assertEqual(a.loc[('t',2),'geometry_native_pixels'],2)
        self.assertEqual(a.loc[('t',2),'observed_native_pixels'],0)
        self.assertTrue(np.isnan(a.loc[('t',2),'maiac_aod']))
        with self.assertRaisesRegex(ValueError,'Duplicated'):
            aggregate_native(pd.concat([f,f.iloc[[0]]]))

    def test_native_and_equal_grid_means_differ_by_known_support(self):
        i,j=200,400;cell=i*SHAPE[1]+j
        row=SimpleNamespace(station_lat=LAT[i],station_lon=LON[j])
        pixels=pd.DataFrame({'flat_grid_index':[cell]*5+[cell+1], 'aod':[.1]*5+[1.], 'distance_km':[1.]*6})
        ex=np.zeros(np.prod(SHAPE),bool)
        r=pd.DataFrame(predictions(pixels,row,np.array([cell,cell+1]),np.array([0.,4.]),ex)).set_index(['support','minimum_native_support'])
        self.assertAlmostEqual(r.loc[('native_5km',1),'prediction'],.25)
        self.assertAlmostEqual(r.loc[('grid_5km',1),'prediction'],.55)
        self.assertAlmostEqual(r.loc[('grid_5km',5),'prediction'],.1)
        self.assertAlmostEqual(r.loc[('single_cell',5),'prediction'],.1)
        self.assertEqual(len(r),14)

    def test_empty_pixels_and_missing_values_are_not_zero_targets(self):
        i,j=200,400;cell=i*SHAPE[1]+j
        row=SimpleNamespace(station_lat=LAT[i],station_lon=LON[j])
        f=pd.DataFrame(columns=['flat_grid_index','aod','distance_km'])
        r=pd.DataFrame(predictions(f,row,np.array([cell]),np.array([0.]),np.zeros(np.prod(SHAPE),bool)))
        self.assertEqual(len(r),14);self.assertTrue(r.prediction.isna().all());self.assertEqual(r.used_native_pixels.sum(),0)

    def test_local_cells_match_full_grid_distance_for_equatorward_and_poleward_sites(self):
        from src.revision.native_collocation import distances_km
        for lat,lon in [(10.1,-29.9),(30.,20.),(49.9,69.9)]:
            ids,distances=local_cells(lat,lon)
            # A generous independent rectangle contains every possible 25-km cell.
            ii=np.flatnonzero(np.abs(LAT-lat)<1);jj=np.flatnonzero(np.abs(LON-lon)<2)
            x,y=np.meshgrid(ii,jj,indexing='ij')
            d=distances_km(LAT[x],LON[y],lat,lon)
            expected=(x*SHAPE[1]+y)[d<=25]
            np.testing.assert_array_equal(ids,expected)
            self.assertTrue((distances<=25).all())

    def test_packed_indexing_is_little_endian(self):
        original=np.array([1,0,0,1,0,0,0,1,1,0,1,0,0,0,0,0],bool)
        packed=np.packbits(original,bitorder='little');ids=np.array([0,3,7,8,10,15])
        np.testing.assert_array_equal(bit_at(packed,ids),original[ids])


if __name__=='__main__':unittest.main()
