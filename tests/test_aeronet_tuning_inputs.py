import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_tuning_inputs import crop_statistics,link_references


class InputTests(unittest.TestCase):
    def test_crop_keeps_negative_values_and_missing_counts(self):
        aa={'valid_range':[-100,5000],'_FillValue':-28672,'scale_factor':.001}
        qq={'valid_range':[0,65535],'_FillValue':65535}
        raw=np.array([[-50,200,-28672,300],[50,100,200,400]])
        qa=np.array([[1,1,1,3],[3,2,1,1]],dtype='u2')
        g=np.array([[1,1,1,1],[1,1,0,0]],bool)
        r=crop_statistics(raw,qa,g,aa,qq)
        np.testing.assert_array_equal(r['geometry_native_pixels'],[4,2])
        np.testing.assert_array_equal(r['observed_native_pixels'],[2,0])
        np.testing.assert_allclose(r['aod_sum'],[.15,0])
        np.testing.assert_array_equal(r['cloudy_native_pixels'],[1,1])
        np.testing.assert_array_equal(r['possible_cloud_native_pixels'],[0,1])

    def fixtures(self):
        refs=pd.DataFrame({'location_id':['a','a','a','b'], 'orbit_token':['t1','t2','a1','t1'],
            'flat_grid_index':[0,0,0,0],'platform':['Terra','Terra','Aqua','Terra'],
            'observed_n1':[True,False,True,True],'observed_n5':[True,False,True,True],
            'actual_gap_n1':[False,True,False,False],'actual_gap_n5':[False,True,False,False],
            'aeronet_aod550':[.1,.4,.9,.2],'reference_complete':[True]*4})
        cells=pd.DataFrame({'orbit_token':['t1','t2','a1'],'flat_grid_index':[0]*3,'target_id':[0,1,2],
            'geometry_native_pixels':[10,20,10],'observed_native_pixels':[5,0,10],
            'cloudy_native_pixels':[0,20,0],'possible_cloud_native_pixels':[0]*3,'maiac_aod':[.1,np.nan,.8]})
        coverage=pd.DataFrame({'location_id':['a','b','c'],'source_complete':[True,False,True]})
        return refs,cells,coverage

    def test_duplicate_station_cell_links_and_daily_estimands(self):
        refs,cells,coverage=self.fixtures();q,d=link_references(refs,cells,100,coverage);d=d.set_index('location_id')
        np.testing.assert_array_equal(q.reference_row,[100,101,102,103])
        np.testing.assert_allclose(q.weight_geometry,[.25,.5,.25,1])
        np.testing.assert_allclose(q.weight_equal_platforms,[.25,.25,.5,1])
        self.assertAlmostEqual(d.loc['a','aeronet_aod550_geometry'],.45)
        self.assertAlmostEqual(d.loc['a','aeronet_aod550_equal_platforms'],.575)
        self.assertAlmostEqual(d.loc['a','missing_geometry_weight_n1'],.5)
        self.assertFalse(d.loc['b','primary_reference_eligible'])
        self.assertFalse(d.loc['c','reference_complete'])
        self.assertTrue(np.isnan(d.loc['c','aeronet_aod550_geometry']))

    def test_incomplete_reference_is_not_renormalized(self):
        refs,cells,coverage=self.fixtures();refs.loc[1,['reference_complete','aeronet_aod550']]=[False,np.nan]
        q,d=link_references(refs,cells,0,coverage);a=d.set_index('location_id').loc['a']
        self.assertFalse(a.reference_complete);self.assertTrue(np.isnan(a.aeronet_aod550_geometry))
        self.assertAlmostEqual(q[q.location_id.eq('a')].weight_geometry.sum(),1.)

    def test_mismatched_native_mask_fails(self):
        refs,cells,coverage=self.fixtures();cells.loc[0,'observed_native_pixels']=0
        with self.assertRaises(ValueError):link_references(refs,cells,0,coverage)


if __name__=='__main__':unittest.main()
