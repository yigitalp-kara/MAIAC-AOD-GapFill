import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_daily_scores import compose,masks,weights

class DailyTests(unittest.TestCase):
    def inputs(self):
        d=pd.DataFrame(dict(location_id=['a','b','c'],site=['a','b','c'],component=['x','y','z'],geometry_fragments=[2,2,0],geometry_native_pixels=[40,30,0],actual_gap_n1_fragments=[1,0,0],raw_maiac_complete_n1=[False,True,False],reference_complete=[True,False,False],aeronet_aod550_geometry=[.25,np.nan,np.nan],source_complete=[True,True,True],primary_reference_eligible=[True,False,False]))
        r=pd.DataFrame(dict(reference_row=[1,2,3,4],location_id=['a','a','b','b'],geometry_native_pixels=[10,30,15,15],weight_geometry=[.25,.75,.5,.5],maiac_aod=[.1,np.nan,.2,.4],observed_native_pixels=[1,0,2,4],aeronet_aod550=[.1,.3,.2,np.nan],reference_complete=[True,True,True,False]))
        return d,r
    def test_preserve_raw_fill_only_missing_and_no_renormalization(self):
        d,r=self.inputs();v=np.array([[.8,.5,.7,.9],[-.4,-.2,.1,.2]]);c=np.full(4,.4)
        p,f,raw,y,e,missing,count=compose(d,r,v,v+.1,c,c+.1,1)
        np.testing.assert_allclose(p[:,0],[.4,-.125,.4,.5]);np.testing.assert_allclose(p[:2,1],[.3,.3]);self.assertTrue(np.isnan(p[:,2]).all());self.assertTrue(np.isnan(y[1]));self.assertEqual(e.tolist(),[True,False,False]);self.assertTrue(np.isnan(raw[0]));self.assertAlmostEqual(raw[1],.3)
        sel=masks(y,e,missing,count);self.assertEqual(sel[:,0].sum(axis=1).tolist(),[1,1,0,1,0]);self.assertEqual(weights(d,sel[0])[0][0].tolist(),[1.,0.,0.])
    def test_missing_fragment_rejected(self):
        d,r=self.inputs()
        with self.assertRaises(AssertionError):compose(d,r.iloc[:-1],np.ones((1,3)),np.ones((1,3)),np.ones(3),np.ones(3),1)
    def test_nonfinite_candidate_rejected(self):
        d,r=self.inputs();with_nan=np.ones((1,4));with_nan[0,0]=np.nan
        with self.assertRaises(ValueError):compose(d,r,with_nan,np.ones((1,4)),np.ones(4),np.ones(4),1)

if __name__=='__main__':unittest.main()
