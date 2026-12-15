import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_native_neighborhood import native_counts,link_counts
class NativeTests(unittest.TestCase):
    def test_native_valid_negative_and_bad_qa(self):
        a=np.array([-20,100,200,300,-999],dtype='i2');q=np.array([1,1,3,1,1],dtype='u2');g=np.array([1,1,1,0,1],bool);aa={'valid_range':[-100,5000],'_FillValue':-999,'scale_factor':.001};qq={'valid_range':[0,65535],'_FillValue':65535}
        self.assertEqual(native_counts(a,q,g,aa,qq),(4,2,.08))
    def test_empty_radius_and_boundary_keep_identity(self):
        r=pd.DataFrame(dict(reference_row=[1,2],location_id=['a','b'],orbit_token=['t','t'],geometry_native_pixels=[3,5],observed_native_pixels=[1,2],maiac_aod=[.1,.3]));loc=pd.DataFrame(dict(location_id=['a','b'],location_index=[0,1],safe_radius_km=[5,0],safe_r5=[True,False],safe_r10=False,safe_r25=False));parts=[dict(location_index=0,orbit_token='t',radius=0,variant='owned',geometry=3,observed=1,aod_sum=.1)]
        f=link_counts(r,loc,parts);self.assertEqual(f.reference_row.tolist(),[1,2]);self.assertEqual(f.observed_r5_owned.iloc[0],0);self.assertTrue(np.isnan(f.observed_r5_owned.iloc[1]));self.assertTrue(f.aod_r5_owned.isna().all())
if __name__=='__main__':unittest.main()
