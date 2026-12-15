import unittest
import pandas as pd
import numpy as np
from src.revision.spatial_structure import pairs,pair_weights,statistics,GROUPS
from src.revision.build_daily_features import LON

class StructureTests(unittest.TestCase):
    def test_common_token_case_and_grid_boundary(self):
        w=len(LON);ids=[w-1,w,2*w,2*w+1,2*w+1]
        t=pd.DataFrame(dict(flat_grid_index=ids,orbit_token=['a','a','a','a','b'],maiac_aod=[.1,.2,.3,.4,.5]))
        l=pd.DataFrame(dict(eval_row=[0,1,2,3,4,0,1],case_row=[0,0,0,0,0,1,1]))
        c=pd.DataFrame(dict(case_id=['calendar_1','weather_1'],arm=['calendar','weather'],N=[10,4],n_256=[5,2],source_complete=[True,False]))
        f=pairs(t,l,c);self.assertTrue((f.case_row==0).all());self.assertFalse((f['first']==4).any() or (f['second']==4).any())
        self.assertEqual(f.loc[f.ew,['first','second']].to_numpy().tolist(),[[2,3]]);self.assertEqual(f.loc[f.ns,['first','second']].to_numpy().tolist(),[[1,2]])
        b,p,cov=pair_weights(f,c);self.assertAlmostEqual(p[5].sum(),4.5);self.assertEqual(cov.loc[5,'sample_pairs'],1)
        y=t.maiac_aod.to_numpy()[l.eval_row];m,s,h,q=statistics(np.array([y,y*0]),y,f,b,p)
        np.testing.assert_allclose(m[0],m[-1],equal_nan=True);self.assertAlmostEqual(m[-1,5,0],.005);self.assertEqual(m[1,5,0],0.);self.assertAlmostEqual(m[1,5,3],.01);self.assertAlmostEqual(h[1,0,0],1.)
    def test_empty_population_explicit(self):
        t=pd.DataFrame(dict(flat_grid_index=[1],orbit_token=['a'],maiac_aod=[.2]));l=pd.DataFrame(dict(eval_row=[0],case_row=[0]));c=pd.DataFrame(dict(case_id=['calendar_1'],arm=['calendar'],N=[1],n_256=[1],source_complete=[True]))
        f=pairs(t,l,c);b,p,cov=pair_weights(f,c);m,s,h,q=statistics([[.3]],[.2],f,b,p);self.assertTrue(np.isnan(m).all());self.assertTrue((s==0).all());self.assertTrue(np.isnan(h).all())
    def test_equal_nonempty_arms_and_joint_inclusion(self):
        c=pd.DataFrame(dict(case_id=['calendar_1','calendar_2','weather_1'],arm=['calendar','calendar','weather'],N=[10,10,6],n_256=[2,3,2],source_complete=True));f=pd.DataFrame(dict(case_row=[0,1,1,2],first=[0,1,2,3],second=[1,2,3,4],distance_km=[5.]*4,lag=[0]*4,ew=True,ns=False));b,p,cov=pair_weights(f,c)
        np.testing.assert_array_equal(b[0],[.25,.125,.125,.5]);np.testing.assert_array_equal(p[0],[45,15,15,15]);self.assertEqual(cov.loc[0,'represented_arms'],2)

if __name__=='__main__':unittest.main()
