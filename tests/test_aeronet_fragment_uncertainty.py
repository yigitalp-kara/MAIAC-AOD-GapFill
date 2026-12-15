import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_fragment_uncertainty import resample,intervals,counts_for_draws

class PairedTests(unittest.TestCase):
    def test_empty_dates_and_multiplicity(self):
        x=np.array([[1.,4.],[0.,0.],[9.,1.]])
        den=np.array([1,0,1]);counts=[[2,1,0],[0,3,0],[0,1,2],[1,1,1]]
        p,s,v=resample(x,den,counts)
        np.testing.assert_allclose(p,np.sqrt([5,2.5]));np.testing.assert_allclose(s[[0,2,3]],[[1,2],[3,1],p]);self.assertEqual(v.tolist(),[True,False,True,True]);self.assertTrue(np.isnan(s[1]).all())
        q,t,_=resample(x,[2,0,3],counts);np.testing.assert_allclose(q,np.sqrt([2,1]));np.testing.assert_allclose(t[0],np.sqrt([.5,2]))
    def test_zero_denominator_and_sparse_intervals(self):
        p,s,v=resample(np.zeros((3,2)),[0,0,0],np.eye(3));self.assertTrue(np.isnan(p).all());self.assertFalse(v.any())
        pairs=pd.DataFrame([dict(candidate='a',reference='b',family='pair')]);m,c=intervals(p,s,v,['a','b'],pairs,0);self.assertTrue(c.one_sided_95_upper.isna().all());self.assertFalse(c.interval_available.any())
    def test_paired_quantile_not_difference_of_marginals(self):
        x=np.array([[1.,3.],[2.,4.],[5.,7.]])
        m,c=intervals(x.mean(axis=0),x,np.ones(3,bool),['a','b'],pd.DataFrame([dict(candidate='a',reference='b',family='x')]),30)
        self.assertEqual(c.one_sided_95_upper.iloc[0],-2);self.assertEqual(c.ci95_lower.iloc[0],-2)
    def test_common_calendar_block(self):
        dates=pd.date_range('2017-01-01',periods=40);i,s,c=counts_for_draws(dates,'moving_block_28_days',9,42,28)
        self.assertTrue((c.sum(axis=1)==40).all());np.testing.assert_array_equal(i[:,:28],s[:,0,None]+np.arange(28))
    def test_nonzero_error_in_empty_day_rejected(self):
        with self.assertRaises(ValueError):resample([[1.],[0.]],[0,1],np.eye(2))

if __name__=='__main__':unittest.main()
