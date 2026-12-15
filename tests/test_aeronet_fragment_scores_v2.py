import unittest
import numpy as np
from tests.test_aeronet_fragment_scores import refs
from src.revision.aeronet_fragment_scores import selections,weights,statistics
from scripts.verify_aeronet_fragment_scores_v2 import oracle_stats


class OraclePrecisionTests(unittest.TestCase):
    def test_float32_native_values_are_promoted_before_second_moment(self):
        r=refs([.11,.23,.09],['a','a','b'],[6,8,7])
        native=np.array([[.101234567,.212345678,.098765432]],dtype='f4')
        sel=selections(r,1,'station_mask_observed',np.array([51.,90.,np.inf]))
        w,_=weights(r,sel);b,s=statistics(r.aeronet_aod550,native,w,sel)
        ob,os=oracle_stats(r,native,sel)
        np.testing.assert_allclose(b,ob,rtol=1e-12,atol=1e-14,equal_nan=True)
        np.testing.assert_allclose(s,os,rtol=1e-12,atol=1e-14)
        expected=np.dot(np.square(native[0].astype('f8')),np.array([.25,.25,.5]))
        self.assertAlmostEqual(ob[0,0,6],expected,places=15)
        self.assertGreater(abs(expected-np.dot(np.square(native[0]),[.25,.25,.5])),1e-12)


if __name__=='__main__':unittest.main()
