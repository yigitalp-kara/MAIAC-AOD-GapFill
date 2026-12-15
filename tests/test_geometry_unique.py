import unittest
import numpy as np
import pandas as pd
from src.revision.geometry_unique import geometry_unique


class UniqueGeometryTests(unittest.TestCase):
    def stamps(self,minutes,platforms=None):
        platforms=platforms or ['Terra']*len(minutes)
        return [(pd.Timestamp('2003-01-01')+pd.Timedelta(minutes=m),p,str(i)) for i,(m,p) in enumerate(zip(minutes,platforms))]

    def test_best_geometry_per_footprint_without_target_input(self):
        g=np.array([[[1,1],[0,0]],[[1,1],[1,0]]],bool)
        v=np.array([[[.8,.9],[.99,0]],[[.95,.9],[.7,0]]])
        kept,groups=geometry_unique(g,v,self.stamps([0,5]))
        np.testing.assert_array_equal(kept,[[[0,1],[0,0]],[[1,0],[1,0]]])
        np.testing.assert_array_equal(kept.sum(axis=0),g.any(axis=0))
        self.assertEqual(groups[0]['span_minutes'],5)

    def test_platform_and_separated_passes_are_preserved(self):
        g=np.ones((3,1,1),bool)
        kept,groups=geometry_unique(g,g,self.stamps([0,0,100],['Terra','Aqua','Terra']))
        np.testing.assert_array_equal(kept,g);self.assertEqual(len(groups),3)

    def test_long_chain_fails_instead_of_boundary_double_count(self):
        g=np.ones((3,1,1),bool)
        with self.assertRaisesRegex(ValueError,'chain spans'):
            geometry_unique(g,g,self.stamps([0,20,40]))

    def test_order_invariance_and_no_qa_dependent_replacement(self):
        g=np.ones((2,1,2),bool);v=np.array([[[.9,.8]],[[.8,.8]]]);s=self.stamps([0,5])
        a,_=geometry_unique(g,v,s);b,_=geometry_unique(g[::-1],v[::-1],s[::-1])
        np.testing.assert_array_equal(a,b[::-1])
        # If the selected first record's retrieval is missing, the second's
        # valid retrieval must not change geometry ownership.
        target_valid=np.array([[[0,0]],[[1,1]]],bool)
        self.assertEqual(int((a&target_valid).sum()),0)

    def test_empty_footprint_stays_empty(self):
        g=np.zeros((2,2,2),bool);a,_=geometry_unique(g,np.full(g.shape,np.nan),self.stamps([0,5]))
        self.assertFalse(a.any())


if __name__=='__main__':unittest.main()
