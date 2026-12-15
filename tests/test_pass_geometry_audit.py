import unittest
import numpy as np
import pandas as pd
from src.revision.pass_geometry_audit import roi_occupancy,pair_overlaps,support_counts


class PassGeometryTests(unittest.TestCase):
    def test_roi_occupancy_matches_expanded_native_oracle(self):
        positions=np.array([0,1,3,5,6,11,13,16,20,23])
        mask=np.zeros((4,6),bool);mask.ravel()[positions]=True
        expected=np.array([[mask[r*2:(r+1)*2,c*3:(c+1)*3].sum() for c in range(2)] for r in range(2)])
        np.testing.assert_array_equal(roi_occupancy(positions,(4,6),(2,2)),expected)
        with self.assertRaises(ValueError):roi_occupancy(positions,(4,6),(3,2))

    def test_pairwise_chain_and_platform_identity(self):
        start=pd.Timestamp('2003-01-01 10:00')
        stamps=[(start+pd.Timedelta(minutes=m),p,str(i)) for i,(m,p) in enumerate([(0,'Terra'),(10,'Terra'),(20,'Terra'),(10,'Aqua')])]
        geom=np.ones((4,2,2),bool);weights=np.array([[25,10],[1,0]])
        rows=pair_overlaps(geom,stamps,weights,10)
        self.assertEqual([(x['token_a'],x['token_b']) for x in rows],[('0','1'),('1','2')])
        self.assertEqual([x['overlap_native_positions'] for x in rows],[36,36])
        self.assertEqual(pair_overlaps(geom,stamps,weights,0),[])

    def test_overlap_counts_only_common_geometry_inside_roi(self):
        stamps=[(pd.Timestamp('2003-01-01'),'Terra','a'),(pd.Timestamp('2003-01-01'),'Terra','b')]
        g=np.array([[[1,1],[0,1]],[[0,1],[1,1]]],bool)
        row=pair_overlaps(g,stamps,np.array([[20,3],[10,0]]),0)[0]
        self.assertEqual(row['overlap_native_positions'],3)

    def test_support_categories_are_exhaustive_and_reject_invalid_states(self):
        counts=support_counts([0,1,1,1,0],[0,0,1,1,0],[0,0,0,1,0],[0,0,0,0,1])
        self.assertEqual(counts,{'source_absent':1,'source_present_geometry_absent':1,
                               'geometry_present_retrieval_missing':1,'observed':1,'excluded':1,'total_cells':5})
        with self.assertRaises(ValueError):support_counts([0],[1],[0],[0])
        with self.assertRaises(ValueError):support_counts([1],[0],[1],[0])


if __name__=='__main__':unittest.main()
