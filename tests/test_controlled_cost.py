import unittest
import numpy as np
from src.revision.controlled_cost import choose_patch
class PatchTests(unittest.TestCase):
    def test_geometry_mask_and_stable_tie(self):
        g=np.ones((2,16),bool);o=g.copy();mask=np.zeros(16,bool);mask[[0,1,4,5,2,6,10,14]]=True;allowed=np.ones(16,bool)
        p,patch,q=choose_patch(['z','a'],np.packbits(g,axis=1,bitorder='little'),np.packbits(o,axis=1,bitorder='little'),np.packbits(mask,bitorder='little'),allowed,(4,4),2);self.assertEqual(p['token'],'a');self.assertEqual(p['masked_query_rows'],2);self.assertEqual(p['retained_n5_patch_rows'],2);self.assertEqual(q.tolist(),[2,6]);self.assertTrue(set(q)<=set(patch))
    def test_no_retained_support_reject(self):
        with self.assertRaises(ValueError):choose_patch(['a'],np.array([[255,255]],dtype='u1'),np.array([[0,0]],dtype='u1'),np.array([255,255],dtype='u1'),np.ones(16,bool),(4,4),2)
if __name__=='__main__':unittest.main()
