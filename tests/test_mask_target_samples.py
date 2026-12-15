import unittest
import numpy as np
import pandas as pd
from src.revision.mask_target_samples import sample_cases, verify_samples
from src.revision.temporal_support import sample_mask_targets
from src.revision.benchmark_masks import pack


class MaskTargetSampleTests(unittest.TestCase):
    def fixture(self):
        f=pd.DataFrame({'orbit_token':['20170151000T']*1200,'flat_grid_index':np.arange(1200),
                        'maiac_aod':np.linspace(-.05,2.,1200).astype('f4'),
                        'observed_native_pixels':np.where(np.arange(1200)%3,5,1)})
        masks=np.stack([pack(np.ones(1200,bool)),pack(np.zeros(1200,bool))])
        pools={'primary':np.ones(1200,bool),'west':np.arange(1200)<600}
        fragments={'observed':pack(np.ones(1200,bool))[None,:],
                   'observed_n5':pack(f.observed_native_pixels.to_numpy()>=5)[None,:]}
        return f,masks,pools,fragments

    def test_exact_agreement_with_registered_sampler_nested_budget_and_negative_target(self):
        f,masks,pools,fragments=self.fixture()
        targets,members,pops=sample_cases(f,masks,['full','empty'],pools,'2017-01-15',20261206)
        for row in pops.itertuples(index=False):
            m=members[(members.case_id==row.case_id)&(members.pool==row.pool)&(members.minimum_native==row.minimum_native)]
            reference,info=sample_mask_targets(f,masks[0 if row.case_id=='full' else 1],pools[row.pool],row.minimum_native,1024,int(row.seed))
            self.assertEqual(row.N,info['N']);self.assertEqual(len(m),len(reference))
            np.testing.assert_array_equal(f.iloc[m.target_id.to_numpy()].flat_grid_index,reference.flat_grid_index)
            small,_=sample_mask_targets(f,masks[0 if row.case_id=='full' else 1],pools[row.pool],row.minimum_native,256,int(row.seed))
            np.testing.assert_array_equal(f.iloc[m[m.sample_rank<=256].target_id.to_numpy()].flat_grid_index,small.flat_grid_index)
        self.assertTrue((targets.maiac_aod<0).any())
        self.assertTrue(all(verify_samples(f,targets,members,pops,masks,['full','empty'],pools,fragments,'2017-01-15',20261206).values()))

    def test_sample_identity_independent_of_AOD_magnitude_and_source_order(self):
        f,masks,pools,fragments=self.fixture()
        a=sample_cases(f,masks,['full','empty'],pools,'2017-01-15',1)
        b=sample_cases(f.assign(maiac_aod=99.).sample(frac=1,random_state=2),masks,['full','empty'],pools,'2017-01-15',1)
        pd.testing.assert_frame_equal(a[1],b[1]);pd.testing.assert_frame_equal(a[2],b[2])

    def test_bitmap_disagreement_and_duplicate_target_rejected(self):
        f,masks,pools,fragments=self.fixture()
        a=sample_cases(f,masks,['full','empty'],pools,'2017-01-15',1)
        fragments['observed'][0,0]=0
        with self.assertRaisesRegex(ValueError,'independent support bitmap'):
            verify_samples(f,*a,masks,['full','empty'],pools,fragments,'2017-01-15',1)
        with self.assertRaisesRegex(ValueError,'Duplicate source'):
            sample_cases(pd.concat([f,f.iloc[:1]]),masks,['full','empty'],pools,'2017-01-15',1)


if __name__=='__main__':
    unittest.main()
