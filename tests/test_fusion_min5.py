import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.revision.fusion_evaluation import temporal_reductions, membership_moments, catalogue
from src.revision.fusion_numerics import support_rows, collapse_support
from scripts.run_fusion_min5 import validate_cases


class Min5FusionTests(unittest.TestCase):
    def test_native_threshold_precedes_reduction_with_platform_and_mask_exclusions(self):
        tokens=['20170151000T','20170151010T','20170151000A']
        f=pd.DataFrame([dict(orbit_token=t,flat_grid_index=i,maiac_aod=float(10*j+i),cams_aod550=.1,
            observed_native_pixels=n,geometry_native_pixels=10) for j,t in enumerate(tokens)
            for i,n in enumerate(([4,5,6,8] if j==0 else [6,4,5,8]))])
        allowed=np.array([True,True,False,True]);mask=np.array([False,False,False,True]);packed=np.packbits(mask,bitorder='little')
        selection,reduced=temporal_reductions(f,tokens,30,5)
        key=selection[tokens[0]];out=reduced[key];ids=out.flat_grid_index.to_numpy(int);out=out.loc[allowed[ids]&~mask[ids]].reset_index(drop=True)
        oracle=collapse_support(support_rows(f,tokens,tokens[0],packed,allowed,30,5))
        pd.testing.assert_frame_equal(out,oracle)
        np.testing.assert_array_equal(out.flat_grid_index,[0,1]);np.testing.assert_array_equal(out.maiac_aod,[10.,1.])
        one_selection,one_reduced=temporal_reductions(f,tokens,30,1)
        self.assertNotEqual(one_reduced[one_selection[tokens[0]]].iloc[0].maiac_aod,out.iloc[0].maiac_aod)

    def test_no_native5_support_uses_no_support_flags_and_independent_distance(self):
        token='20170151000T';f=pd.DataFrame([dict(orbit_token=token,flat_grid_index=1,maiac_aod=.2,cams_aod550=.1,observed_native_pixels=4,geometry_native_pixels=8)])
        selection,reduced=temporal_reductions(f,[token],30,5)
        targets=pd.DataFrame(dict(orbit_token=[token],flat_grid_index=[0],era5_u10=[2.],era5_v10=[1.]))
        links=pd.DataFrame(dict(eval_row=[0],case_row=[0],distance_km_30=[np.inf]))
        cases=pd.DataFrame(dict(case_id=['case'],minimum_native=[5]))
        mask=np.packbits([True,False],bitorder='little')
        moments,_=membership_moments(targets,links,cases,{'case':mask},np.ones(2,dtype=bool),selection,reduced,np.array([30.]),np.array([0.,.05]))
        self.assertTrue(np.isinf(moments['nearest_km']).all());self.assertTrue((moments['density']==0).all());self.assertTrue((moments['count']==0).all())
        links['distance_km_30']=0.
        with self.assertRaises(AssertionError):membership_moments(targets,links,cases,{'case':mask},np.ones(2,dtype=bool),selection,reduced,np.array([30.]),np.array([0.,.05]))

    def test_exact_existing_family_preserved_despite_new_rf_ranking(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').is_file():
            self.skipTest('Requires the generated fusion_tuning_v2 study plan')
        p=Path(__file__).resolve().parents[1];ref=json.loads((p/'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').read_text())
        self.assertEqual(catalogue(ref['candidates']),ref['recipes']);self.assertEqual(len(ref['recipes']),900)
        d=json.loads((p/'config/fusion_min5_v1.json').read_text());self.assertEqual((d['minimum_native'],d['window_minutes'],d['expected_days']),(5,30,1067))
        ids=[f'c{i}' for i in range(31)];cases=pd.DataFrame(dict(case_id=ids,date=['2017-01-15']*31,pool=['primary']*31))
        before=cases.copy();validate_cases(cases,dict.fromkeys(ids[::-1]),'2017-01-15','primary');pd.testing.assert_frame_equal(cases,before)
