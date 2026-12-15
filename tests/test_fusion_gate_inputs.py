import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.revision.fusion_gate_inputs import base_candidates,dispersion_chunks


class FusionGateInputTests(unittest.TestCase):
    def test_candidates_use_both_residual_anchors_and_two_ranked_backgrounds(self):
        rows=[dict(architecture=a,sampling_arm=arm,mean_four_context_mse=.1+i+.01*j)
            for i,a in enumerate(['direct_derived_with_coordinates','residual_raw_with_coordinates','residual_derived_with_coordinates',
                'residual_derived_without_coordinates','direct_raw_with_coordinates','direct_raw_without_coordinates',
                'direct_derived_without_coordinates','residual_raw_without_coordinates']) for j,arm in enumerate(['natural','enriched_ipw'])]
        ranking=pd.DataFrame(rows);selected=base_candidates(ranking.iloc[::-1])
        self.assertEqual(len(selected),4);self.assertEqual(selected[0]['architecture'],'residual_derived_with_coordinates')
        self.assertEqual(selected[1]['architecture'],'residual_derived_without_coordinates')
        self.assertEqual(selected[2],{'architecture':'direct_derived_with_coordinates','sampling_arm':'natural'})
        self.assertEqual(selected[3],{'architecture':'direct_derived_with_coordinates','sampling_arm':'enriched_ipw'})
        with self.assertRaisesRegex(ValueError,'Complete refinement'):base_candidates(ranking.iloc[:-1])

    def test_population_dispersion_mean_and_parallel_chunk_equivalence(self):
        rng=np.random.default_rng(4);X=rng.normal(size=(103,4)).astype('f4');y=X[:,0]*2+X[:,2]**2;cams=rng.normal(size=103)
        for residual in (False,True):
            indices=[0,2,3];model=RandomForestRegressor(n_estimators=17,max_depth=5,random_state=42).fit(X[:,indices],y-cams if residual else y)
            trees=np.stack([t.predict(X[:,indices]) for t in model.estimators_]);reference=model.predict(X[:,indices])+(cams if residual else 0)
            first=np.empty(103);second=np.empty(103)
            report=dispersion_chunks(model,X,cams,indices,residual,reference,first,batch=11,threads=3)
            dispersion_chunks(model,X,cams,indices,residual,reference,second,batch=80,threads=1)
            np.testing.assert_allclose(first,trees.std(axis=0,ddof=0),rtol=1e-13,atol=1e-14);np.testing.assert_array_equal(first,second)
            self.assertEqual(report['rows'],103);self.assertEqual(report['ddof'],0)
            with self.assertRaisesRegex(ValueError,'cached RF background'):dispersion_chunks(model,X,cams,indices,residual,reference+.1,second)


if __name__=='__main__':unittest.main()
