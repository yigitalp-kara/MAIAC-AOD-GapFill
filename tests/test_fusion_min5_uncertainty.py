import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.revision.fusion_min5_uncertainty import (catalogue, contrast_catalogue, unchanged_background_id,
    append_contexts, fusion_id, POOLS)
from src.revision.fusion_uncertainty import contrast_catalogue as original_contrasts
from scripts.run_fusion_min5_uncertainty import table_digest
PROJECT = Path(__file__).resolve().parents[1]


class FusionMin5UncertaintyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (PROJECT / 'results/rebuild_2026_12_07/fusion_min5_v1/plan.json').is_file():
            raise unittest.SkipTest('Requires the generated fusion_min5_v1 study plan')
        cls.recipes = json.loads((PROJECT/'results/rebuild_2026_12_07/fusion_min5_v1/plan.json').read_text())['recipes']
        cls.refs = pd.read_parquet(PROJECT/'results/rebuild_2026_12_07/rf_min5_uncertainty_v1/catalogue.parquet')
        cls.meta = catalogue(cls.recipes, cls.refs)
        cls.pairs = contrast_catalogue(cls.recipes, cls.meta)

    def test_all_twenty_same_population_references_and_all_components(self):
        self.assertEqual(len(self.meta),4600); self.assertEqual(len(self.pairs),130470)
        external = self.pairs[self.pairs.family.eq('versus_all_rf_and_cams_references')]
        self.assertEqual(len(external),90000)
        self.assertEqual(set(external.reference),set(self.refs.result_id))
        self.assertTrue((external.groupby('candidate').size()==20).all())
        self.assertFalse(self.pairs.duplicated(['candidate','reference','pool']).any())
        self.assertTrue(self.meta.evaluation_minimum_native.eq(5).all())
        # The full existing component contrast set is preserved with exact signs.
        pure = self.meta[self.meta.kind.eq('fusion')]
        expected = original_contrasts(self.recipes, pure).drop(columns='contrast_id').reset_index(drop=True)
        actual = self.pairs[~self.pairs.family.eq('versus_all_rf_and_cams_references')].drop(columns='contrast_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_n1_fusion_background_never_replaced_by_n5_trained_anchor(self):
        for r in self.recipes:
            if r['branch'] != 'background': continue
            for pool in POOLS:
                rid=unchanged_background_id(r,pool)
                row=self.meta.set_index('result_id').loc[rid]
                self.assertEqual(row.training_minimum_native,1)
                self.assertEqual(row.base,r['base']); self.assertEqual(row.pool,pool)
        anchors=self.meta[self.meta.kind.eq('forest') & self.meta.training_minimum_native.eq(5)]
        self.assertEqual(len(anchors),10)
        self.assertTrue(anchors.result_id.isin(self.pairs.reference).all())

    def test_catalogue_score_blind_and_missing_or_mislabeled_references_fail(self):
        altered=self.refs.iloc[::-1].copy(); altered['irrelevant_score']=np.arange(len(altered))
        m=catalogue(self.recipes[::-1],altered)
        self.assertEqual(table_digest(m),table_digest(self.meta))
        pd.testing.assert_frame_equal(contrast_catalogue(self.recipes[::-1],m), self.pairs)
        with self.assertRaises(ValueError): catalogue(self.recipes,self.refs.iloc[1:])
        altered=self.refs.copy(); altered.loc[altered.training_minimum_native.eq(5),'training_minimum_native']=1
        with self.assertRaisesRegex(ValueError,'thresholds'): catalogue(self.recipes,altered)
        altered=self.refs.copy(); altered.loc[0,'result_id']='wrong_population'
        with self.assertRaisesRegex(ValueError,'identity'): catalogue(self.recipes,altered)

    def test_four_contexts_mse_and_same_calendar_required(self):
        dates=['2017-01-15','2017-01-16']
        raw=pd.DataFrame({fusion_id(r['recipe'],p):[(i+1)**2,(i+1)**2] for r in self.recipes for i,p in enumerate(POOLS)},index=pd.Index(dates,name='date'))
        ext=pd.DataFrame(2.,index=raw.index,columns=self.refs.result_id.tolist())
        result=append_contexts(raw,self.recipes,ext,self.meta,dates)
        self.assertEqual(result.shape,(2,4600))
        np.testing.assert_allclose(result[fusion_id(self.recipes[0]['recipe'],'four_contexts')],7.5)
        pd.testing.assert_frame_equal(result[self.refs.result_id],ext)
        with self.assertRaisesRegex(ValueError,'date'): append_contexts(raw,self.recipes,ext.iloc[::-1],self.meta,dates)


if __name__=='__main__': unittest.main()
