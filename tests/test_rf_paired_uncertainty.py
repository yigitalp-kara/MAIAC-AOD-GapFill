import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.revision.balanced_statistics import date_bootstrap
from src.revision.rf_stage_a import ANCHORS, score_cases
from src.revision.rf_paired_uncertainty import (POOLS, result_id, validate_calendar, draw_indices, bootstrap_risks,
    append_four_contexts, comparison_catalogue, interval_tables)
from src.revision.build_daily_features import atomic_json, sha256_file
from scripts import run_rf_paired_uncertainty as runner
from scripts.run_rf_stage_a import finish_folder, verify_folder
from tests.test_balanced_statistics import example

PROJECT=Path(__file__).resolve().parents[1]


def catalog_fixture():
    rows=[]
    for cohort,cap,native,seed in [('stage_a',256,1,42),('stage_b',256,1,42),('refinement',1024,1,42),
        ('seed_confirmation',1024,1,1729),('learning_curve',2048,1,42),('min_native',1024,5,42)]:
        for arch in ANCHORS:
            for pool in (['primary'] if cohort=='learning_curve' else POOLS):
                row=dict(cohort=cohort,architecture=arch,sampling_arm='natural',setting='common',training_cap=cap,
                         training_minimum_native=native,seed=seed,pool=pool,source_kind='fitted_model')
                row['result_id']=result_id(row);rows.append(row)
    for arch in ['cams','cams_development_bias']:
        for pool in POOLS:
            row=dict(cohort='baseline',architecture=arch,sampling_arm='none',setting='none',training_cap=0,
                     training_minimum_native=0,seed=0,pool=pool,source_kind='existing_baseline')
            row['result_id']=result_id(row);rows.append(row)
    return pd.DataFrame(rows)


class PairedUncertaintyTests(unittest.TestCase):
    def test_date_draws_match_existing_registered_engine_and_multiplicity(self):
        dates=pd.date_range('2017-01-15',periods=37).strftime('%Y-%m-%d').tolist()
        x=np.random.default_rng(9).uniform(.01,5,(37,4));indices,starts=draw_indices(dates,'utc_date',257,44)
        expected=np.random.default_rng(44).integers(37,size=(257,37))
        np.testing.assert_array_equal(indices,expected);self.assertEqual(starts.shape,(257,0))
        point,samples=bootstrap_risks(x,indices,batch=3)
        original=date_bootstrap(x,257,44)
        np.testing.assert_allclose(samples,original['bootstrap_rmse'],rtol=1e-14,atol=1e-15)
        np.testing.assert_array_equal(point,original['point_rmse'])
        self.assertTrue(any(len(set(row))<37 for row in indices))
        manual=np.array([np.sqrt(np.stack([x[j] for j in draw]).mean(axis=0)) for draw in expected])
        np.testing.assert_allclose(samples,manual,rtol=1e-14,atol=1e-15)
        again=bootstrap_risks(x,indices,batch=127)[1]
        np.testing.assert_allclose(samples,again,rtol=1e-14,atol=1e-15)

    def test_28_day_blocks_have_no_wrap_trim_last_block_and_reject_calendar_holes(self):
        dates=pd.date_range('2017-01-15',periods=65).strftime('%Y-%m-%d').tolist()
        indices,starts=draw_indices(dates,'moving_block_28_days',19,1729)
        oracle_starts=np.random.default_rng(1729).integers(38,size=(19,3))
        oracle=np.array([[j for first in row for j in range(first,first+28)][:65] for row in oracle_starts])
        np.testing.assert_array_equal(starts,oracle_starts);np.testing.assert_array_equal(indices,oracle)
        self.assertLess(indices.max(),65);self.assertEqual(indices.min()>=0,True)
        np.testing.assert_array_equal(np.diff(indices[:,:28],axis=1),np.ones((19,27),dtype=int))
        for bad in [dates[::-1],dates[:3]+dates[4:],dates+dates[-1:],dates[:27]]:
            with self.assertRaisesRegex(ValueError,'consecutive'):validate_calendar(bad)
        with self.assertRaisesRegex(ValueError,'Unknown'):draw_indices(dates,'independent_masks')

    def test_four_contexts_average_mse_and_preserve_joint_date_draws(self):
        meta=catalog_fixture();x=np.arange(1,1+len(meta)*32,dtype=float).reshape(32,-1)
        raw=pd.DataFrame(x,columns=meta.result_id,index=pd.date_range('2017-01-15',periods=32).strftime('%Y-%m-%d'))
        full,expanded=append_four_contexts(raw,meta)
        for row in expanded[expanded.pool=='four_contexts'].to_dict('records'):
            np.testing.assert_array_equal(full[row['result_id']],raw[row['member_ids']].mean(axis=1))
        indices,_=draw_indices(raw.index,'utc_date',20,51)
        point,samples=bootstrap_risks(full,indices)
        for i,row in enumerate(expanded.to_dict('records')):
            if row['pool']=='four_contexts':
                expected=np.array([np.sqrt(raw.loc[:,row['member_ids']].to_numpy()[draw].mean()) for draw in indices])
                np.testing.assert_allclose(samples[:,i],expected,rtol=1e-14,atol=1e-15)
        bad=meta[~((meta.cohort=='refinement')&(meta.pool=='east'))]
        with self.assertRaisesRegex(ValueError,'Incomplete four-context'):append_four_contexts(raw[bad.result_id],bad)

    def test_full_contrast_families_require_matched_reference_and_fixed_sign(self):
        meta=catalog_fixture();_,meta=append_four_contexts(pd.DataFrame(np.zeros((2,len(meta))),columns=meta.result_id),meta)
        c=comparison_catalogue(meta)
        self.assertEqual(set(c.family),{'within_cohort_all_pairs','versus_baseline','training_1024_minus_256',
            'new_seed_minus_42','training_2048_minus_256','training_2048_minus_1024','native_5_minus_1'})
        native=c[c.family=='native_5_minus_1'];self.assertEqual(len(native),10)
        self.assertTrue(native.candidate.str.startswith('min_native::').all())
        self.assertTrue(native.reference.str.startswith('refinement::').all())
        self.assertEqual(len(c[c.family=='training_2048_minus_256']),2)
        self.assertEqual(len(c[c.family=='versus_baseline']),len(meta[meta.cohort!='baseline'])*2)
        missing=meta[~((meta.cohort=='stage_b')&(meta.pool=='primary')&(meta.architecture==ANCHORS[0]))]
        with self.assertRaisesRegex(ValueError,'reference missing'):comparison_catalogue(missing)

    def test_intervals_are_paired_and_point_is_not_bootstrap_mean(self):
        meta=pd.DataFrame({'result_id':['reference','candidate'],'pool':['primary','primary']})
        contrasts=pd.DataFrame([{'contrast_id':'c','candidate':'candidate','reference':'reference','pool':'primary','family':'fixture'}])
        samples=np.array([[1.,1.25],[3.,3.25],[8.,8.25],[12.,12.25]])
        table,pair=interval_tables(np.array([2.,2.25]),samples,meta,contrasts,'utc_date')
        self.assertEqual(table.point_rmse.iloc[0],2.);self.assertEqual(table.bootstrap_mean_rmse.iloc[0],6.)
        self.assertEqual(pair.point_difference.iloc[0],.25)
        self.assertEqual(pair.ci95_lower.iloc[0],.25);self.assertEqual(pair.ci95_upper.iloc[0],.25)
        self.assertNotEqual(table.ci95_lower.iloc[1]-table.ci95_upper.iloc[0],.25)
        self.assertFalse(pair.multiplicity_adjusted.any());self.assertFalse(pair.production_selection.any())
        with self.assertRaisesRegex(ValueError,'Invalid risk'):bootstrap_risks(np.array([[1.,np.nan],[1.,2.]]),np.array([[0,1],[1,1]]))

    def test_worker_recomputes_case_risks_preserves_empty_arms_and_checks_consumed_hashes(self):
        cases=example();cases=cases[cases.model=='A'].reset_index(drop=True);cases['N']=cases.weight_sum.astype(int)
        cases['n_256']=cases.target_rows;cases['ipw_256']=np.divide(cases.N,cases.n_256,out=np.full(len(cases),np.nan),where=cases.n_256>0)
        cases['pool']='primary';cases['source_complete']=True
        canonical=cases[['date','arm','case_id','N','n_256','ipw_256','pool','source_complete']].copy()
        score,risk,coverage=score_cases(cases,'A')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';temp=root/'.source.partial';temp.mkdir()
            cases.to_parquet(temp/'case_metrics.parquet',index=False);risk.to_parquet(temp/'date_mse.parquet');coverage.to_parquet(temp/'coverage.parquet')
            atomic_json(temp/'audit.json',{'state':'passed','checks':{'fixture':True}})
            finish_folder(temp,src,{'signature':'fixture'})
            record={'metadata':{'result_id':'result','pool':'primary'},'folder':str(src),'cache_key':'item_0000','raw_model_id':'A',
                'manifest_sha256':sha256_file(src/'manifest.json'),'source_signature':'fixture','case_file':'case_metrics.parquet',
                'risk_file':'date_mse.parquet','expected_rmse':np.sqrt(10),
                'consumed_names':['case_metrics.parquet','date_mse.parquet','coverage.parquet','audit.json']}
            runner.STATE={'plan':{'signature':'new','dates':risk.index.tolist()},'out':root/'output',
                          'cases':{'primary':canonical},'coverage':{'primary':coverage}}
            runner.prepare_risk(record);folder=root/'output/cache/item_0000';verify_folder(folder,'new')
            out=pd.read_parquet(folder/'date_mse.parquet');np.testing.assert_array_equal(out['result'],[4.,16.])
            audit=json.loads((folder/'audit.json').read_text());self.assertEqual(audit['empty_cases_all_arms'],2)
            self.assertEqual(audit['score']['empty_date_arms'],1)
            changed=dict(record,cache_key='item_0001');runner.STATE['cases']['primary']=canonical.copy()
            runner.STATE['cases']['primary'].loc[canonical.index[0],'N']+=1
            with self.assertRaisesRegex(ValueError,'target populations'):runner.prepare_risk(changed)
            cases.to_parquet(src/'case_metrics.parquet',index=True)
            with self.assertRaisesRegex(ValueError,'Consumed source file changed'):
                runner.consumed_files(src,record['manifest_sha256'],'fixture',record['consumed_names'])

    def test_registered_full_source_catalogue_has_all_284_fits_and_eight_baselines(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_06/rf_stage_a_v1/plan.json').is_file():
            self.skipTest('Requires the generated rf_stage_a_v1 study plan')
        plan=runner.make_plan(PROJECT/'config/rf_paired_uncertainty_v1.json')
        self.assertEqual(len(plan['records']),292);self.assertEqual(len(plan['catalogue']),364)
        self.assertEqual(len(plan['contrasts']),3932)
        self.assertEqual(plan['dates'][0],'2017-01-15');self.assertEqual(plan['dates'][-1],'2019-12-17')
        self.assertEqual(plan['signature'],runner.signature({k:v for k,v in plan.items() if k!='signature'}))


if __name__=='__main__':unittest.main()
