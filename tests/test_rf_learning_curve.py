import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.full_sampling import quotas
from src.revision.rf_stage_a import ANCHORS, case_statistics, score_cases
from src.revision.rf_stage_b import architectures
from src.revision.rf_refinement import refinement_blocks, verify_nested_rows
from src.revision.rf_learning_curve import learning_blocks, compare_caps, validate_curve_scores
from scripts import run_rf_learning_curve as runner
from scripts.run_rf_stage_a import finish_folder, verify_folder
from tests import test_rf_refinement as refinement_fixtures

PROJECT=Path(__file__).resolve().parents[1]


class LearningCurveTests(unittest.TestCase):
    def fixture(self,counts=None):
        source,sampling,weights=refinement_fixtures.RefinementTests().fixture(counts)
        meta=sampling['enriched']['primary_n1']
        meta['stage_n_h']['final_training']=quotas(meta['N_h'],weights,2048).tolist()
        return source,sampling,weights

    def test_2048_quotas_weights_and_nested_1024_rows_leave_source_unchanged(self):
        source,sampling,weights=self.fixture(); original=deepcopy(sampling); features=['cams_aod550','is_land']
        allowed=np.ones(len(source),bool)
        n,e,nmeta,emeta=learning_blocks(source,sampling,allowed,features,'2010-01-01',weights)
        pn,pe,_,_=refinement_blocks(source,sampling,'primary',allowed,features,'2010-01-01',weights)
        verify_nested_rows(n,e,pn,pe,'primary',features)
        self.assertEqual(sampling,original); self.assertEqual(len(n),2048); self.assertEqual(len(e),2048)
        self.assertEqual(nmeta['N'],emeta['N']); self.assertLess(n.maiac_aod.min(),0)
        np.testing.assert_array_equal(n.weight,np.full(2048,1/2048))
        for h,N in enumerate(sampling['enriched']['primary_n1']['N_h']):
            block=e[e.aod_stratum==h]
            self.assertEqual(len(block),sampling['enriched']['primary_n1']['stage_n_h']['final_training'][h])
            self.assertAlmostEqual(block.weight_ipw.sum(),N/nmeta['N'])
        pe.loc[0,'cams_aod550']+=1
        with self.assertRaisesRegex(ValueError,'Enriched screening prefix'):
            verify_nested_rows(n,e,pn,pe,'primary',features)

    def test_small_empty_wrong_quota_geography_and_year_guards(self):
        for counts in ([2,0,3,2,0,1,1,0],[0]*8):
            source,sampling,weights=self.fixture(counts)
            n,e,nmeta,emeta=learning_blocks(source,sampling,np.ones(len(source),bool),['cams_aod550','is_land'],'2010-01-01',weights)
            self.assertEqual(len(n),sum(counts)); self.assertEqual(len(e),sum(counts)); self.assertEqual(nmeta['date'],'2010-01-01')
        source,sampling,weights=self.fixture(); features=['cams_aod550','is_land']
        with self.assertRaisesRegex(ValueError,'year forbidden'):
            learning_blocks(source,sampling,np.ones(len(source),bool),features,'2022-01-01',weights)
        with self.assertRaisesRegex(ValueError,'geographic'):
            learning_blocks(source,sampling,np.zeros(len(source),bool),features,'2010-01-01',weights)
        sampling['enriched']['primary_n1']['stage_n_h']['final_training']=sampling['enriched']['primary_n1']['stage_n_h']['tuning_refinement']
        with self.assertRaisesRegex(ValueError,'Quota'):
            learning_blocks(source,sampling,np.ones(len(source),bool),features,'2010-01-01',weights)

    def test_three_cap_pairing_preserves_adverse_results_and_case_date_populations(self):
        cases=pd.DataFrame({'date':['2017-01-15','2018-01-15'],'case_id':['a','a'],'N':[100,200]})
        index=pd.Index(cases.date,name='date'); risk={c:pd.DataFrame({'model':v},index=index) for c,v in [(256,[1.,9.]),(1024,[4.,4.]),(2048,[9.,9.])]}
        bycap={c:cases.copy() for c in risk}; paired,score=compare_caps(bycap,risk,'model',list(cases))
        self.assertEqual(list(paired),['cap_256','cap_1024','cap_2048'])
        self.assertAlmostEqual(score['rmse_difference_2048_minus_1024'],1)
        self.assertAlmostEqual(score['rmse_difference_2048_minus_256'],3-np.sqrt(5))
        bycap[2048].loc[0,'N']+=1
        with self.assertRaisesRegex(ValueError,'case populations'):compare_caps(bycap,risk,'model',list(cases))
        bycap[2048]=cases.copy(); risk[2048]=risk[2048].iloc[::-1]
        with self.assertRaisesRegex(ValueError,'scoring dates'):compare_caps(bycap,risk,'model',list(cases))

    def test_all_three_caps_and_reference_reuse_are_required(self):
        candidates=[{'architecture':a,'sampling_arm':'natural'} for a in ANCHORS]
        rows=[{**c,'pool':'primary','seed':42,'training_cap':cap,'balanced_mse':float(i+1),'balanced_rmse':np.sqrt(i+1),'reused':cap!=2048}
              for c in candidates for i,cap in enumerate((256,1024,2048))]
        scores=pd.DataFrame(rows); validate_curve_scores(scores,candidates)
        with self.assertRaisesRegex(ValueError,'Incomplete'):validate_curve_scores(scores.iloc[:-1],candidates)
        scores.loc[0,'reused']=False
        with self.assertRaisesRegex(ValueError,'must be reused'):validate_curve_scores(scores,candidates)

    def test_incomplete_dependencies_and_subset_fit_are_blocked(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_07/rf_refinement_v1/plan.json').is_file():
            self.skipTest('Requires the generated rf_refinement_v1 study plan')
        config=PROJECT/'config/rf_learning_curve_v1.json'
        plan=runner.make_plan(config,dates=['2003-01-01'])
        with self.assertRaisesRegex(RuntimeError,'Full audited seed confirmation'):
            runner.freeze_fit_plan(plan,PROJECT/'tmp/no_learning_fit')
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            with self.assertRaisesRegex(ValueError,'Integration subsets cannot fit'):
                runner.main(config,Path(tmp)/'out',dates=['2003-01-01'])
            self.assertFalse((Path(tmp)/'out').exists())
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); (base/'c').mkdir(); (base/'s').mkdir()
            atomic_json(base/'c/status.json',{'state':'running'}); atomic_json(base/'s/status.json',{'state':'running'})
            fixture={'refinement_source':str(base/'c'),'seed_confirmation_source':str(base/'s')}
            self.assertFalse(runner.seed_ready(fixture))
            atomic_json(base/'c/status.json',{'state':'failed','error':'fixture'})
            with self.assertRaisesRegex(RuntimeError,'failed'):runner.seed_ready(fixture)

    def test_fit_admission_keeps_refinement_candidates_and_verifies_completed_seed_and_matrix(self):
        candidates=[{'architecture':name,'sampling_arm':'natural'} for name in ANCHORS]
        (PROJECT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            root=Path(tmp); c=root/'c'; s=root/'s'; out=root/'out'; c.mkdir(); s.mkdir(); out.mkdir()
            for folder in (c,s):atomic_json(folder/'status.json',{'state':'complete_and_audited'})
            selected={'signature':'seed','candidates':candidates,'pending_seeds':[1729,20261206],
                      'fit_budget':16,'refinement_model_sha256':{'fixture':'refinement'},'input_and_code_sha256':{}}
            atomic_json(s/'plan.json',selected); atomic_json(s/'registration.json',{'synthetic_fixture':True})
            manifests={}
            for candidate in candidates:
                for pool in ('primary','west','central','east'):
                    for seed in (1729,20261206):
                        mid=pool+'__'+candidate['architecture']+'__natural__seed_'+str(seed)
                        temp=s/'models'/('.'+mid+'.partial'); temp.mkdir(parents=True)
                        np.save(temp/'predictions.npy',np.array([float(seed)]))
                        finish_folder(temp,s/'models'/mid,{'signature':'seed'})
                        manifests[mid]=sha256_file(s/'models'/mid/'manifest.json')
            atomic_json(s/'descriptive_results.json',{'no_candidate_selection_from_seed_scores':True})
            atomic_json(s/'summary.json',{'state':'complete','signature':'seed','fits':16,'production_model_selected':False,
                'model_manifest_sha256':manifests,'output_sha256':{'descriptive_results.json':sha256_file(s/'descriptive_results.json')}})
            audit={'state':'passed','checks':{'synthetic_fixture':True},'summary_sha256':sha256_file(s/'summary.json')}
            atomic_json(s/'completion_audit.json',audit); matrices={}
            for key in ('primary__natural','primary__enriched'):
                temp=out/'matrices'/('.'+key+'.partial'); temp.mkdir(parents=True); np.save(temp/'train_X.npy',np.zeros((2,42),'f4'))
                finish_folder(temp,out/'matrices'/key,{'signature':'prep'}); matrices[key]=sha256_file(out/'matrices'/key/'manifest.json')
            atomic_json(out/'cache_audit.json',{'state':'passed','checks':{'synthetic_fixture':True},'training_days':5100,
                        'signature':'prep','matrix_manifest_sha256':matrices})
            plan={'signature':'prep','verification_subset':False,'refinement_source':str(c),'seed_confirmation_source':str(s),'input_and_code_sha256':{}}
            with patch.object(runner.seeds,'make_plan',return_value=selected):
                fit=runner.freeze_fit_plan(plan,out)
                self.assertEqual(fit['candidates'],candidates); self.assertEqual(fit['fit_budget'],2)
                self.assertEqual(fit['preparation_signature'],'prep'); self.assertEqual(fit['learning_matrix_sha256'],matrices)
                self.assertEqual(fit['signature'],runner.seeds.signature({k:v for k,v in fit.items() if k!='signature'}))
                audit['checks']['synthetic_fixture']=False; atomic_json(s/'completion_audit.json',audit)
                with self.assertRaisesRegex(ValueError,'Seed confirmation completion audit'):runner.freeze_fit_plan(plan,out)
                audit['checks']['synthetic_fixture']=True; atomic_json(s/'completion_audit.json',audit)
                np.save(out/'matrices/primary__natural/train_X.npy',np.ones((2,42),'f4'))
                with self.assertRaisesRegex(ValueError,'Cache/model data changed'):runner.freeze_fit_plan(plan,out)

    def test_model_worker_uses_new_matrix_and_matches_independent_fit_and_three_cap_errors(self):
        protocol=json.loads((PROJECT/'config/expanded_tuning_protocol_v1.json').read_text()); specs=architectures(protocol)
        features=protocol['feature_sets']['derived_with_coordinates']; cams=features.index('cams_aod550')
        rng=np.random.default_rng(489); X=rng.normal(size=(100,42)).astype('f4'); tx=rng.normal(size=(12,42)).astype('f4')
        y=X[:,cams].astype('f8')+X[:,11].astype('f8')**2-.6; ty=tx[:,cams].astype('f8')+tx[:,11].astype('f8')**2-.6
        setting={'id':'fixture','n_estimators':7,'max_depth':4,'min_samples_leaf':2,'max_samples':.75,'max_features':.5,'bootstrap':True}
        params={k:v for k,v in setting.items() if k!='id'}
        cases=pd.DataFrame({'date':['2017-01-15']*4,'case_id':['c','w','circle','empty'],'arm':['calendar','weather','circle','circle'],
                            'N':[40,400,4,0],'n_256':[4,4,4,0],'ipw_256':[10.,100.,1.,np.nan]})
        links=pd.DataFrame({'eval_row':np.arange(12),'case_row':np.repeat([0,1,2],4)})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); a=root/'a'; b=root/'b'; c=root/'c'; out=root/'new'
            at=a/'matrices/.primary.partial'; at.mkdir(parents=True)
            np.save(at/'eval_X.npy',tx); np.save(at/'eval_y.npy',ty)
            cases.to_parquet(at/'cases.parquet',index=False); links.to_parquet(at/'links.parquet',index=False)
            finish_folder(at,a/'matrices/primary',{'signature':'a'}); ah=sha256_file(a/'matrices/primary/manifest.json')
            for arm in ('natural','enriched_ipw'):
                kind='natural' if arm=='natural' else 'enriched'; key='primary__'+kind
                weights=np.full(100,1/50) if arm=='natural' else np.tile(np.r_[np.full(25,.8/25),np.full(25,.2/25)],2)
                folder=out/'matrices'/('.'+key+'.partial'); folder.mkdir(parents=True)
                np.save(folder/'train_X.npy',X); np.save(folder/'train_y.npy',y)
                np.save(folder/('train_weight.npy' if arm=='natural' else 'weight_ipw.npy'),weights)
                finish_folder(folder,out/'matrices'/key,{'signature':'prep'})
                for name in ('direct_raw_with_coordinates','residual_derived_without_coordinates'):
                    spec=specs[name]; indices=[features.index(f) for f in spec['features']]; mid='primary__'+name+'__'+arm
                    target=y if spec['target']=='direct' else y-X[:,cams].astype('f8'); prior_rmse={}; hashes={}
                    for cap,count,where,sig in [(256,40,b,'b'),(1024,70,c,'c')]:
                        old=RandomForestRegressor(**params,random_state=42,n_jobs=1).fit(X[:count,indices],target[:count],sample_weight=weights[:count])
                        pred=old.predict(tx[:,indices])
                        if spec['target']=='residual':pred+=tx[:,cams].astype('f8')
                        stats=case_statistics(ty,pred,links,cases,mid); score,risk,_=score_cases(stats,mid); prior_rmse[cap]=score['balanced_rmse']
                        folder=where/'models'/('.'+mid+'.partial'); folder.mkdir(parents=True)
                        stats.to_parquet(folder/'case_metrics.parquet',index=False); risk.to_parquet(folder/'date_mse.parquet')
                        atomic_json(folder/'summary.json',{**score,'evaluation_manifest_sha256':ah,'model_parameters':old.get_params(),
                            'feature_names':spec['features'],'target_definition':spec['target']})
                        finish_folder(folder,where/'models'/mid,{'signature':sig}); hashes[cap]=sha256_file(where/'models'/mid/'manifest.json')
                    plan={'signature':'fit','preparation_signature':'prep','stage_a_signature':'a','stage_b_signature':'b','refinement_signature':'c',
                        'architectures':specs,'feature_names':features,'common_setting':setting,'rf_defaults_explicit':{},'seed':42,
                        'development_dates':['2010-01-01','2010-01-02'],'environment':{'synthetic_fixture':True},
                        'stage_a_matrix_sha256':{'primary':ah},'stage_b_model_sha256':{mid:hashes[256]},'refinement_model_sha256':{mid:hashes[1024]},
                        'learning_matrix_sha256':{key:sha256_file(out/'matrices'/key/'manifest.json')},'candidates':[{'architecture':name,'sampling_arm':arm}]}
                    before={str(p):sha256_file(p) for directory in (a,b,c,out/'matrices') for p in directory.rglob('*') if p.is_file()}
                    runner.STATE={'plan':plan,'out':out,'a':a,'b':b,'c':c}
                    runner.model_work(('primary',name,arm,1)); folder=out/'models'/mid; verify_folder(folder,'fit')
                    prediction=np.load(folder/'predictions.npy'); bundle=joblib.load(folder/'bundle.joblib')
                    oracle=RandomForestRegressor(**params,random_state=42,n_jobs=1).fit(X[:,indices],target,sample_weight=weights)
                    expected=oracle.predict(tx[:,indices])
                    if spec['target']=='residual':expected+=tx[:,cams].astype('f8')
                    np.testing.assert_array_equal(prediction,expected)
                    self.assertEqual(bundle['metadata']['sampling_cap'],2048); self.assertEqual(bundle['metadata']['train_rows'],100)
                    paired=pd.read_parquet(folder/'learning_curve_date_mse.parquet'); expected_mse=(np.mean((prediction[:4]-ty[:4])**2)+np.mean((prediction[4:8]-ty[4:8])**2))/2
                    self.assertAlmostEqual(paired.cap_2048.iloc[0],expected_mse)
                    for cap in (256,1024):
                        self.assertAlmostEqual(paired['cap_'+str(cap)].iloc[0],prior_rmse[cap]**2)
                        self.assertAlmostEqual(bundle['metadata']['learning_curve']['rmse_difference_2048_minus_'+str(cap)],np.sqrt(expected_mse)-prior_rmse[cap])
                    self.assertEqual(before,{str(p):sha256_file(p) for directory in (a,b,c,out/'matrices') for p in directory.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
