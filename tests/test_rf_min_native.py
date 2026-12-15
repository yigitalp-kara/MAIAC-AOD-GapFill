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
from src.revision.rf_stage_a import POOLS, ANCHORS, case_statistics, score_cases
from src.revision.rf_stage_b import architectures
from src.revision.rf_min_native import training_block, compare_native, validate_scores
from scripts import run_rf_min_native as runner
from scripts.run_rf_stage_a import finish_folder, verify_folder

PROJECT = Path(__file__).resolve().parents[1]


class MinimumNativeTests(unittest.TestCase):
    def fixture(self, n=12):
        src = pd.DataFrame({'date':['2010-01-01']*n,'orbit_token':['t']*n,'flat_grid_index':np.arange(n),
            'maiac_aod':np.linspace(-.1,2,n),'overpass_utc_ns':np.zeros(n,dtype='i8'),
            'observed_native_pixels':np.where(np.arange(n)%3==0,1,5),'training_sample':True,
            'training_eligible':True,'cams_aod550':np.linspace(.1,1,n),'is_land':1})
        sampling = {'natural':{}}
        eligible = np.flatnonzero(src.observed_native_pixels.to_numpy()>=5)
        # The n5 ordering is its own reservoir prefix; never filter an n1 prefix.
        for pool in POOLS:
            src['rank_'+pool+'_n1'] = np.arange(1,n+1)
            src['rank_'+pool+'_n5'] = 0
            src.loc[eligible,'rank_'+pool+'_n5'] = np.arange(1,len(eligible)+1)
            sampling['natural'][pool+'_n5'] = {'N':len(eligible),'n':len(eligible)}
        return src, sampling

    def test_original_n5_prefix_not_filtered_n1_and_equal_date_mass(self):
        src,sampling = self.fixture(); original = deepcopy(sampling); before = src.copy(deep=True)
        for pool in POOLS:
            block,meta = training_block(src,sampling,pool,np.ones(12,bool),['cams_aod550','is_land'],'2010-01-01',cap=4)
            np.testing.assert_array_equal(block.flat_grid_index,[1,2,4,5])
            self.assertEqual(len(src[(src['rank_'+pool+'_n1']<=4)&(src.observed_native_pixels>=5)]),2)
            self.assertEqual(meta['N'],8); self.assertEqual(meta['inclusion_probability'],.5)
            np.testing.assert_array_equal(block.weight,np.full(4,.25))
        self.assertEqual(sampling,original); pd.testing.assert_frame_equal(src,before)

    def test_empty_small_population_and_guards(self):
        features = ['cams_aod550','is_land']; src,sampling = self.fixture()
        block,meta = training_block(src,sampling,'primary',np.ones(12,bool),features,'2010-01-01')
        self.assertEqual(len(block),8); self.assertAlmostEqual(block.weight.sum(),1)
        empty,emeta = self.fixture(0)
        b,m = training_block(empty,emeta,'primary',np.ones(12,bool),features,'2010-01-01')
        self.assertEqual(len(b),0); self.assertEqual(m['date_weight'],0)
        for date in ('2016-12-18','2017-01-15','2020-01-01','2024-01-01'):
            with self.assertRaisesRegex(ValueError,'forbidden'):
                training_block(src,sampling,'primary',np.ones(12,bool),features,date)
        for column,value in [('observed_native_pixels',4),('training_eligible',False),('training_sample',False),('date','2011-01-01')]:
            bad = src.copy(); bad.loc[1,column] = value
            with self.assertRaisesRegex(ValueError,'exclusion'):
                training_block(bad,sampling,'primary',np.ones(12,bool),features,'2010-01-01')
        for value in (-1,12):
            bad=src.copy(); bad.loc[1,'flat_grid_index']=value
            with self.assertRaisesRegex(ValueError,'grid index'):
                training_block(bad,sampling,'primary',np.ones(12,bool),features,'2010-01-01')
        with self.assertRaisesRegex(ValueError,'exclusion'):
            training_block(src,sampling,'primary',np.zeros(12,bool),features,'2010-01-01')
        bad=src.copy(); bad.loc[1,'rank_primary_n5']=2
        with self.assertRaisesRegex(ValueError,'rank/population'):
            training_block(bad,sampling,'primary',np.ones(12,bool),features,'2010-01-01')
        bad=src.copy(); bad.loc[1,'cams_aod550']=np.nan
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            training_block(bad,sampling,'primary',np.ones(12,bool),features,'2010-01-01')

    def test_paired_dates_cases_adverse_difference_and_scope(self):
        cases=pd.DataFrame({'case_id':['a','b'],'N':[10,20]})
        old=pd.DataFrame({'model':[1.,9.]},index=['2017-01-15','2018-01-15']); new=old*4
        pair,score=compare_native(cases,new,cases,old,'model',list(cases))
        self.assertEqual(list(pair),['train_native_1','train_native_5'])
        self.assertAlmostEqual(score['rmse_difference_native_5_minus_1'],np.sqrt(5))
        bad=cases.copy(); bad.loc[0,'N']+=1
        with self.assertRaisesRegex(ValueError,'case populations'): compare_native(bad,new,cases,old,'model',list(cases))
        with self.assertRaisesRegex(ValueError,'scoring dates'): compare_native(cases,new.iloc[::-1],cases,old,'model',list(cases))
        rows=[{'pool':p,'architecture':a,'training_minimum_native':n,'evaluation_minimum_native':1,
               'sampling_arm':'natural','training_cap':1024,'seed':42,'reused':n==1,'balanced_mse':.04,'balanced_rmse':.2}
              for p in POOLS for a in ANCHORS for n in (1,5)]
        scores=pd.DataFrame(rows); validate_scores(scores)
        with self.assertRaisesRegex(ValueError,'Incomplete'): validate_scores(scores.iloc[:-1])
        scores.loc[0,'evaluation_minimum_native']=5
        with self.assertRaisesRegex(ValueError,'Incomplete'): validate_scores(scores)

    def test_subset_and_incomplete_dependency_cannot_start_fits(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_07/rf_refinement_v1/plan.json').is_file():
            self.skipTest('Requires the generated rf_refinement_v1 study plan')
        plan=runner.make_plan(PROJECT/'config/rf_min_native_v1.json',dates=['2003-01-01'])
        with self.assertRaisesRegex(RuntimeError,'Full preparation'): runner.admit_fits(plan,PROJECT/'tmp/not_a_run')
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            root=Path(tmp); dep=root/'dep'; dep.mkdir()
            atomic_json(dep/'status.json',{'state':'running'})
            fixture={'learning_curve_source':str(dep)}
            self.assertFalse(runner.dependency_ready(fixture))
            atomic_json(dep/'status.json',{'state':'failed','error':'synthetic failure'})
            with self.assertRaisesRegex(RuntimeError,'failed'): runner.dependency_ready(fixture)
            with self.assertRaisesRegex(ValueError,'Integration subsets cannot fit'):
                runner.main(PROJECT/'config/rf_min_native_v1.json',root/'out',dates=['2003-01-01'])
            self.assertFalse((root/'out').exists())

    def test_admission_checks_dependency_scope_all_matrices_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            root=Path(tmp); dep=root/'dependency'; out=root/'out'; dep.mkdir(); out.mkdir(); a=root/'a'
            atomic_json(dep/'status.json',{'state':'complete_and_audited'})
            fit={'preparation_signature':'learning','candidates':[{'architecture':a,'sampling_arm':'natural'} for a in ANCHORS],
                 'input_and_code_sha256':{}}
            fit['signature']=runner.signature(fit); atomic_json(dep/'fit_plan.json',fit)
            manifests={}
            for anchor in ANCHORS:
                mid='primary__'+anchor+'__natural'; temp=dep/'models'/('.'+mid+'.partial'); temp.mkdir(parents=True)
                np.save(temp/'predictions.npy',np.array([.2])); finish_folder(temp,dep/'models'/mid,{'signature':fit['signature']})
                manifests[mid]=sha256_file(dep/'models'/mid/'manifest.json')
            summary={'state':'complete','preparation_signature':'learning','signature':fit['signature'],
                     'fits':2,'production_model_selected':False,'model_manifest_sha256':manifests,'output_sha256':{}}
            atomic_json(dep/'summary.json',summary)
            atomic_json(dep/'completion_audit.json',{'state':'passed','checks':{'synthetic':True},'summary_sha256':sha256_file(dep/'summary.json')})
            matrices={}
            for pool in POOLS:
                key=pool+'__natural'; temp=out/'matrices'/('.'+key+'.partial'); temp.mkdir(parents=True)
                np.save(temp/'train_X.npy',np.ones((2,42),'f4')); finish_folder(temp,out/'matrices'/key,{'signature':'native'})
                matrices[key]=sha256_file(out/'matrices'/key/'manifest.json')
                temp=a/'matrices'/('.'+pool+'.partial'); temp.mkdir(parents=True)
                np.save(temp/'eval_X.npy',np.ones((1,42),'f4')); finish_folder(temp,a/'matrices'/pool,{'signature':'a'})
            cache={'state':'passed','checks':{'synthetic':True},'signature':'native','training_days':5100,
                   'verification_subset':False,'matrix_manifest_sha256':matrices}
            atomic_json(out/'cache_audit.json',cache)
            plan={'verification_subset':False,'development_dates':['synthetic']*5100,'signature':'native',
                'learning_curve_source':str(dep),'learning_preparation_signature':'learning','input_and_code_sha256':{},
                'stage_a_source':str(a),'stage_a_signature':'a'}
            receipt=runner.admit_fits(plan,out); self.assertTrue(receipt['dependency_used_for_resource_ordering_only'])
            cache['training_days']=5099; atomic_json(out/'cache_audit.json',cache)
            with self.assertRaisesRegex(ValueError,'four-pool'): runner.admit_fits(plan,out)
            cache['training_days']=5100; atomic_json(out/'cache_audit.json',cache)
            np.save(out/'matrices/primary__natural/train_X.npy',np.zeros((2,42),'f4'))
            with self.assertRaisesRegex(ValueError,'Cache/model data changed'): runner.admit_fits(plan,out)
            summary['fits']=1; atomic_json(dep/'summary.json',summary)
            atomic_json(dep/'completion_audit.json',{'state':'passed','checks':{'synthetic':True},'summary_sha256':sha256_file(dep/'summary.json')})
            with self.assertRaisesRegex(ValueError,'dependency differs'): runner.admit_fits(plan,out)

    def test_actual_model_worker_matches_independent_fits_and_paired_arithmetic(self):
        protocol=json.loads((PROJECT/'config/expanded_tuning_protocol_v1.json').read_text()); specs=architectures(protocol)
        features=protocol['feature_sets']['derived_with_coordinates']; cams=features.index('cams_aod550')
        rng=np.random.default_rng(197); X=rng.normal(size=(100,42)).astype('f4'); tx=rng.normal(size=(12,42)).astype('f4')
        y=X[:,cams].astype('f8')+X[:,11].astype('f8')**2-.6; ty=tx[:,cams].astype('f8')+tx[:,11].astype('f8')**2-.6
        setting={'id':'fixture','n_estimators':7,'max_depth':4,'min_samples_leaf':2,'max_samples':.75,'max_features':.5,'bootstrap':True}
        params={k:v for k,v in setting.items() if k!='id'}
        cases=pd.DataFrame({'date':['2017-01-15']*4,'case_id':['c','w','circle','empty'],'arm':['calendar','weather','circle','circle'],
                            'N':[40,400,4,0],'n_256':[4,4,4,0],'ipw_256':[10.,100.,1.,np.nan]})
        links=pd.DataFrame({'eval_row':np.arange(12),'case_row':np.repeat([0,1,2],4)})
        weights=np.full(100,1/50); selection=np.arange(100)%3!=0
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); a=root/'a'; c=root/'c'; out=root/'new'
            for pool in POOLS:
                at=a/'matrices'/('.'+pool+'.partial'); at.mkdir(parents=True)
                np.save(at/'eval_X.npy',tx); np.save(at/'eval_y.npy',ty)
                cases.to_parquet(at/'cases.parquet',index=False); links.to_parquet(at/'links.parquet',index=False)
                finish_folder(at,a/'matrices'/pool,{'signature':'a'}); ah=sha256_file(a/'matrices'/pool/'manifest.json')
                key=pool+'__natural'; nt=out/'matrices'/('.'+key+'.partial'); nt.mkdir(parents=True)
                np.save(nt/'train_X.npy',X[selection]); np.save(nt/'train_y.npy',y[selection]); np.save(nt/'train_weight.npy',weights[selection])
                finish_folder(nt,out/'matrices'/key,{'signature':'n5','minimum_native':5})
                for anchor in ANCHORS:
                    spec=specs[anchor]; indices=[features.index(f) for f in spec['features']]; mid=pool+'__'+anchor+'__natural'
                    target=y if spec['target']=='direct' else y-X[:,cams].astype('f8')
                    old=RandomForestRegressor(**params,random_state=42,n_jobs=1).fit(X[:,indices],target,sample_weight=weights)
                    pred=old.predict(tx[:,indices]); pred=pred if spec['target']=='direct' else pred+tx[:,cams].astype('f8')
                    stats=case_statistics(ty,pred,links,cases,mid); score,risk,_=score_cases(stats,mid)
                    ct=c/'models'/('.'+mid+'.partial'); ct.mkdir(parents=True)
                    stats.to_parquet(ct/'case_metrics.parquet',index=False); risk.to_parquet(ct/'date_mse.parquet')
                    atomic_json(ct/'summary.json',{**score,'evaluation_manifest_sha256':ah,'model_parameters':old.get_params(),
                        'feature_names':spec['features'],'target_definition':spec['target'],'training_cap':1024})
                    finish_folder(ct,c/'models'/mid,{'signature':'c'})
                    plan={'signature':'n5','stage_a_signature':'a','refinement_signature':'c','architectures':specs,
                        'feature_names':features,'common_setting':setting,'rf_defaults_explicit':{},'seed':42,
                        'development_dates':['2010-01-01','2010-01-02'],'environment':{'synthetic_fixture':True},
                        'stage_a_matrix_sha256':{pool:ah},'refinement_model_sha256':{mid:sha256_file(c/'models'/mid/'manifest.json')}}
                    before={str(p):sha256_file(p) for d in (a,c,out/'matrices') for p in d.rglob('*') if p.is_file()}
                    runner.STATE={'plan':plan,'out':out,'a':a,'c':c}; runner.model_work((pool,anchor,'natural',1))
                    folder=out/'models'/mid; verify_folder(folder,'n5'); prediction=np.load(folder/'predictions.npy')
                    oracle=RandomForestRegressor(**params,random_state=42,n_jobs=1).fit(X[selection][:,indices],target[selection],sample_weight=weights[selection])
                    expected=oracle.predict(tx[:,indices]); expected=expected if spec['target']=='direct' else expected+tx[:,cams].astype('f8')
                    np.testing.assert_array_equal(prediction,expected)
                    # Equal calendar/weather case weighting; circles and empty cases do not enter selection risk.
                    old_rmse=np.sqrt(((pred[:4]-ty[:4])**2).mean()/2+((pred[4:8]-ty[4:8])**2).mean()/2)
                    new_rmse=np.sqrt(((expected[:4]-ty[:4])**2).mean()/2+((expected[4:8]-ty[4:8])**2).mean()/2)
                    paired=pd.read_parquet(folder/'native_sensitivity_date_mse.parquet')
                    np.testing.assert_allclose(paired.iloc[0],[old_rmse**2,new_rmse**2],rtol=1e-13,atol=1e-15)
                    result=json.loads((folder/'summary.json').read_text()); self.assertAlmostEqual(result['native_comparison']['rmse_difference_native_5_minus_1'],new_rmse-old_rmse)
                    self.assertEqual(result['evaluation_minimum_native'],1)
                    self.assertEqual(joblib.load(folder/'bundle.joblib')['metadata']['minimum_native'],5)
                    self.assertEqual(before,{str(p):sha256_file(p) for d in (a,c,out/'matrices') for p in d.rglob('*') if p.is_file()})
                    if pool=='primary' and anchor==ANCHORS[0]:
                        # A different RF baseline may not be labelled the same controlled comparison.
                        oldpath=c/'models'/mid/'summary.json'; altered=json.loads(oldpath.read_text()); altered['model_parameters']['max_depth']=999
                        atomic_json(oldpath,altered)
                        with self.assertRaisesRegex(ValueError,'Cache/model data changed'): verify_folder(c/'models'/mid,'c')
                        altered['model_parameters']['max_depth']=4; atomic_json(oldpath,altered)


if __name__=='__main__': unittest.main()
