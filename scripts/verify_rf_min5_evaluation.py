#!/usr/bin/env python3
"""Independent tree arithmetic, all-date risk aggregation and min5 case checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_rf_stage_a import identity
from scripts.run_rf_min5_evaluation import completed


def main(root):
    plan=json.loads((root/'plan.json').read_text());identity(plan);summary=completed(root,plan)
    if (root/'independent_verification.json').exists():
        previous=json.loads((root/'independent_verification.json').read_text())
        if previous['state']!='passed' or previous['plan_signature']!=plan['signature']:raise ValueError('Verification differs')
        print('Independent verification already complete.',flush=True);return
    matrices={};tree_rows=sd_rows=case_checks=risk_checks=0;shared_features={}
    for pool in plan['pools']:
        mr=PROJECT/plan['active_evaluation_source']/'matrices'/pool
        matrices[pool]={'X':np.load(mr/'eval_X.npy',mmap_mode='r'),'y':np.load(mr/'eval_y.npy',mmap_mode='r'),
            'links':pd.read_parquet(mr/'links.parquet'),'cases':pd.read_parquet(mr/'cases.parquet'),
            'identity':pd.read_parquet(mr/'evaluation_identity.parquet')}
        data=matrices[pool]; selected=data['cases'].index[data['cases'].date.isin(plan['integration_dates'])]
        subset=data['links'].loc[data['links'].case_row.isin(selected)]
        data['probe_queries']={int(ci):part.eval_row.to_numpy(int) for ci,part in subset.groupby('case_row')}
    results=[('models',i['result_id'],i['pool'],i) for i in plan['models']]
    results += [('baselines',rid,rid.split('__')[0],None) for rid in summary['baseline_manifest_sha256']]
    for kind,rid,pool,item in results:
        data=matrices[pool];X=data['X'];y=data['y'];folder=root/kind/rid;pred=np.load(folder/'predictions.npy',mmap_mode='r')
        probe=np.unique(np.linspace(0,len(y)-1,min(64,len(y)),dtype=int));cams=X[:,plan['feature_names'].index('cams_aod550')]
        if item:
            bundle=joblib.load(PROJECT/item['source_root']/'models'/item['source_model_id']/'bundle.joblib');meta=bundle['metadata'];model=bundle['model']
            values=np.stack([tree.predict(np.asarray(X[probe],dtype='f4')[:,meta['input_feature_indices']]) for tree in model.estimators_])
            expected=values.mean(axis=0)+(cams[probe].astype('f8') if meta['target_definition']=='residual' else 0.)
            np.testing.assert_allclose(pred[probe],expected,rtol=1e-12,atol=1e-12);tree_rows+=len(probe)
            if item['save_tree_dispersion']:
                sd=np.load(folder/'tree_sd.npy',mmap_mode='r');np.testing.assert_allclose(sd[probe],values.std(axis=0,ddof=0),rtol=1e-12,atol=1e-12);sd_rows+=len(probe)
        else:
            correction=plan['development_bias'][pool] if rid.endswith('cams_development_bias') else 0.
            np.testing.assert_array_equal(pred,cams.astype('f8')+correction)
        if not plan['verification_subset']:
            cases=data['cases'];links=data['links'];stats=pd.read_parquet(folder/'case_metrics.parquet')
            expected_cases=stats[cases.columns].reset_index(drop=True);pd.testing.assert_frame_equal(expected_cases,cases.reset_index(drop=True))
            if not stats.model.eq(rid).all():raise ValueError('Case result identity differs')
            n=np.bincount(links.case_row.to_numpy(int),minlength=len(cases));np.testing.assert_array_equal(n,cases.n_256)
            np.testing.assert_array_equal(stats.target_rows,n);np.testing.assert_array_equal(stats.finite_predictions,n)
            np.testing.assert_allclose(stats.weight_sum,cases.N,rtol=1e-14,atol=1e-9)
            for day in plan['integration_dates']:
                for ci in cases.index[cases.date.eq(day)]:
                    case=cases.loc[ci];q=data['probe_queries'].get(int(ci),np.empty(0,dtype=int));truth=y[q];estimate=pred[q];e=estimate-truth;w=case.N/len(q) if len(q) else 0.
                    expected=w*np.array([np.sum(e**2),np.sum(e),np.sum(np.abs(e)),np.sum(truth),np.sum(estimate),np.sum(truth**2),np.sum(estimate**2),np.sum(truth*estimate)])
                    actual=stats.loc[ci,['weighted_sse','weighted_error','weighted_absolute_error','weighted_y','weighted_pred','weighted_y2','weighted_pred2','weighted_y_pred']].to_numpy(float)
                    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-8);case_checks+=1
            real=stats.loc[stats.arm.isin(['calendar','weather']) & stats.N.gt(0)].copy();real['mse']=real.weighted_sse/real.weight_sum
            independent=real.groupby(['date','arm']).mse.mean().groupby('date').mean().reindex(plan['dates'])
            stored=pd.read_parquet(folder/'date_mse.parquet');np.testing.assert_array_equal(stored.index,plan['dates'])
            np.testing.assert_allclose(stored[rid],independent,rtol=1e-13,atol=1e-14)
            score=json.loads((folder/'summary.json').read_text());np.testing.assert_allclose(score['balanced_rmse'],np.sqrt(independent.mean()),rtol=1e-13,atol=1e-14);risk_checks+=len(independent)
        print('INDEPENDENT '+rid,flush=True)
    if not plan['verification_subset']:
        pairs=pd.read_parquet(root/'matched_training_eligibility_date_mse.parquet')
        for item in plan['models']:
            if item['training_minimum_native']!=5:continue
            sub=pairs.loc[pairs.pool.eq(item['pool']) & pairs.architecture.eq(item['architecture'])]
            np.testing.assert_array_equal(sub.date,plan['dates'])
            for label,rid in [('native5',item['result_id']),('native1','n1__'+item['source_model_id'])]:
                np.testing.assert_array_equal(sub[label+'_training_mse'],pd.read_parquet(root/'models'/rid/'date_mse.parquet')[rid])
        scores=pd.read_parquet(root/'scores.parquet')
        if len(scores)!=80 or set(scores.result_id)!={r[1] for r in results}:raise ValueError('Incomplete summary score table')
        for kind,rid,pool,item in results:
            expected=json.loads((root/kind/rid/'summary.json').read_text())
            np.testing.assert_array_equal(scores.loc[scores.result_id.eq(rid),['balanced_mse','balanced_rmse']].to_numpy()[0],[expected['balanced_mse'],expected['balanced_rmse']])
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock','run.log','status.json','independent_verification.json') and 'incomplete' not in p.parts]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    cmd=[sys.executable,str(PROJECT/'scripts/run_rf_min5_evaluation.py'),'--config',str(PROJECT/'config/rf_min5_evaluation_v1.json'),'--out-dir',str(root),'--workers','1','--threads','1']
    if plan['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,cwd=PROJECT,check=True,capture_output=True,text=True)
    if before!={str(p.relative_to(root)):sha256_file(p) for p in files}:raise ValueError('Resume changed results')
    identity(plan)
    report={'state':'passed','plan_signature':plan['signature'],'completed_utc':now(),'checks':{
        'all_fixed_forest_independent_tree_means':True,'all_required_population_sd':True,
        'score_free_integration_or_complete_case_checks':True,'full_date_balance_if_scored':True,
        'all_matched_training_eligibility_pairs_if_scored':True,'unchanged_resume_and_sources':True},
        'independent_tree_prediction_rows':tree_rows,'independent_tree_sd_rows':sd_rows,'case_prediction_checks':case_checks,
        'date_risk_checks':risk_checks,'unchanged_files_on_resume':len(files),'model_scores_computed':not plan['verification_subset'],
        'model_fit_performed':False,'scientific_closure':False}
    atomic_json(root/'independent_verification.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args();main(a.out_dir.resolve())
