#!/usr/bin/env python3
"""Check fixed-tree predictions and source-context matrices independently."""
import argparse,subprocess,sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from scripts.predict_aeronet_candidates import read,require,check_identity,checked_folder
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now


def verify(out):
    p=read(out/'plan.json');check_identity(p);a=read(out/'completion_audit.json')
    require(a['state']=='passed' and a['signature']==p['signature'],'Incomplete predictions')
    for n,h in a['output_sha256'].items():require(sha256_file(out/n)==h,'Changed completed output')
    allf=[]
    for day in p['dates']:
        path=PROJECT/p['active_inputs']/'days'/day/'features.parquet'
        require(sha256_file(path)==p['day_sources'][day]['features_sha256'],'Changed input features');allf.append(pd.read_parquet(path))
    source=pd.concat(allf,ignore_index=True);del allf
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        primary=~z['primary_excluded'].ravel();cores={pool:z[pool+'_validation'].ravel() for pool in p['pools'][1:]}
    matrices={};probes={};matrix_checks=0
    for pool in p['pools']:
        folder=out/'matrices'/pool;checked_folder(folder,p)
        X=np.load(folder/'X.npy',mmap_mode='r');ids=pd.read_parquet(folder/'identity.parquet')
        keep=primary[source.flat_grid_index.to_numpy(int)]
        if pool!='primary':keep &= cores[pool][source.flat_grid_index.to_numpy(int)]
        expected=source[keep].reset_index(drop=True)
        for key in ['date','target_id','orbit_token','flat_grid_index','observed_native_pixels','geometry_native_pixels']:
            np.testing.assert_array_equal(ids[key],expected[key])
        np.testing.assert_array_equal(ids.matrix_row,np.arange(len(ids)));np.testing.assert_array_equal(X,expected[p['feature_names']].to_numpy('f4'))
        choices=[]
        for day in p['integration_dates']:
            ix=np.flatnonzero(ids.date.eq(day))
            require(len(ix)>0,'Fixed verification date absent')
            choices.extend(ix[np.unique(np.linspace(0,len(ix)-1,min(16,len(ix)),dtype=int))].tolist())
            for mask in [ids.observed_native_pixels.eq(0),ids.observed_native_pixels.gt(0)]:
                subset=np.flatnonzero(ids.date.eq(day)&mask)
                if len(subset):choices.append(int(subset[0]))
        probes[pool]=np.unique(choices);matrices[pool]=X;matrix_checks+=len(X)
    mean_checks=sd_checks=baseline_checks=0
    for item in p['models']:
        folder=out/'models'/item['result_id'];checked_folder(folder,p)
        bundle=joblib.load(PROJECT/item['source_root']/'models'/item['source_model_id']/'bundle.joblib');meta=bundle['metadata'];model=bundle['model']
        require(meta['training_dates']==p['development_dates'] and not set(meta['training_dates'])&set(p['dates']),'Training date leakage')
        require(meta['pool']==item['pool'] and meta['minimum_native']==item['training_minimum_native'] and meta['architecture']==item['architecture'],'Bundle context mismatch')
        X=matrices[item['pool']];ix=probes[item['pool']];selected=np.asarray(X[ix])[:,meta['input_feature_indices']]
        require([p['feature_names'][i] for i in meta['input_feature_indices']]==meta['feature_names'],'Feature order mismatch')
        trees=np.stack([tree.predict(selected) for tree in model.estimators_]);mean=trees.mean(axis=0)
        if meta['target_definition']=='residual':mean+=X[ix,p['feature_names'].index('cams_aod550')].astype('f8')
        else:require(meta['target_definition']=='direct','Unknown target definition')
        pred=np.load(folder/'predictions.npy',mmap_mode='r')
        require(pred.shape==(len(X),) and np.isfinite(pred).all(),'Invalid prediction field')
        np.testing.assert_allclose(pred[ix],mean,rtol=1e-12,atol=1e-12);mean_checks+=len(ix)
        if item['save_tree_dispersion']:
            sd=np.load(folder/'tree_sd.npy',mmap_mode='r');require(sd.shape==pred.shape and np.isfinite(sd).all() and (sd>=0).all(),'Invalid tree dispersion')
            np.testing.assert_allclose(sd[ix],np.std(trees,axis=0,ddof=0),rtol=1e-11,atol=1e-12);sd_checks+=len(ix)
        else:require(not (folder/'tree_sd.npy').exists(),'Unexpected dispersion field')
    for pool in p['pools']:
        cams=matrices[pool][:,p['feature_names'].index('cams_aod550')].astype('f8')
        for name,bias in [('cams',0.),('cams_development_bias',p['development_bias'][pool])]:
            folder=out/'baselines'/(pool+'__'+name);checked_folder(folder,p);pred=np.load(folder/'predictions.npy')
            np.testing.assert_array_equal(pred,cams+bias);baseline_checks+=len(pred)
    before={str(x.relative_to(out)):sha256_file(x) for x in out.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json']}
    command=[sys.executable,str(PROJECT/'scripts/predict_aeronet_candidates.py'),'--out-dir',str(out),'--workers','1','--threads','1']
    if p['verification_subset']:command.append('--integration')
    subprocess.run(command,check=True);require(all(sha256_file(out/n)==h for n,h in before.items()),'Resume changed output')
    proof=dict(state='passed',signature=p['signature'],forests=72,baselines=8,matrix_rows_checked=matrix_checks,
        direct_tree_mean_checks=mean_checks,direct_tree_sd_checks=sd_checks,baseline_values_checked=baseline_checks,
        unchanged_resume_files=len(before),performance_metrics_computed=False,scientific_closure=False,
        checks={k:True for k in ['immutable_models_and_sources','all_matrix_features_and_identities','held_band_contexts',
            'no_training_date_overlap','all_forests_direct_tree_mean','same_registered_gate_dispersion','exact_cams_baselines','finite_signed_predictions','completed_resume_unchanged']},verified_utc=now())
    atomic_json(out/'independent_verification.json',proof);print(proof,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();verify(args.out_dir.resolve())
