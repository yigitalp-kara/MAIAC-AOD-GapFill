#!/usr/bin/env python3
"""Prepare audited matrices, fit all 80 registered RFs, and compare on tuning."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_stage_a import (POOLS,ANCHORS,training_block,evaluation_block,fit_anchor,
                                     predict_anchor,case_statistics,score_cases,select_common_setting)
from scripts.prepare_tuning_target_samples import checked_input

STATE={}
SOURCES=('development_source','sample_source','feature_source','distance_source','mask_source')


def identity(plan):
    if not all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()):
        raise ValueError('Frozen input/code identity changed')


def make_plan(config,dev_dates=None,tune_dates=None):
    design=json.loads(config.read_text());protocol=json.loads((PROJECT/design['protocol']).read_text())
    if (design['training_cap'],design['evaluation_cap'],design['minimum_native'],design['pools'],design['fit_budget'])!=(256,256,1,list(POOLS),80):
        raise ValueError('Unregistered stage A design')
    if protocol['rf_search']['anchors']!=list(ANCHORS) or protocol['training_sampling']['daily_caps']['screening']!=256:
        raise ValueError('Protocol architecture/budget differs')
    base=PROJECT/design['calendar_design'];calendar=pd.read_csv(base/'calendar.csv')
    development=calendar.loc[(calendar.phase=='development')&calendar.phase_eligible,'date'].tolist()
    tuning=calendar.loc[(calendar.phase=='tuning')&calendar.phase_eligible,'date'].tolist()
    if len(development)!=5100 or len(tuning)!=1067:raise ValueError('Full phase calendar differs')
    subset=dev_dates is not None or tune_dates is not None
    if subset:
        if not dev_dates or not tune_dates or not set(dev_dates)<=set(development) or not set(tune_dates)<=set(tuning):
            raise ValueError('Both authorised integration date lists required')
        if len(set(dev_dates))!=len(dev_dates) or len(set(tune_dates))!=len(tune_dates):raise ValueError('Duplicate dates')
        development,tuning=sorted(dev_dates),sorted(tune_dates)
    paths=[config,Path(__file__),PROJECT/design['protocol'],PROJECT/'config/revision_protocol.json',
           PROJECT/'src/revision/rf_stage_a.py',PROJECT/'src/revision/balanced_statistics.py',
           PROJECT/'src/revision/build_daily_features.py',PROJECT/'src/revision/tuning_masks.py',
           PROJECT/'scripts/prepare_tuning_target_samples.py',base/'calendar.csv',base/'spatial_masks.npz']
    for key in SOURCES:
        root=PROJECT/design[key];audit=json.loads((root/'completion_audit.json').read_text())
        flag='full_development_calendar' if key=='development_source' else 'full_tuning_calendar'
        if audit['state']!='passed' or not all(audit['checks'].values()) or not audit[flag]:raise ValueError('Unaudited full source: '+key)
        if sha256_file(root/'summary.json')!=audit['summary_sha256']:raise ValueError('Source summary differs')
        paths.extend(root/f for f in ('plan.json','summary.json','completion_audit.json'))
    plan={**design,'development_dates':development,'tuning_dates':tuning,'verification_subset':subset,
          'feature_names':protocol['feature_sets']['derived_with_coordinates'],
          'settings':protocol['rf_search']['settings'],'seed':protocol['rf_search']['seed_screening'],
          'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__},
          'input_and_code_sha256':{str(f.resolve().relative_to(PROJECT)):sha256_file(f) for f in paths}}
    if len(plan['feature_names'])!=42 or len(plan['settings'])!=10:raise ValueError('Incomplete feature/search specification')
    plan['signature']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    return plan


def init(plan,out):
    global STATE
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        primary=~z['primary_excluded'].ravel()
        training={'primary':primary,**{p:primary&~z[p+'_excluded'].ravel() for p in POOLS[1:]}}
        targets={'primary':primary,**{p:primary&z[p+'_validation'].ravel() for p in POOLS[1:]}}
    STATE={'plan':plan,'out':Path(out),'training_allowed':training,'target_allowed':targets}
    for key in SOURCES:
        root=PROJECT/plan[key];STATE[key]=(root,json.loads((root/'summary.json').read_text()))


def finish_folder(temp,folder,record):
    record['output_sha256']={f.name:sha256_file(f) for f in temp.iterdir() if f.is_file()}
    record['output_data_bytes']=sum(f.stat().st_size for f in temp.iterdir() if f.is_file())
    record['completed_utc']=now();atomic_json(temp/'manifest.json',record);os.replace(temp,folder);return record


def verify_folder(folder,signature):
    record=json.loads((folder/'manifest.json').read_text())
    if record['signature']!=signature:raise ValueError('Cache/model identity differs')
    if not all(sha256_file(folder/f)==h for f,h in record['output_sha256'].items()):raise ValueError('Cache/model data changed')
    return record


def prepare_day(task):
    phase,day=task;s=STATE;plan=s['plan'];start=time.monotonic()
    folder=s['out']/'cache'/phase/day;temp=folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Cache day already exists')
    temp.mkdir(parents=True);features=plan['feature_names'];inputs={};counts={}
    if phase=='training':
        src,record,digest=checked_input(*s['development_source'],day,['samples.parquet','sampling.json'])
        if not record['phase_eligible']:raise ValueError('Purged training date')
        source=pd.read_parquet(src/'samples.parquet');sampling=json.loads((src/'sampling.json').read_text())
        for pool in POOLS:
            block,meta=training_block(source,sampling,pool,s['training_allowed'][pool],features,day)
            block.to_parquet(temp/(pool+'.parquet'),index=False);counts[pool]=meta
        inputs['development_manifest_sha256']=digest
        checked_input(*s['development_source'],day,['samples.parquet','sampling.json'])
    elif phase=='evaluation':
        lookups={'sample_source':['memberships.parquet','populations.parquet'],
                 'feature_source':['features.parquet'],'distance_source':['distances.parquet'],'mask_source':['cases.parquet']}
        sources={};records={}
        for key,names in lookups.items():
            sources[key],records[key],inputs[key+'_manifest_sha256']=checked_input(*s[key],day,names)
        sample=records['sample_source'];feat=records['feature_source'];dist=records['distance_source']
        if (feat['sample_manifest_sha256']!=inputs['sample_source_manifest_sha256'] or dist['sample_manifest_sha256']!=inputs['sample_source_manifest_sha256']
            or dist['membership_sha256']!=sample['output_sha256']['memberships.parquet'] or sample['mask_manifest_sha256']!=inputs['mask_source_manifest_sha256']):
            raise ValueError('Evaluation source relation differs')
        frame=pd.read_parquet(sources['feature_source']/'features.parquet')
        members=pd.read_parquet(sources['sample_source']/'memberships.parquet');populations=pd.read_parquet(sources['sample_source']/'populations.parquet')
        cases=pd.read_parquet(sources['mask_source']/'cases.parquet');distances=pd.read_parquet(sources['distance_source']/'distances.parquet')
        if not np.isfinite(frame[features].to_numpy()).all():raise ValueError('Invalid tuning predictors')
        for pool in POOLS:
            target,links,case=evaluation_block(frame,members,populations,cases,distances,pool,s['target_allowed'][pool],day)
            case['source_complete']=sample['source_complete']
            for name,data in [('targets',target),('links',links),('cases',case)]:data.to_parquet(temp/f'{pool}_{name}.parquet',index=False)
            counts[pool]={'targets':len(target),'memberships':len(links),'cases':len(case),'empty_cases':int(case.N.eq(0).sum())}
        for key,names in lookups.items():checked_input(*s[key],day,names)
    else:raise ValueError('Unknown phase')
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'source_hashes_before_after':True,'phase_and_geography':True,'registered_prefix_and_population':True,'target_weights_and_identity':True},'counts':counts})
    return finish_folder(temp,folder,{'signature':plan['signature'],'phase':phase,'date':day,'inputs':inputs,'counts':counts,'seconds':time.monotonic()-start})


def pool_matrix(pool):
    s=STATE;plan=s['plan'];out=s['out'];features=plan['feature_names'];folder=out/'matrices'/pool;temp=folder.with_name('.'+pool+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Matrix exists')
    temp.mkdir(parents=True)
    train_counts=[];eval_counts=[];manifests={}
    for phase,dates in [('training',plan['development_dates']),('evaluation',plan['tuning_dates'])]:
        for day in dates:
            r=verify_folder(out/'cache'/phase/day,plan['signature']);manifests[f'{phase}/{day}']=sha256_file(out/'cache'/phase/day/'manifest.json')
            (train_counts if phase=='training' else eval_counts).append(r['counts'][pool])
    ntrain=sum(r['n'] for r in train_counts);neval=sum(r['targets'] for r in eval_counts)
    arrays={}
    specs={'train_X':('f4',(ntrain,42)),'train_y':('f8',(ntrain,)),'train_weight':('f8',(ntrain,)),
           'eval_X':('f4',(neval,42)),'eval_y':('f8',(neval,))}
    for name,(dtype,shape) in specs.items():arrays[name]=np.lib.format.open_memmap(temp/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
    offset=0;identities=[]
    for day,meta in zip(plan['development_dates'],train_counts):
        block=pd.read_parquet(out/'cache/training'/day/(pool+'.parquet'));n=len(block)
        arrays['train_X'][offset:offset+n]=block[features].to_numpy('f4');arrays['train_y'][offset:offset+n]=block.maiac_aod.to_numpy('f8');arrays['train_weight'][offset:offset+n]=block.weight.to_numpy('f8')
        ids=block[['date','orbit_token','flat_grid_index','observed_native_pixels']].copy();ids['matrix_row']=np.arange(offset,offset+n);identities.append(ids);offset+=n
    pd.concat(identities,ignore_index=True).to_parquet(temp/'training_identity.parquet',index=False)
    pd.DataFrame(train_counts).to_parquet(temp/'training_dates.parquet',index=False)
    if offset!=ntrain:raise ValueError('Training matrix count differs')
    offset=case_offset=0;identities=[];all_links=[];all_cases=[]
    for day,meta in zip(plan['tuning_dates'],eval_counts):
        root=out/'cache/evaluation'/day;block=pd.read_parquet(root/f'{pool}_targets.parquet');links=pd.read_parquet(root/f'{pool}_links.parquet');cases=pd.read_parquet(root/f'{pool}_cases.parquet');n=len(block)
        arrays['eval_X'][offset:offset+n]=block[features].to_numpy('f4');arrays['eval_y'][offset:offset+n]=block.maiac_aod.to_numpy('f8')
        ids=block[['date','target_id','orbit_token','flat_grid_index','observed_native_pixels','geometry_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels','platform_terra']].copy()
        ids['matrix_row']=np.arange(offset,offset+n);identities.append(ids)
        links.eval_row+=offset;links.case_row+=case_offset;all_links.append(links);all_cases.append(cases);offset+=n;case_offset+=len(cases)
    if offset!=neval:raise ValueError('Evaluation matrix count differs')
    pd.concat(identities,ignore_index=True).to_parquet(temp/'evaluation_identity.parquet',index=False)
    links=pd.concat(all_links,ignore_index=True);cases=pd.concat(all_cases,ignore_index=True)
    links.to_parquet(temp/'links.parquet',index=False);cases.to_parquet(temp/'cases.parquet',index=False)
    for a in arrays.values():a.flush()
    del arrays
    # Read persisted matrices and independently verify date weights and memberships.
    weights=np.load(temp/'train_weight.npy',mmap_mode='r');position=0
    for meta in train_counts:
        n=meta['n']
        if n and not np.isclose(weights[position:position+n].sum(),1.,atol=1e-14):raise ValueError('Persisted date weights differ')
        position+=n
    y=np.load(temp/'eval_y.npy',mmap_mode='r');X=np.load(temp/'eval_X.npy',mmap_mode='r')
    baseline=case_statistics(y,X[:,features.index('cams_aod550')],links,cases,'CAMS')
    score,risks,coverage=score_cases(baseline,'CAMS')
    baseline.to_parquet(temp/'cams_cases.parquet',index=False);risks.to_parquet(temp/'cams_date_mse.parquet');coverage.to_parquet(temp/'coverage.parquet')
    train_y=np.load(temp/'train_y.npy',mmap_mode='r');train_X=np.load(temp/'train_X.npy',mmap_mode='r')
    bias=float(np.average(train_y-train_X[:,features.index('cams_aod550')],weights=weights))
    biased=case_statistics(y,X[:,features.index('cams_aod550')].astype('f8')+bias,links,cases,'CAMS_development_bias')
    bias_score,_,_=score_cases(biased,'CAMS_development_bias');biased.to_parquet(temp/'bias_cases.parquet',index=False)
    atomic_json(temp/'source_manifests.json',manifests)
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'daily_cache_hashes':True,'matrix_row_counts':True,'persisted_equal_date_weights':True,'all_cases_including_empty':True,'finite_baseline_all_targets':True},'baseline_score':score,'bias_score':bias_score,'development_bias':bias,'production_selection':False})
    return finish_folder(temp,folder,{'signature':plan['signature'],'pool':pool,'train_rows':ntrain,'eval_rows':neval,'memberships':len(links),'cases':len(cases),'source_date_counts':{'training':len(train_counts),'evaluation':len(eval_counts)}})


def model_work(task):
    pool,anchor,setting,n_jobs=task;s=STATE;plan=s['plan'];out=s['out'];model_id=pool+'__'+anchor+'__'+setting['id'];folder=out/'models'/model_id;temp=folder.with_name('.'+model_id+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Model already exists')
    matrix=out/'matrices'/pool;verify_folder(matrix,plan['signature']);matrix_hash=sha256_file(matrix/'manifest.json');temp.mkdir(parents=True)
    features=plan['feature_names'];cams_idx=features.index('cams_aod550')
    X=np.load(matrix/'train_X.npy',mmap_mode='r');y=np.load(matrix/'train_y.npy',mmap_mode='r');weights=np.load(matrix/'train_weight.npy',mmap_mode='r')
    start=time.monotonic();model,indices,names=fit_anchor(X,y,X[:,cams_idx],weights,features,anchor,setting,plan['rf_defaults_explicit'],plan['seed'],n_jobs);fit_seconds=time.monotonic()-start
    tx=np.load(matrix/'eval_X.npy',mmap_mode='r');ty=np.load(matrix/'eval_y.npy',mmap_mode='r')
    prediction=np.lib.format.open_memmap(temp/'predictions.npy',mode='w+',dtype='f8',shape=(len(ty),))
    start=time.monotonic()
    for i in range(0,len(ty),65536):prediction[i:i+65536]=predict_anchor(model,tx[i:i+65536],tx[i:i+65536,cams_idx],indices,anchor)
    prediction.flush();inference_seconds=time.monotonic()-start
    links=pd.read_parquet(matrix/'links.parquet');cases=pd.read_parquet(matrix/'cases.parquet')
    stats=case_statistics(ty,prediction,links,cases,model_id);score,risks,coverage=score_cases(stats,model_id)
    stats.to_parquet(temp/'case_metrics.parquet',index=False);risks.to_parquet(temp/'date_mse.parquet');coverage.to_parquet(temp/'coverage.parquet')
    # Preserve signed predictions and all case sums for later secondary strata.
    date_risk=risks[model_id];calendar=pd.to_datetime(date_risk.index)
    yearly={str(int(year)):float(np.sqrt(date_risk[calendar.year==year].mean())) for year in sorted(set(calendar.year))}
    season=(calendar.month%12)//3
    seasonal={name:float(np.sqrt(date_risk[season==i].mean())) for i,name in enumerate(['DJF','MAM','JJA','SON']) if (season==i).any()}
    summary={'model_id':model_id,'pool':pool,'anchor':anchor,'setting':setting['id'],**score,'year_rmse':yearly,'season_rmse':seasonal,
        'fit_seconds':fit_seconds,'inference_seconds':inference_seconds,'fit_threads':n_jobs,'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'train_rows':len(y),'eval_rows':len(ty),'model_parameters':model.get_params(),'feature_names':names,'matrix_manifest_sha256':matrix_hash,
        'exploratory_tuning':True,'production_selection':False,'scientific_closure':False}
    bundle={'model':model,'metadata':{**summary,'plan_signature':plan['signature'],'training_dates':plan['development_dates'],
        'training_weight':'equal total per date: 1/n_date','sampling_cap':256,'minimum_native':1,'residual_target':anchor==ANCHORS[1],
        'input_feature_indices':indices,'prediction_field':'signed_orbit_grid_AOD550','nominal_time_matching':True,'environment':plan['environment']}}
    joblib.dump(bundle,temp/'bundle.joblib',compress=3)
    check=joblib.load(temp/'bundle.joblib');probe=np.unique(np.linspace(0,len(ty)-1,min(64,len(ty)),dtype=int))
    restored=predict_anchor(check['model'],tx[probe],tx[probe,cams_idx],indices,anchor)
    if not np.allclose(restored,prediction[probe],rtol=1e-12,atol=1e-12):raise ValueError('Saved bundle predictions differ')
    if sha256_file(matrix/'manifest.json')!=matrix_hash:raise ValueError('Matrix manifest changed during fit')
    atomic_json(temp/'summary.json',summary);atomic_json(temp/'audit.json',{'state':'passed','checks':{'verified_matrix_inputs':True,'finite_signed_predictions_all_targets':True,'all_cases_and_exact_weights':True,'saved_bundle_matches_predictions':True},'scientific_closure':False})
    return finish_folder(temp,folder,{'signature':plan['signature'],'model_id':model_id,'pool':pool,'anchor':anchor,'setting':setting['id'],'matrix_manifest_sha256':matrix_hash,'fit_seconds':fit_seconds,'inference_seconds':inference_seconds,'balanced_mse':score['balanced_mse']})


def bounded_jobs(function,tasks,workers,plan,out,callback):
    iterator=iter(tasks)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as executor:
        pending={}
        def refill():
            while len(pending)<workers:
                try:task=next(iterator)
                except StopIteration:return
                pending[executor.submit(function,task)]=task
        refill()
        while pending:
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            try:
                for future in ready:
                    task=pending.pop(future);callback(task,future.result());identity(plan)
            except Exception:
                for future in pending:future.cancel()
                raise
            refill()


def main(config,out,cache_workers,fit_workers,threads,prepare_only,dev_dates=None,tune_dates=None):
    if not 1<=cache_workers<=8 or not 1<=fit_workers<=8 or not 1<=threads<=8:raise ValueError('Invalid concurrency')
    plan=make_plan(config,dev_dates,tune_dates)
    if plan['verification_subset'] and not prepare_only:raise ValueError('Integration subsets cannot fit research models')
    out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan changed')
        elif any(f.name!='.run.lock' for f in out.iterdir()):raise FileExistsError('Unrelated output')
        else:atomic_json(out/'plan.json',plan)
        identity(plan)
        # Interrupted directories are retained for diagnosis; never overwrite them.
        for root in ['cache/training','cache/evaluation','matrices','models']:
            for f in (out/root).glob('.*.partial'):
                dest=out/'incomplete'/(f.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(f),dest)
        if (out/'completion_audit.json').exists():
            a=json.loads((out/'completion_audit.json').read_text())
            if a['state']!='passed' or a['summary_sha256']!=sha256_file(out/'summary.json'):raise ValueError('Completion audit changed')
            for folder in (out/'models').iterdir():verify_folder(folder,plan['signature'])
            print('Completed stage A models verified.',flush=True);return
        status={'state':'running','stage':'cache','started_utc':now(),'cache_workers':cache_workers,'fit_workers':fit_workers,'threads_per_fit':threads,
                'training_days':len(plan['development_dates']),'tuning_days':len(plan['tuning_dates']),'fit_budget':80,
                'model_fits_completed':0,'model_fit_performed':False,'calibration_or_final_values_opened':False,'scientific_closure':False}
        def update(**kwargs):status.update(kwargs,updated_utc=now());atomic_json(out/'status.json',status)
        update()
        try:
            tasks=[(phase,day) for phase,key in [('training','development_dates'),('evaluation','tuning_dates')] for day in plan[key]]
            finished={}
            for phase,day in tasks:
                folder=out/'cache'/phase/day
                if folder.exists():finished[(phase,day)]=verify_folder(folder,plan['signature'])
            update(cache_days_completed=len(finished),cache_days_total=len(tasks))
            def cache_done(task,result):
                finished[task]=result;update(cache_days_completed=len(finished),last_cache_day={'phase':task[0],'date':task[1]})
                if len(finished)%50==0 or len(finished)==len(tasks):print(f'CACHE {len(finished)}/{len(tasks)}',flush=True)
            bounded_jobs(prepare_day,[t for t in tasks if t not in finished],cache_workers,plan,out,cache_done)
            update(stage='matrices');matrix_records={}
            for pool in POOLS:
                if (out/'matrices'/pool).exists():matrix_records[pool]=verify_folder(out/'matrices'/pool,plan['signature'])
            def matrix_done(pool,record):matrix_records[pool]=record;update(matrix_pools_completed=sorted(matrix_records));print('MATRIX '+pool+' ready',flush=True)
            bounded_jobs(pool_matrix,[pool for pool in POOLS if pool not in matrix_records],min(4,cache_workers),plan,out,matrix_done)
            cache_audit={'state':'passed','signature':plan['signature'],'training_days':len(plan['development_dates']),'tuning_days':len(plan['tuning_dates']),
                'verification_subset':plan['verification_subset'],'matrix_manifest_sha256':{pool:sha256_file(out/'matrices'/pool/'manifest.json') for pool in POOLS},
                'checks':{'all_registered_dates':True,'source_phase_geography_and_sampling_audits':True,'all_four_pools':True,'input_code_identity':True},'completed_utc':now()}
            if (out/'cache_audit.json').exists():
                old=json.loads((out/'cache_audit.json').read_text())
                if old['matrix_manifest_sha256']!=cache_audit['matrix_manifest_sha256']:raise ValueError('Cache audit differs')
            else:atomic_json(out/'cache_audit.json',cache_audit)
            if prepare_only:update(state='prepared_and_audited',stage=None);return
            if plan['verification_subset']:raise ValueError('Full experiment dates required')
            update(stage='rf_fitting_and_tuning',model_fit_performed=True)
            all_tasks=[(pool,anchor,setting,threads) for setting in plan['settings'] for pool in POOLS for anchor in ANCHORS]
            complete={};remaining=[]
            for task in all_tasks:
                pool,anchor,setting,_=task;model_id=pool+'__'+anchor+'__'+setting['id'];folder=out/'models'/model_id
                if folder.exists():complete[model_id]=verify_folder(folder,plan['signature'])
                else:remaining.append(task)
            update(model_fits_completed=len(complete))
            def model_done(task,record):
                complete[record['model_id']]=record;update(model_fits_completed=len(complete),last_model=record['model_id'])
                print('MODEL '+record['model_id']+f' complete ({len(complete)}/80)',flush=True)
            bounded_jobs(model_work,remaining,fit_workers,plan,out,model_done)
            if len(complete)!=80:raise ValueError('Incomplete registered fit budget')
            update(stage='comparison_and_completion_audit')
            scores=[]
            for model_id in sorted(complete):
                folder=out/'models'/model_id;verify_folder(folder,plan['signature']);scores.append(json.loads((folder/'summary.json').read_text()))
            table=pd.DataFrame([{k:s[k] for k in ['model_id','pool','anchor','setting','balanced_mse','balanced_rmse','fit_seconds','inference_seconds','train_rows','eval_rows']} for s in scores])
            winner,ranking=select_common_setting(table,plan['settings'],plan['selection_tolerance'])
            table.to_parquet(out/'model_scores.parquet',index=False);ranking.to_parquet(out/'common_setting_ranking.parquet',index=False)
            identity(plan)
            summary={'state':'complete','signature':plan['signature'],'fits':80,'common_rf_setting':winner,'production_model_selected':False,
                'model_manifest_sha256':{k:sha256_file(out/'models'/k/'manifest.json') for k in sorted(complete)},
                'output_sha256':{f:sha256_file(out/f) for f in ['model_scores.parquet','common_setting_ranking.parquet']},
                'completed_utc':now(),'next_stage':'Registered 96-fit feature/target/sampling factorial at this common setting; not automatically launched.','scientific_closure':False}
            atomic_json(out/'summary.json',summary);atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'all_80_models_and_saved_bundles':True,'all_eight_contexts_per_setting':True,'registered_common_setting_rule':True,'source_code_identity':True},'completed_utc':now(),'scientific_closure':False})
            update(state='complete_and_audited',stage=None,completed_utc=now())
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path);p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--cache-workers',type=int,default=8);p.add_argument('--fit-workers',type=int,default=4);p.add_argument('--threads-per-fit',type=int,default=8)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--development-dates',nargs='+');p.add_argument('--tuning-dates',nargs='+')
    a=p.parse_args();main(a.config.resolve(),a.out_dir.resolve(),a.cache_workers,a.fit_workers,a.threads_per_fit,a.prepare_only,a.development_dates,a.tuning_dates)
