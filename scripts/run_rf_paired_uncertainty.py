#!/usr/bin/env python3
"""Audit all completed RF risks and compute paired UTC-date/block intervals."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_stage_a import score_cases
from src.revision.rf_paired_uncertainty import (POOLS, result_id, validate_calendar, append_four_contexts,
    comparison_catalogue, draw_indices, bootstrap_risks, interval_tables)
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.run_rf_seed_confirmation import signature

STATE={}


def consumed_files(folder, digest, expected_signature, names):
    if sha256_file(folder/'manifest.json')!=digest: raise ValueError('Source manifest changed')
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['signature']!=expected_signature: raise ValueError('Source signature differs')
    paths=[folder/'manifest.json']
    for name in names:
        if sha256_file(folder/name)!=manifest['output_sha256'][name]: raise ValueError('Consumed source file changed: '+name)
        paths.append(folder/name)
    return paths


def make_plan(config):
    design=json.loads(config.read_text()); protocol=json.loads((PROJECT/design['protocol']).read_text())
    if (design['repetitions'],design['seed'],design['block_days'],design['methods'],design['quantiles'],design['quantile_method'],
            design['tuning_dates'],design['evaluation_minimum_native'],design['evaluation_cap']) != (
            5000,20261206,28,['utc_date','moving_block_28_days'],[.025,.975],'linear',1067,1,256):
        raise ValueError('Unregistered uncertainty scope')
    if (protocol['statistics']['date_bootstrap_repetitions'],protocol['statistics']['seed'])!=(5000,20261206):
        raise ValueError('Expanded statistical protocol differs')
    expected_fits={'stage_a':80,'stage_b':96,'refinement':64,'seed_confirmation':32,'learning_curve':4,'min_native':8}
    if {k:v['fits'] for k,v in design['sources'].items()}!=expected_fits: raise ValueError('Source cohort scope differs')
    paths=[config,Path(__file__),PROJECT/'src/revision/rf_paired_uncertainty.py',PROJECT/'tests/test_rf_paired_uncertainty.py',
           PROJECT/'scripts/verify_rf_paired_uncertainty.py']; hashes={}; records=[]; sources={}; dates=None
    for cohort in expected_fits:
        spec=design['sources'][cohort]
        root=PROJECT/spec['root']; plan_name='fit_plan.json' if cohort=='learning_curve' else 'plan.json'
        source_plan=json.loads((root/plan_name).read_text()); identity(source_plan)
        if signature({k:v for k,v in source_plan.items() if k!='signature'})!=source_plan['signature']:
            raise ValueError('Source plan content differs')
        summary=json.loads((root/'summary.json').read_text()); audit=json.loads((root/'completion_audit.json').read_text())
        if (summary['state']!='complete' or summary['fits']!=spec['fits'] or summary['signature']!=spec['signature']
                or source_plan['signature']!=spec['signature'] or source_plan.get('verification_subset',False)
                or audit['state']!='passed' or not audit['checks'] or not all(audit['checks'].values())
                or audit['summary_sha256']!=sha256_file(root/'summary.json') or summary['production_model_selected']):
            raise ValueError('Full audited source required: '+cohort)
        if dates is None: dates=source_plan['tuning_dates']
        if dates!=source_plan['tuning_dates'] or len(source_plan['development_dates'])!=5100:
            raise ValueError('Source calendars differ')
        if cohort=='stage_a':
            ap=source_plan; matrix_hashes=json.loads((root/'cache_audit.json').read_text())['matrix_manifest_sha256']
            paths.append(root/'cache_audit.json')
        hashes.update(source_plan['input_and_code_sha256']); paths.extend(root/n for n in [plan_name,'summary.json','completion_audit.json'])
        for name,digest in summary['output_sha256'].items():
            if sha256_file(root/name)!=digest: raise ValueError('Completed source table changed')
            paths.append(root/name)
        if len(summary['model_manifest_sha256'])!=spec['fits']: raise ValueError('Fitted artifact count differs')
        for mid,digest in sorted(summary['model_manifest_sha256'].items()):
            folder=root/'models'/mid; names=['summary.json','audit.json','case_metrics.parquet','date_mse.parquet','coverage.parquet']
            paths+=consumed_files(folder,digest,spec['signature'],names)
            s=json.loads((folder/'summary.json').read_text()); params=s['model_parameters']
            meta={'cohort':cohort,'architecture':s.get('architecture',s.get('anchor')),'sampling_arm':s.get('sampling_arm','natural'),
                'setting':s['setting'],'training_cap':256 if cohort in ('stage_a','stage_b') else 2048 if cohort=='learning_curve' else 1024,
                'training_minimum_native':5 if cohort=='min_native' else 1,'seed':params['random_state'],'pool':s['pool'],'source_kind':'fitted_model'}
            meta['result_id']=result_id(meta)
            evaluation_hash=s.get('evaluation_manifest_sha256',s.get('matrix_manifest_sha256'))
            if evaluation_hash!=matrix_hashes[meta['pool']]: raise ValueError('Evaluation targets changed')
            records.append({'metadata':meta,'folder':str(folder.relative_to(PROJECT)),'raw_model_id':mid,'manifest_sha256':digest,
                'source_signature':spec['signature'],'case_file':'case_metrics.parquet','risk_file':'date_mse.parquet',
                'consumed_names':names,'expected_rmse':s['balanced_rmse']})
        sources[cohort]={'root':spec['root'],'plan_file':plan_name,'signature':spec['signature'],'fits':spec['fits']}
    if len(dates)!=1067: raise ValueError('Full tuning calendar required')
    validate_calendar(dates,28)
    aroot=PROJECT/design['sources']['stage_a']['root']
    for pool in POOLS:
        folder=aroot/'matrices'/pool; names=['cases.parquet','audit.json','coverage.parquet','cams_cases.parquet','cams_date_mse.parquet','bias_cases.parquet']
        paths+=consumed_files(folder,matrix_hashes[pool],ap['signature'],names)
        audit=json.loads((folder/'audit.json').read_text())
        for key,raw_id,case,risk,score_key in [('cams','CAMS','cams_cases.parquet','cams_date_mse.parquet','baseline_score'),
            ('cams_development_bias','CAMS_development_bias','bias_cases.parquet',None,'bias_score')]:
            meta={'cohort':'baseline','architecture':key,'sampling_arm':'none' if key=='cams' else 'natural',
                'setting':'none','training_cap':0 if key=='cams' else 256,'training_minimum_native':0 if key=='cams' else 1,
                'seed':0,'pool':pool,'source_kind':'existing_baseline'}; meta['result_id']=result_id(meta)
            records.append({'metadata':meta,'folder':str(folder.relative_to(PROJECT)),'raw_model_id':raw_id,
                'manifest_sha256':matrix_hashes[pool],'source_signature':ap['signature'],'case_file':case,'risk_file':risk,
                'consumed_names':names,'expected_rmse':audit[score_key]['balanced_rmse']})
    records.sort(key=lambda r:r['metadata']['result_id'])
    for i,r in enumerate(records):r['cache_key']='item_'+str(i).zfill(4)
    meta=pd.DataFrame([r['metadata'] for r in records]); empty=pd.DataFrame(np.zeros((2,len(meta))),columns=meta.result_id)
    _,expanded=append_four_contexts(empty,meta); contrasts=comparison_catalogue(expanded)
    if len(records)!=292 or len(expanded)!=364: raise ValueError('Unexpected full analysis catalogue')
    plan={**design,'dates':dates,'records':records,'catalogue':json.loads(expanded.to_json(orient='records')),
        'contrasts':contrasts.to_dict('records'),'source_plans':sources,'stage_a_matrix_sha256':matrix_hashes,
        'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__},
        'input_and_code_sha256':{**hashes,**{str(q.resolve().relative_to(PROJECT)):sha256_file(q) for q in paths}}}
    plan['signature']=signature(plan)
    return plan


def init(plan, out):
    global STATE
    aroot=PROJECT/plan['sources']['stage_a']['root']
    STATE={'plan':plan,'out':Path(out),'cases':{p:pd.read_parquet(aroot/'matrices'/p/'cases.parquet') for p in POOLS},
           'coverage':{p:pd.read_parquet(aroot/'matrices'/p/'coverage.parquet') for p in POOLS}}


def prepare_risk(record):
    plan=STATE['plan']; out=STATE['out']; folder=out/'cache'/record['cache_key']; temp=folder.with_name('.'+folder.name+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Risk cache already exists')
    source=PROJECT/record['folder']; consumed_files(source,record['manifest_sha256'],record['source_signature'],record['consumed_names'])
    audit=json.loads((source/'audit.json').read_text())
    if audit['state']!='passed' or not audit['checks'] or not all(audit['checks'].values()): raise ValueError('Source model audit failed')
    meta=record['metadata']; pool=meta['pool']; canonical=STATE['cases'][pool]; cases=pd.read_parquet(source/record['case_file'])
    if not cases[list(canonical)].equals(canonical): raise ValueError('Case target populations differ from Stage A')
    score,risk,coverage=score_cases(cases,record['raw_model_id'])
    if (risk.index.tolist()!=plan['dates'] or not coverage.equals(STATE['coverage'][pool])
            or not coverage.equals(pd.read_parquet(source/'coverage.parquet'))):
        raise ValueError('Date/arm coverage differs')
    if record['risk_file']:
        stored=pd.read_parquet(source/record['risk_file'])
        if not stored.index.equals(risk.index) or list(stored)!=list(risk): raise ValueError('Stored daily risk identity differs')
        np.testing.assert_allclose(risk,stored,rtol=1e-13,atol=1e-15)
    if not np.isclose(score['balanced_rmse'],record['expected_rmse'],rtol=1e-13,atol=1e-15):
        raise ValueError('Recomputed point RMSE differs')
    risk.columns=[meta['result_id']]; temp.mkdir(parents=True)
    risk.to_parquet(temp/'date_mse.parquet'); coverage.to_parquet(temp/'coverage.parquet')
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'source_consumed_files':True,'identical_case_populations':True,
        'full_common_date_calendar':True,'recomputed_risk_and_point':True,'retained_empty_cases_and_arms':True},'score':score,
        'all_cases':len(cases),'empty_cases_all_arms':int(cases.target_rows.eq(0).sum()),
        'source_manifest_sha256':record['manifest_sha256'],'prediction_arrays_reread':False})
    return finish_folder(temp,folder,{'signature':plan['signature'],'result_id':meta['result_id'],'source_manifest_sha256':record['manifest_sha256']})


def verify_completed(out):
    plan=json.loads((out/'plan.json').read_text()); identity(plan)
    summary=json.loads((out/'summary.json').read_text()); audit=json.loads((out/'completion_audit.json').read_text())
    if (summary['signature']!=plan['signature'] or summary['state']!='complete' or audit['state']!='passed'
            or not audit['checks'] or not all(audit['checks'].values()) or audit['summary_sha256']!=sha256_file(out/'summary.json')
            or summary['input_results']!=292 or summary['reported_results']!=364 or summary['contrasts']!=len(plan['contrasts'])):
        raise ValueError('Uncertainty completion audit differs')
    for name,digest in summary['output_sha256'].items():
        if sha256_file(out/name)!=digest: raise ValueError('Completed uncertainty output changed')
    for name,digest in summary['method_manifest_sha256'].items():
        folder=out/'methods'/name
        if sha256_file(folder/'manifest.json')!=digest: raise ValueError('Method output manifest changed')
        verify_folder(folder,plan['signature'])


def main(config,out,workers=4,register_only=False):
    if not 1<=workers<=4: raise ValueError('Use one to four preparation workers')
    plan=make_plan(config); out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan: raise ValueError('Resume plan changed')
        elif any(p.name!='.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json',plan)
        if register_only: print(json.dumps({'registered':True,'signature':plan['signature'],'input_results':292,'contrasts':len(plan['contrasts'])})); return
        if (out/'completion_audit.json').exists(): verify_completed(out); print('Completed analysis verified; no outputs changed.'); return
        for sub in ('cache','methods'):
            for path in (out/sub).glob('.*.partial'):
                dest=out/'incomplete'/(path.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(path),dest)
        status={'state':'running','started_utc':now(),'input_results_total':292,'input_results_completed':0,
            'methods_completed':[],'repetitions':5000,'days':1067,'model_fit_performed':False,
            'calibration_or_final_values_opened':False,'production_model_selected':False,'scientific_closure':False}
        def update(**kwargs):status.update(kwargs,updated_utc=now());atomic_json(out/'status.json',status)
        update(stage='source_case_and_date_audit')
        try:
            complete={}
            for r in plan['records']:
                folder=out/'cache'/r['cache_key']
                if folder.exists():complete[r['cache_key']]=verify_folder(folder,plan['signature'])
            tasks=[r for r in plan['records'] if r['cache_key'] not in complete]
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as executor:
                futures={executor.submit(prepare_risk,r):r for r in tasks}
                for future in as_completed(futures):
                    r=futures[future];complete[r['cache_key']]=future.result();update(input_results_completed=len(complete))
                    if len(complete)%20==0 or len(complete)==292:print(f'RISK {len(complete)}/292',flush=True)
            update(stage='assembling_paired_risks',input_results_completed=len(complete)); blocks=[]
            for r in plan['records']:
                folder=out/'cache'/r['cache_key'];verify_folder(folder,plan['signature']);blocks.append(pd.read_parquet(folder/'date_mse.parquet'))
            raw=pd.concat(blocks,axis=1)
            if raw.isna().any().any() or raw.index.tolist()!=plan['dates']:raise ValueError('Common date pairing lost')
            risks,meta=append_four_contexts(raw,pd.DataFrame([r['metadata'] for r in plan['records']]))
            contrasts=comparison_catalogue(meta)
            if json.loads(meta.to_json(orient='records'))!=plan['catalogue'] or contrasts.to_dict('records')!=plan['contrasts']:
                raise ValueError('Declared result/contrast scope changed')
            # Assembly is deterministic; preserve completed top-level artifacts on resume.
            for name,frame,index in [('date_mse.parquet',risks,True),('catalogue.parquet',meta,False),('contrasts.parquet',contrasts,False)]:
                if (out/name).exists():pd.testing.assert_frame_equal(pd.read_parquet(out/name),frame)
                else:frame.to_parquet(out/name,index=index)
            methods={};all_metrics=[];all_pairs=[]
            for method in plan['methods']:
                folder=out/'methods'/method;temp=folder.with_name('.'+method+'.partial')
                if folder.exists():verify_folder(folder,plan['signature'])
                else:
                    update(stage='resampling',method=method);temp.mkdir(parents=True)
                    indices,starts=draw_indices(plan['dates'],method,plan['repetitions'],plan['seed'],plan['block_days'])
                    np.save(temp/'date_indices.npy',indices);np.save(temp/'block_starts.npy',starts)
                    with threadpool_limits(limits=4,user_api='blas'):
                        point,samples=bootstrap_risks(risks.to_numpy(),indices)
                    np.save(temp/'bootstrap_rmse.npy',samples)
                    metrics,pairs=interval_tables(point,samples,meta,contrasts,method)
                    metrics.to_parquet(temp/'rmse_intervals.parquet',index=False);pairs.to_parquet(temp/'paired_intervals.parquet',index=False)
                    exposure=np.bincount(indices.ravel(),minlength=len(plan['dates']))/len(indices)
                    pd.DataFrame({'date':plan['dates'],'mean_selections_per_repetition':exposure}).to_parquet(temp/'date_exposure.parquet',index=False)
                    atomic_json(temp/'audit.json',{'state':'passed','checks':{'paired_indices_all_models_and_pools':True,
                        'draw_multiplicity_retained':True,'fixed_original_point_estimate':True,'all_declared_contrasts':True,
                        'separate_bootstrap_mean_and_endpoint_exposure':True},'method':method,'repetitions':5000,'dates':1067,
                        'reported_results':len(meta),'contrasts':len(contrasts),'mean_total_date_exposure':float(exposure.sum()),
                        'min_date_exposure':float(exposure.min()),'max_date_exposure':float(exposure.max()),
                        'exploratory_tuning':True,'prediction_intervals':False,'multiplicity_adjusted':False})
                    finish_folder(temp,folder,{'signature':plan['signature'],'method':method,'risk_matrix_sha256':sha256_file(out/'date_mse.parquet')})
                methods[method]=sha256_file(folder/'manifest.json')
                all_metrics.append(pd.read_parquet(folder/'rmse_intervals.parquet'));all_pairs.append(pd.read_parquet(folder/'paired_intervals.parquet'))
                update(methods_completed=list(methods));print('METHOD '+method+' complete',flush=True)
            update(stage='completion_audit');pd.concat(all_metrics,ignore_index=True).to_parquet(out/'rmse_intervals.parquet',index=False)
            pd.concat(all_pairs,ignore_index=True).to_parquet(out/'paired_intervals.parquet',index=False)
            identity(plan)
            outputs=['date_mse.parquet','catalogue.parquet','contrasts.parquet','rmse_intervals.parquet','paired_intervals.parquet']
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'completed_utc':now(),
                'input_results':292,'new_fitted_artifacts_reused':284,'existing_baseline_results':8,'reported_results':364,
                'dates':1067,'repetitions_per_method':5000,'methods':plan['methods'],'contrasts':len(contrasts),
                'method_manifest_sha256':methods,'output_sha256':{name:sha256_file(out/name) for name in outputs},
                'model_fit_performed':False,'production_model_selected':False,'scientific_closure':False,
                'scope':'Exploratory masked-MAIAC tuning RMSE intervals. No individual prediction intervals or independent final accuracy.'})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'all_284_fitted_and_eight_baseline_results':True,'source_and_consumed_file_identity':True,
                    'recomputed_case_to_date_risks':True,'identical_case_populations_and_full_calendar':True,
                    'shared_draws_across_models_and_four_contexts':True,'multiplicity_preserved':True,
                    'both_registered_resampling_methods':True,'complete_declared_comparisons':True},
                'completed_utc':now(),'scientific_closure':False})
            verify_completed(out);update(state='complete_and_audited',stage=None,completed_utc=now())
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--register-only',action='store_true');args=parser.parse_args()
    main(args.config.resolve(),args.out_dir.resolve(),args.workers,args.register_only)
