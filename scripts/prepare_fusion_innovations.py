#!/usr/bin/env python3
"""Prepare complete own-time source innovations; never score a fusion model."""
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.subdaily import SubdailyReader,load_sources,stat_identity
from src.revision.fusion_inputs import aligned_innovations,audit_innovations
from scripts.prepare_tuning_target_samples import checked_input
from scripts.run_rf_stage_a import finish_folder,verify_folder,identity
from scripts.run_rf_seed_confirmation import signature

STATE={}
ACQUISITION='config/subdaily_download_plan_by_utc_v1.json'
COMPLETION='results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json'


def make_plan(config,only_dates=None):
    design=json.loads(config.read_text());protocol=json.loads((PROJECT/design['protocol']).read_text())
    if design['phase']!='tuning' or design['L_km']!=protocol['fusion']['isotropic_L_km'] or design['aspect_ratios']!=protocol['fusion']['anisotropy']['aspect_ratios']:
        raise ValueError('Registered phase/spatial family differs')
    fp=json.loads((PROJECT/design['feature_source']/'plan.json').read_text());identity(fp)
    paths=[config,Path(__file__),PROJECT/'src/revision/fusion_inputs.py',PROJECT/'src/revision/fusion_numerics.py',
        PROJECT/'tests/test_fusion_inputs.py',PROJECT/'tests/test_fusion_numerics.py',PROJECT/'scripts/verify_fusion_inputs.py',
        PROJECT/'config/expanded_tuning_protocol_v1.json',PROJECT/'scripts/run_rf_stage_a.py',PROJECT/'scripts/run_rf_seed_confirmation.py']
    for key in ('target_source','feature_source','mask_source'):
        root=PROJECT/design[key];a=json.loads((root/'completion_audit.json').read_text());s=json.loads((root/'summary.json').read_text())
        if a['state']!='passed' or not all(a['checks'].values()) or a['summary_sha256']!=sha256_file(root/'summary.json') or not a['full_tuning_calendar']:
            raise ValueError('Complete audited tuning source required')
        paths.extend(root/n for n in ('plan.json','summary.json','completion_audit.json'))
    dates=fp['dates']
    if len(dates)!=1067 or dates[0]!='2017-01-15' or dates[-1]!='2019-12-17':raise ValueError('Full tuning calendar differs')
    if only_dates is not None:
        if not only_dates or len(set(only_dates))!=len(only_dates) or not set(only_dates)<=set(dates):raise ValueError('Invalid verification dates')
        dates=sorted(only_dates)
    plan={**design,'stage':'own_time_support_innovations','dates':dates,'verification_subset':only_dates is not None,
        'grib_identity':fp['grib_identity'],'input_and_code_sha256':{**fp['input_and_code_sha256'],**{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}},
        'scope':'Complete retained-source candidates; per-case/time/geographic support selection occurs after masks. No fusion scores, calibration/final values or fits.'}
    plan['signature']=signature(plan);return plan


def check_identity(plan):
    identity(plan)
    for source in plan['grib_identity']:
        current=stat_identity(source['path'])
        if any(current[k]!=source[k] for k in ['path','bytes','mtime_ns']):raise ValueError('Predictor source changed')


def init(plan,out):
    global STATE
    sources=load_sources(PROJECT/ACQUISITION,PROJECT/COMPLETION)
    reader=SubdailyReader(sources,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=32)
    atexit.register(reader.close)
    STATE={'plan':plan,'out':Path(out),'reader':reader}
    for key in ('target_source','feature_source'):
        root=PROJECT/plan[key];STATE[key]=(root,json.loads((root/'summary.json').read_text()))
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        STATE['allowed']=~z['primary_excluded'].ravel()


def work(day):
    s=STATE;plan=s['plan'];start=time.monotonic();folder=s['out']/'days'/day;temp=folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Day exists')
    source,sr,sh=checked_input(*s['target_source'],day,['targets.parquet','fragment_support.npz'])
    ff,fr,fh=checked_input(*s['feature_source'],day,['features.parquet'])
    frame=pd.read_parquet(source/'targets.parquet');features=pd.read_parquet(ff/'features.parquet',columns=['orbit_token','flat_grid_index','cams_aod550'])
    if not s['allowed'][frame.flat_grid_index.to_numpy(dtype=int)].all():raise ValueError('Reserved primary support included')
    with np.load(source/'fragment_support.npz',allow_pickle=False) as z:
        tokens=list(z['tokens'].astype(str));size=len(LAT)*len(LON)
        for minimum,key in [(1,'observed'),(5,'observed_n5')]:
            for i,token in enumerate(tokens):
                expected=np.flatnonzero(np.unpackbits(z[key][i],count=size,bitorder='little') & s['allowed'])
                actual=frame.loc[(frame.orbit_token==token)&(frame.observed_native_pixels>=minimum),'flat_grid_index'].to_numpy()
                np.testing.assert_array_equal(np.sort(actual),expected)
    data,provenance=aligned_innovations(frame,s['reader'],LAT,LON,day)
    details=audit_innovations(frame,data,provenance,s['reader'],LAT,LON,features)
    temp.mkdir(parents=True);data.to_parquet(temp/'innovations.parquet',index=False)
    pd.testing.assert_frame_equal(data,pd.read_parquet(temp/'innovations.parquet'))
    atomic_json(temp/'provenance.json',provenance)
    checked_input(*s['target_source'],day,['targets.parquet','fragment_support.npz']);checked_input(*s['feature_source'],day,['features.parquet'])
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'source_files_before_after':True,'complete_n1_and_n5_source_populations':True,
        'primary_exclusion':True,'own_token_time_and_independent_bilinear':True,'all_sampled_target_cams_equal':True,
        'signed_float64_innovation':True,'persisted_row_identity':True},'details':details,'fusion_scores_computed':False})
    return finish_folder(temp,folder,{'signature':plan['signature'],'date':day,'rows':len(data),'tokens':len(provenance),
        'source_manifest_sha256':sh,'feature_manifest_sha256':fh,'source_complete':sr['source_complete'],
        'seconds':time.monotonic()-start,'fusion_scores_computed':False})


def run(config,out,workers,only_dates=None,register_only=False):
    if not 1<=workers<=8:raise ValueError('Use one to eight workers')
    plan=make_plan(config,only_dates);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan differs')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Unrelated output directory')
        else:atomic_json(out/'plan.json',plan)
        check_identity(plan)
        if register_only:print(json.dumps({'registered':True,'signature':plan['signature'],'days':len(plan['dates'])}));return
        records={d:verify_folder(out/'days'/d,plan['signature']) for d in plan['dates'] if (out/'days'/d).exists()}
        if (out/'completion_audit.json').exists():
            a=json.loads((out/'completion_audit.json').read_text());s=json.loads((out/'summary.json').read_text())
            if len(records)!=len(plan['dates']) or a['state']!='passed' or not all(a['checks'].values()) or a['summary_sha256']!=sha256_file(out/'summary.json'):raise ValueError('Completed audit differs')
            for day,h in s['day_manifest_sha256'].items():
                if sha256_file(out/'days'/day/'manifest.json')!=h:raise ValueError('Completed source manifest changed')
            print('Completed innovations reverified; outputs unchanged.');return
        for path in (out/'days').glob('.*.partial'):
            dest=out/'incomplete'/(path.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(path),dest)
        status={'state':'running','started_utc':now(),'dates_total':len(plan['dates']),'dates_completed':len(records),'workers':workers,
            'verification_subset':plan['verification_subset'],'fusion_scores_computed':False,'model_fit_performed':False,
            'calibration_or_final_values_opened':False,'production_model_selected':False}
        def update(**kw):status.update(kw,updated_utc=now());atomic_json(out/'status.json',status)
        update()
        try:
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as pool:
                pending={pool.submit(work,d):d for d in plan['dates'] if d not in records}
                for future in as_completed(pending):
                    day=pending[future];records[day]=future.result();check_identity(plan)
                    update(dates_completed=len(records),last_day=day,last_seconds=records[day]['seconds'])
                    print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}), {records[day]["rows"]} rows, {records[day]["seconds"]:.1f}s',flush=True)
            for day in plan['dates']:verify_folder(out/'days'/day,plan['signature'])
            summary={'state':'complete','signature':plan['signature'],'days':len(records),'rows':sum(r['rows'] for r in records.values()),
                'output_data_bytes':sum(r['output_data_bytes'] for r in records.values()),'completed_utc':now(),
                'day_manifest_sha256':{d:sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                'full_tuning_calendar':not plan['verification_subset'],'fusion_scores_computed':False,'scientific_closure':False}
            atomic_json(out/'summary.json',summary)
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'all_requested_dates':True,'source_input_and_code_unchanged':True,'every_day_manifest_verified':True,
                    'all_source_native_populations':True,'independent_clock_bilinear_and_existing_features':True,
                    'exact_signed_innovations_and_row_identity':True,'no_fusion_scores_or_final_values':True},
                'full_tuning_calendar':not plan['verification_subset'],'completed_utc':now()})
            update(state='complete_and_audited',completed_utc=now())
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--dates',nargs='+');p.add_argument('--register-only',action='store_true');args=p.parse_args()
    run(args.config.resolve(),args.out_dir.resolve(),args.workers,args.dates,args.register_only)
