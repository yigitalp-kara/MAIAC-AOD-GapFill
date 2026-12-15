#!/usr/bin/env python3
"""Audited, resumable target predictors or support distances for full tuning."""
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.subdaily import SubdailyReader,load_sources,stat_identity
from src.revision.tuning_inputs import target_features,audit_features,support_pools,membership_distances,audit_distances
from scripts.prepare_tuning_target_samples import checked_input

STATE={}
ACQUISITION='config/subdaily_download_plan_by_utc_v1.json'
COMPLETION='results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json'


def make_plan(config,stage,only_dates):
    plan=json.loads(config.read_text())
    if plan['phase']!='tuning' or plan['temporal_windows_minutes']!=[0,10,30] or plan['minimum_native']!=[1,5]:
        raise ValueError('Unregistered phase/population')
    sample=PROJECT/plan['sample_source'];sp=json.loads((sample/'plan.json').read_text())
    plan.update(target_source=sp['target_source'],mask_source=sp['mask_source'],calendar_design=sp['calendar_design'])
    paths=[config,Path(__file__),PROJECT/'scripts/prepare_tuning_target_samples.py']
    paths.extend(PROJECT/n for n in ['src/revision/tuning_inputs.py','src/revision/temporal_support.py',
        'src/revision/orbit_grid_builder.py','src/revision/subdaily.py','src/features/feature_engineering.py',
        'src/models/model_registry.py','src/revision/native_collocation.py','src/core/spatial_oi.py',
        'src/revision/build_daily_features.py','src/revision/tuning_masks.py','config/revision_protocol.json',
        'config/expanded_tuning_protocol_v1.json','config/temporal_support_v1.json',ACQUISITION,COMPLETION])
    for key in ['sample_source','target_source','mask_source']:
        root=PROJECT/plan[key];audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar']:
            raise ValueError('Full audited tuning source required')
        if sha256_file(root/'summary.json')!=audit['summary_sha256']:raise ValueError('Source summary changed')
        if json.loads((root/'plan.json').read_text())['phase']!='tuning':raise ValueError('Source phase differs')
        paths.extend(root/n for n in ['plan.json','summary.json','completion_audit.json'])
    calendar=PROJECT/plan['calendar_design'];paths.extend(calendar/n for n in ['calendar.csv','spatial_masks.npz'])
    cal=pd.read_csv(calendar/'calendar.csv');dates=cal.loc[(cal.phase=='tuning')&cal.phase_eligible,'date'].tolist()
    if dates!=sp['dates']:raise ValueError('Sample calendar differs')
    if only_dates:
        if len(set(only_dates))!=len(only_dates) or not set(only_dates)<=set(dates):raise ValueError('Invalid integration dates')
        dates=sorted(only_dates)
    sources=load_sources(PROJECT/ACQUISITION,PROJECT/COMPLETION)
    plan.update(stage=stage,dates=dates,verification_subset=bool(only_dates),
        grib_identity=[{k:s[k] for k in ['id','path','bytes','mtime_ns','recorded_sha256']} for s in sources],
        input_and_code_sha256={str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths})
    plan['signature']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    return plan


def init(plan,out):
    global STATE
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        allowed=support_pools(z)
        if not np.array_equal(z['lat'],LAT) or not np.array_equal(z['lon'],LON):raise ValueError('Spatial grid differs')
    STATE={'plan':plan,'out':Path(out),'allowed':allowed}
    for key in ['sample_source','target_source','mask_source']:
        root=PROJECT/plan[key];STATE[key]=(root,json.loads((root/'summary.json').read_text()))
    if plan['stage']=='features':
        sources=load_sources(PROJECT/ACQUISITION,PROJECT/COMPLETION)
        reader=SubdailyReader(sources,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=384)
        STATE['reader']=reader;atexit.register(reader.close)


def check_identity(plan):
    if not all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()):raise ValueError('Input/code changed')
    for source in plan['grib_identity']:
        current=stat_identity(source['path'])
        if any(current[k]!=source[k] for k in ['path','bytes','mtime_ns']):raise ValueError('Raw predictor identity changed')


def work(day):
    s=STATE;plan=s['plan'];start=time.monotonic();folder=s['out']/'days'/day;temp=folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Day already exists')
    names=['targets.parquet'] if plan['stage']=='features' else ['targets.parquet','memberships.parquet']
    sf,sr,sh=checked_input(*s['sample_source'],day,names)
    tn=['weather.parquet'] if plan['stage']=='features' else ['fragment_support.npz']
    tf,tr,th=checked_input(*s['target_source'],day,tn)
    targets=pd.read_parquet(sf/'targets.parquet');checks={'audited_source_hashes':True}
    if not tr['phase_eligible'] or sr['source_manifest_sha256']!=th:raise ValueError('Source relation/phase differs')
    temp.mkdir(parents=True)
    if plan['stage']=='features':
        data,provenance=target_features(targets,s['reader'],LAT,LON,day)
        detail=audit_features(data,provenance,s['reader'],pd.read_parquet(tf/'weather.parquet'),LAT,LON)
        atomic_json(temp/'predictor_provenance.json',provenance)
        checks.update(target_identity_and_values=True,all_42_features_finite=True,raw_time_and_space_oracle=True,previous_weather_exact=True)
        basename='features.parquet';input_digests={'sample_manifest_sha256':sh,'source_manifest_sha256':th}
    else:
        mf,mr,mh=checked_input(*s['mask_source'],day,['masks.npz'])
        if sr['mask_manifest_sha256']!=mh:raise ValueError('Mask relation differs')
        with np.load(tf/'fragment_support.npz',allow_pickle=False) as z:
            tokens=z['tokens'].copy();observed={1:z['observed'].copy(),5:z['observed_n5'].copy()}
        with np.load(mf/'masks.npz',allow_pickle=False) as z:masks=dict(zip(z['case_ids'].tolist(),z['masks']))
        members=pd.read_parquet(sf/'memberships.parquet')
        data,detail=membership_distances(targets,members,tokens,observed,masks,s['allowed'],LAT,LON)
        detail['independent_haversine_queries']=audit_distances(targets,members,data,tokens,observed,masks,s['allowed'],LAT,LON)
        detail['no_support_30']=int(np.isinf(data.distance_km_30).sum())
        checks.update(membership_identity=True,full_masks_and_geography=True,nested_time_support=True,no_support_infinity=True,independent_clock_haversine=True)
        basename='distances.parquet';input_digests={'sample_manifest_sha256':sh,'source_manifest_sha256':th,'mask_manifest_sha256':mh,
            'membership_sha256':sr['output_sha256']['memberships.parquet']}
        checked_input(*s['mask_source'],day,['masks.npz'])
    data.to_parquet(temp/basename,index=False);pd.testing.assert_frame_equal(data,pd.read_parquet(temp/basename));checks['parquet_readback']=True
    checked_input(*s['sample_source'],day,names);checked_input(*s['target_source'],day,tn);checks['input_identity_preserved']=True
    atomic_json(temp/'audit.json',{'checks':checks,'details':detail,'scientific_closure':False})
    record={'date':day,'signature':plan['signature'],'rows':len(data),'source_complete':sr['source_complete'],**input_digests,
        'output_sha256':{p.name:sha256_file(p) for p in temp.iterdir()},'output_data_bytes':sum(p.stat().st_size for p in temp.iterdir()),
        'details':detail,'seconds':time.monotonic()-start,'completed_utc':now(),'model_fit_performed':False,'scientific_closure':False}
    atomic_json(temp/'manifest.json',record);os.replace(temp,folder);return record


def verify_day(folder,plan):
    r=json.loads((folder/'manifest.json').read_text())
    if r['date']!=folder.name or r['signature']!=plan['signature']:raise ValueError('Resume identity differs')
    if not all(sha256_file(folder/n)==h for n,h in r['output_sha256'].items()):raise ValueError('Output changed')
    if not all(json.loads((folder/'audit.json').read_text())['checks'].values()):raise ValueError('Daily audit failed')
    return r


def run(config,out,workers,stage,only_dates):
    if not 1<=workers<=8:raise ValueError('Use 1 to 8 workers')
    plan=make_plan(config,stage,only_dates);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan differs')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Unrelated output')
        else:atomic_json(out/'plan.json',plan)
        check_identity(plan)
        records={d:verify_day(out/'days'/d,plan) for d in plan['dates'] if (out/'days'/d).exists()}
        if (out/'completion_audit.json').exists():
            audit=json.loads((out/'completion_audit.json').read_text());summary=json.loads((out/'summary.json').read_text())
            if set(records)!=set(plan['dates']) or audit['state']!='passed' or not all(audit['checks'].values()) or audit['summary_sha256']!=sha256_file(out/'summary.json'):raise ValueError('Completed audit differs')
            if not all(sha256_file(out/'days'/d/'manifest.json')==h for d,h in summary['day_manifest_sha256'].items()):raise ValueError('Completed manifests differ')
            print('Completed inputs reverified; output identities preserved.',flush=True);return
        for p in (out/'days').glob('.*.partial') if (out/'days').exists() else []:
            dest=out/'incomplete'/(p.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(p),dest)
        state={'state':'running','stage':stage,'started_utc':now(),'signature':plan['signature'],'workers':workers,
            'total_dates':len(plan['dates']),'completed_dates':sorted(records),'model_fit_performed':False,'scientific_closure':False,'calibration_or_final_values_opened':False}
        atomic_json(out/'status.json',state)
        try:
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as pool:
                pending={pool.submit(work,d):d for d in plan['dates'] if d not in records}
                for future in as_completed(pending):
                    day=pending[future]
                    try:records[day]=future.result()
                    except Exception:
                        for other in pending:other.cancel()
                        state['failed_date']=day;raise
                    state.update(completed_dates=sorted(records),updated_utc=now(),last_day=records[day]);atomic_json(out/'status.json',state)
                    print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}): {records[day]["rows"]} {stage} rows in {records[day]["seconds"]:.1f}s',flush=True)
                    check_identity(plan)
            summary={'state':'complete','stage':stage,'signature':plan['signature'],'days':len(records),
                **{k:sum(r[k] for r in records.values()) for k in ['rows','output_data_bytes']},
                'day_manifest_sha256':{d:sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                'details':{k:sum(r['details'][k] for r in records.values()) for k in next(iter(records.values()))['details']},
                'full_tuning_calendar':not plan['verification_subset'],'completed_utc':now(),'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'summary.json',summary)
            for d in plan['dates']:verify_day(out/'days'/d,plan)
            check_identity(plan)
            audit={'state':'passed','days':len(records),'summary_sha256':sha256_file(out/'summary.json'),
                'full_tuning_calendar':not plan['verification_subset'],'completed_utc':now(),
                'checks':{'all_planned_dates':set(records)==set(plan['dates']),'all_output_hashes_and_daily_checks':True,'input_code_raw_identity':True},
                'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'completion_audit.json',audit)
            state.update(state='complete_and_audited',completed_utc=now(),audit_sha256=sha256_file(out/'completion_audit.json'));atomic_json(out/'status.json',state)
        except Exception as exc:
            state.update(state='failed',error=str(exc),updated_utc=now());atomic_json(out/'status.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--stage',choices=['features','distances'],required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--only-dates',nargs='+')
    a=p.parse_args();run(a.config.resolve(),a.out_dir.resolve(),a.workers,a.stage,a.only_dates)
