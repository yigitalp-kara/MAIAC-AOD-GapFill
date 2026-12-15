#!/usr/bin/env python3
"""Prepare nested target samples from audited tuning masks, without model fits."""
import argparse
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
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.mask_target_samples import sample_cases, verify_samples
from src.revision.tuning_masks import now

STATE={}


def make_plan(config, only_dates=None, mask_root=None):
    design=json.loads(config.read_text())
    if design['phase']!='tuning':raise ValueError('Only tuning target samples are authorised')
    if (design['maximum_per_case_pool_minimum']!=1024 or design['nested_prefix']!=256
        or design['minimum_native']!=[1,5] or design['target_pools']!=['primary','west','central','east']):
        raise ValueError('Configuration differs from the registered sampling populations/budgets')
    if mask_root:
        if not only_dates:raise ValueError('Alternate masks allowed only for explicit integration dates')
        design['mask_source']=str(mask_root.resolve().relative_to(PROJECT))
    source,masks=[PROJECT/design[k] for k in ['target_source','mask_source']]
    paths=[config,Path(__file__),PROJECT/'src/revision/mask_target_samples.py',PROJECT/'src/revision/temporal_support.py',
           PROJECT/'src/revision/benchmark_masks.py',PROJECT/'src/revision/build_daily_features.py',
           PROJECT/'src/revision/full_record_design.py',PROJECT/'src/revision/tuning_masks.py',
           PROJECT/'config/revision_protocol.json',PROJECT/'config/expanded_tuning_protocol_v1.json']
    for root in [source,masks]:
        audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not all(audit['checks'].values()):raise ValueError('Unaudited source')
        if root==source or not only_dates:
            if not audit['full_tuning_calendar']:raise ValueError('Complete audited tuning source required')
        if sha256_file(root/'summary.json')!=audit['summary_sha256']:raise ValueError('Source summary changed')
        paths.extend(root/n for n in ['plan.json','summary.json','completion_audit.json'])
    sp=json.loads((source/'plan.json').read_text());mp=json.loads((masks/'plan.json').read_text())
    if sp['phase']!='tuning' or mp['phase']!='tuning' or mp['support_source']!=design['target_source']:
        raise ValueError('Incompatible phase or support source')
    base=PROJECT/sp['calendar_design'];calendar=pd.read_csv(base/'calendar.csv')
    dates=calendar.loc[(calendar.phase=='tuning')&calendar.phase_eligible,'date'].tolist()
    if only_dates:
        if len(set(only_dates))!=len(only_dates) or not set(only_dates)<=set(dates):raise ValueError('Invalid integration dates')
        dates=sorted(only_dates)
    if not set(dates)<=set(mp['dates']):raise ValueError('Requested mask dates unavailable')
    if not only_dates and set(dates)!=set(mp['dates']):raise ValueError('Full mask calendar differs')
    paths.extend([base/'calendar.csv',base/'spatial_masks.npz'])
    hashes={str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}
    plan={**design,'calendar_design':sp['calendar_design'],'dates':dates,'verification_subset':bool(only_dates),'input_and_code_sha256':hashes}
    plan['signature']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    return plan


def init(plan,out):
    global STATE
    base=PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:
        primary=~z['primary_excluded'].ravel()
        pools={'primary':primary,**{p:primary&z[p+'_validation'].ravel() for p in ['west','central','east']}}
    source,masks=[PROJECT/plan[k] for k in ['target_source','mask_source']]
    STATE={'plan':plan,'out':Path(out),'pools':pools,'source':source,'masks':masks,
           'source_summary':json.loads((source/'summary.json').read_text()),
           'mask_summary':json.loads((masks/'summary.json').read_text())}


def checked_input(root,summary,day,names):
    folder=root/'days'/day
    digest=summary['day_manifest_sha256'][day]
    if sha256_file(folder/'manifest.json')!=digest:raise ValueError('Source manifest changed')
    r=json.loads((folder/'manifest.json').read_text())
    for n in names:
        if sha256_file(folder/n)!=r['output_sha256'][n]:raise ValueError('Source data changed: '+n)
    return folder,r,digest


def work(day):
    start=time.monotonic();s=STATE;plan=s['plan']
    folder=s['out']/'days'/day;temp=folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Target sample day already exists')
    sf,sr,sh=checked_input(s['source'],s['source_summary'],day,['targets.parquet','fragment_support.npz'])
    mf,mr,mh=checked_input(s['masks'],s['mask_summary'],day,['masks.npz','cases.parquet'])
    if not sr['phase_eligible']:raise ValueError('Purged target day')
    source=pd.read_parquet(sf/'targets.parquet')
    with np.load(mf/'masks.npz',allow_pickle=False) as z:packed,case_ids=z['masks'],z['case_ids'].tolist()
    targets,members,populations=sample_cases(source,packed,case_ids,s['pools'],day,plan['seed'])
    with np.load(sf/'fragment_support.npz',allow_pickle=False) as z:
        checks=verify_samples(source,targets,members,populations,packed,case_ids,s['pools'],z,day,plan['seed'])
    cases=pd.read_parquet(mf/'cases.parquet').set_index('case_id')
    actual=populations[(populations.pool=='primary')&(populations.minimum_native==1)].set_index('case_id')
    if not np.array_equal(actual.loc[cases.index,'N'],cases.withheld_primary_fragment_rows):raise ValueError('Published mask target counts differ')
    checks['primary_counts_match_mask_audit']=True
    temp.mkdir(parents=True)
    for name,table in [('targets',targets),('memberships',members),('populations',populations)]:
        table.to_parquet(temp/(name+'.parquet'),index=False)
        pd.testing.assert_frame_equal(table,pd.read_parquet(temp/(name+'.parquet')))
    checks['parquet_readback']=True
    checked_input(s['source'],s['source_summary'],day,['targets.parquet','fragment_support.npz'])
    checked_input(s['masks'],s['mask_summary'],day,['masks.npz','cases.parquet'])
    checks['source_identity_preserved']=True
    atomic_json(temp/'audit.json',{'checks':checks,'scientific_closure':False})
    record={'date':day,'signature':plan['signature'],'unique_targets':len(targets),'memberships':len(members),
        'population_rows':len(populations),'empty_populations':int(populations.N.eq(0).sum()),
        'source_complete':sr['source_complete'],'source_manifest_sha256':sh,'mask_manifest_sha256':mh,
        'output_sha256':{p.name:sha256_file(p) for p in temp.iterdir()},
        'output_data_bytes':sum(p.stat().st_size for p in temp.iterdir()),'seconds':time.monotonic()-start,
        'completed_utc':now(),'predictor_values_computed':False,'support_distances_computed':False,
        'model_fit_performed':False,'scientific_closure':False}
    atomic_json(temp/'manifest.json',record);os.replace(temp,folder)
    return record


def verify_day(folder,plan):
    r=json.loads((folder/'manifest.json').read_text())
    if r['date']!=folder.name or r['signature']!=plan['signature']:raise ValueError('Resume identity differs')
    if not all(sha256_file(folder/n)==h for n,h in r['output_sha256'].items()):raise ValueError('Target sample data changed')
    if not all(json.loads((folder/'audit.json').read_text())['checks'].values()):raise ValueError('Daily sample checks failed')
    return r


def run(config,out,workers,only_dates=None,mask_root=None):
    if not 1<=workers<=8:raise ValueError('Use 1 to 8 workers')
    plan=make_plan(config,only_dates,mask_root);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan differs')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Refusing unrelated output')
        else:atomic_json(out/'plan.json',plan)
        records={d:verify_day(out/'days'/d,plan) for d in plan['dates'] if (out/'days'/d).exists()}
        if (out/'completion_audit.json').exists():
            audit=json.loads((out/'completion_audit.json').read_text());summary=json.loads((out/'summary.json').read_text())
            if set(records)!=set(plan['dates']) or audit['summary_sha256']!=sha256_file(out/'summary.json'):raise ValueError('Completed audit differs')
            if not all(sha256_file(out/'days'/d/'manifest.json')==h for d,h in summary['day_manifest_sha256'].items()):raise ValueError('Completed manifests differ')
            print('Completed target samples verified; all output identities preserved.',flush=True);return
        for p in (out/'days').glob('.*.partial') if (out/'days').exists() else []:
            target=out/'incomplete'/(p.name+'.'+str(time.time_ns()));target.parent.mkdir(exist_ok=True);shutil.move(str(p),target)
        state={'state':'running','stage':'masked_target_sampling','signature':plan['signature'],'started_utc':now(),
            'workers':workers,'total_dates':len(plan['dates']),'completed_dates':sorted(records),'resumed_days':len(records),
            'model_fit_performed':False,'scientific_closure':False,'calibration_or_final_values_opened':False}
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
                    state.update(completed_dates=sorted(records),updated_utc=now(),last_day=records[day])
                    atomic_json(out/'status.json',state)
                    print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}): {records[day]["memberships"]} target memberships',flush=True)
                    if not all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()):raise ValueError('Input/code changed')
            summary={'state':'complete','signature':plan['signature'],'days':len(records),
                **{k:sum(r[k] for r in records.values()) for k in ['unique_targets','memberships','population_rows','empty_populations','output_data_bytes']},
                'day_manifest_sha256':{d:sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                'full_tuning_calendar':not plan['verification_subset'],'completed_utc':now(),
                'predictor_values_computed':False,'support_distances_computed':False,'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'summary.json',summary)
            state.update(stage='completion_audit',updated_utc=now());atomic_json(out/'status.json',state)
            for d in plan['dates']:verify_day(out/'days'/d,plan)
            if not all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()):raise ValueError('Completion identity changed')
            audit={'state':'passed','days':len(records),'summary_sha256':sha256_file(out/'summary.json'),
                'full_tuning_calendar':not plan['verification_subset'],'completed_utc':now(),
                'checks':{'all_planned_dates':set(records)==set(plan['dates']),'all_daily_output_hashes_and_checks':True,
                          'source_mask_population_arithmetic':True,'input_code_identity':True},
                'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'completion_audit.json',audit)
            state.update(state='complete_and_audited',stage=None,completed_utc=now(),audit_sha256=sha256_file(out/'completion_audit.json'))
            atomic_json(out/'status.json',state)
        except Exception as exc:
            state.update(state='failed',error=str(exc),updated_utc=now());atomic_json(out/'status.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path)
    p.add_argument('--out-dir',required=True,type=Path);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--only-dates',nargs='+');p.add_argument('--mask-root',type=Path)
    a=p.parse_args();run(a.config.resolve(),a.out_dir.resolve(),a.workers,a.only_dates,a.mask_root)
