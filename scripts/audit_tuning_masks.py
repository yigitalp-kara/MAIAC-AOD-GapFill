#!/usr/bin/env python3
"""Audit tuning masks with the same independent bit accounting as development."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision import benchmark_masks as masks
from src.revision.tuning_masks import init_worker

CONTEXT={}


def init(plan,root,summary):
    global CONTEXT
    init_worker(plan)
    CONTEXT={'root':Path(root),'plan':plan,'summary':summary,
             'lookup':np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1).astype('uint8')}


def check_day(day):
    root,plan,summary,lookup=[CONTEXT[x] for x in ['root','plan','summary','lookup']]
    folder=root/'days'/day
    if sha256_file(folder/'manifest.json')!=summary['day_manifest_sha256'][day]:
        raise ValueError('Daily manifest changed: '+day)
    record=json.loads((folder/'manifest.json').read_text())
    assert record['signature']==plan['signature'] and record['date']==day
    assert all(sha256_file(folder/name)==h for name,h in record['output_sha256'].items())
    expected,metadata,refs=masks.expected_masks(day)
    tokens,observed,fragment_hash=masks.source_fragments(day)
    assert json.loads((folder/'source_references.json').read_text())=={'days':refs,'target_fragment_sha256':fragment_hash}
    cases=pd.read_parquet(folder/'cases.parquet')
    counts=pd.read_parquet(folder/'fragment_counts.parquet')
    pd.testing.assert_frame_equal(cases[metadata.columns],metadata)
    with np.load(folder/'masks.npz',allow_pickle=False) as z:
        assert list(z['case_ids'])==cases.case_id.tolist() and np.array_equal(z['masks'],expected)
    primary=masks.STATE['primary']
    before=lookup[observed & primary].sum(axis=1,dtype=np.uint64)
    expected_counts=[]
    for i,row in cases.iterrows():
        mask=expected[i]
        held=np.bitwise_and(observed,np.bitwise_and(primary,mask))
        retained=np.bitwise_and(observed,np.bitwise_and(primary,np.bitwise_not(mask)))
        wh=lookup[held].sum(axis=1,dtype=np.uint64);re=lookup[retained].sum(axis=1,dtype=np.uint64)
        assert not np.any(retained & mask) and np.array_equal(held|retained,observed & primary)
        assert np.array_equal(wh+re,before)
        expected_counts.append(np.column_stack([before,wh,re]))
        assert row.mask_grid_cells==lookup[mask].sum(dtype=np.uint64)
        assert row.withheld_primary_fragment_rows==wh.sum() and row.retained_primary_fragment_rows==re.sum()
        assert row.withheld_primary_daily_union==lookup[np.bitwise_or.reduce(held,axis=0)].sum(dtype=np.uint64)
        assert row.retained_primary_daily_union==lookup[np.bitwise_or.reduce(retained,axis=0)].sum(dtype=np.uint64)
        assert row.empty_primary_target==(wh.sum()==0)
    assert not counts.duplicated(['case_id','orbit_token']).any()
    expected_index=pd.MultiIndex.from_product([cases.case_id,tokens],names=['case_id','orbit_token'])
    counts=counts.set_index(['case_id','orbit_token'])
    assert len(counts)==len(expected_index)==record['fragment_count_rows']
    assert set(counts.index)==set(expected_index)
    actual=counts.reindex(expected_index)[['initial_primary','withheld_primary','retained_primary']].to_numpy()
    assert np.array_equal(actual,np.concatenate(expected_counts,axis=0))
    assert record['cases']==len(cases) and record['cases_by_arm']==cases.groupby('arm').size().to_dict()
    assert record['empty_cases']==int(cases.empty_primary_target.sum())
    assert record['output_data_bytes']==sum((folder/name).stat().st_size for name in record['output_sha256'])
    cases.insert(0,'date',day)
    return record,cases


def audit(root,out,workers,update_pipeline=False):
    if workers<1 or workers>16:raise ValueError('Use 1 to 16 workers')
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    if (out/'completion_audit.json').exists():raise FileExistsError('Audit already completed at destination')
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text());status=json.loads((root/'status.json').read_text());checks={}
    digest=sha256_file(Path(__file__))
    original_digest=sha256_file(PROJECT/'scripts/audit_benchmark_masks.py')
    execution={'state':'running','started_utc':datetime.now(timezone.utc).isoformat(),'workers':workers,'source':str(root),
               'original_audit_sha256':original_digest,'parallel_audit_sha256':digest,'input_signature':plan['signature'],
               'method_change':False, 'phase':'tuning','implementation':'Same complete-mask checks; vectorised exact per-token count comparison, independent uint8 bit lookup with uint64 accumulation.',
               'completed_dates':[]}
    atomic_json(out/'parallel_audit_execution.json',execution)
    pipeline=json.loads((root/'pipeline_status.json').read_text()) if update_pipeline else None
    def progress():
        execution['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'parallel_audit_execution.json',execution)
        if pipeline is not None:
            pipeline.update(state=execution['state'],stage='parallel_completion_audit' if execution['state']=='running' else None,
                            audit_script_sha256=digest,original_audit_script_sha256=original_digest,
                            audit_workers=workers,audited_days=len(execution['completed_dates']),updated_utc=execution['updated_utc'])
            if execution['state']=='failed':pipeline['error']=execution['error']
            atomic_json(root/'pipeline_status.json',pipeline)
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    try:
        progress()
        check('complete_matching_signature',status['state']==summary['state']=='complete' and status['signature']==summary['signature']==plan['signature'])
        signed={k:v for k,v in plan.items() if k!='signature'}
        check('plan_signature',hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()==plan['signature'])
        check('input_and_code_hashes',all(sha256_file(PROJECT/name)==h for name,h in plan['input_and_code_sha256'].items()))
        check('all_planned_dates',set(plan['dates'])==set(status['completed_dates'])==set(summary['day_manifest_sha256']))
        calendar=pd.read_csv(PROJECT/plan['calendar_design']/'calendar.csv').set_index('date')
        check('eligible_tuning_only',calendar.loc[plan['dates'],'phase'].eq('tuning').all() and calendar.loc[plan['dates'],'phase_eligible'].all())
        check('no_model_fit_or_final_test',not status['model_fit_performed'] and not status['final_test_values_opened'] and not summary['scientific_closure'])
        check('original_protocol_preserved',sha256_file(PROJECT/'config/revision_protocol.json')=='a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
        records={};tables={}
        with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(root),summary)) as pool:
            pending={pool.submit(check_day,d):d for d in plan['dates']}
            for future in as_completed(pending):
                day=pending[future]
                try:record,table=future.result()
                except Exception as exc:
                    execution.update(state='failed',failed_date=day,error=str(exc));progress()
                    for f in pending:f.cancel()
                    raise
                records[day]=record;tables[day]=table;execution['completed_dates'].append(day)
                if len(records)%100==0 or len(records)==len(plan['dates']):
                    if sha256_file(Path(__file__))!=digest:raise ValueError('Parallel audit source changed')
                    progress();print(f'AUDITED {len(records)}/{len(plan["dates"])} mask days ({workers} workers)',flush=True)
        table=pd.concat([tables[d] for d in plan['dates']],ignore_index=True)
        table.to_parquet(out/'case_summary.parquet',index=False)
        for name in ['daily_manifest_and_output_hashes','source_support_identities','frozen_real_masks_and_circles',
                     'unknown_geometry_not_transferred_as_gap','mask_removed_from_every_fragment',
                     'independent_popcount_and_union_accounting','empty_cases_retained']:
            check(name,True)
        check('pooled_totals',len(table)==summary['cases'] and int(table.empty_primary_target.sum())==summary['empty_cases'] and sum(r['output_data_bytes'] for r in records.values())==summary['output_data_bytes'])
        check('parallel_unique_date_coverage',len(records)==len(plan['dates']) and set(records)==set(plan['dates']))
        check('identities_preserved_at_completion',sha256_file(Path(__file__))==digest and all(sha256_file(PROJECT/name)==h for name,h in plan['input_and_code_sha256'].items()))
        result={'state':'passed','checks':checks,'completed_utc':datetime.now(timezone.utc).isoformat(),
                'days':len(records),'cases':len(table),'cases_by_arm':table.groupby('arm').size().to_dict(),
                'empty_cases_by_arm':table.groupby('arm').empty_primary_target.sum().astype(int).to_dict(),
                'full_tuning_calendar':set(plan['dates'])==set(calendar.index[(calendar.phase=='tuning')&calendar.phase_eligible]),
                'summary_sha256':sha256_file(root/'summary.json'),'case_summary_sha256':sha256_file(out/'case_summary.parquet'),
                'audit_script_sha256':digest,'original_audit_script_sha256':original_digest,
                'workers':workers,'elapsed_seconds':time.monotonic()-start,'model_fit_performed':False,'scientific_closure':False,'support_distances_computed':False}
        atomic_json(out/'completion_audit.json',result)
        execution.update(state='complete_and_audited',elapsed_seconds=result['elapsed_seconds']);progress()
        if pipeline is not None:
            pipeline.update(state='complete_and_audited',stage=None,days=result['days'],cases=result['cases'],audit_sha256=sha256_file(out/'completion_audit.json'))
            atomic_json(root/'pipeline_status.json',pipeline)
        print(json.dumps(result,indent=2))
    except Exception as exc:
        execution.update(state='failed',error=str(exc));progress();raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out-dir',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--update-pipeline',action='store_true')
    a=p.parse_args();audit(a.root.resolve(),(a.out_dir or a.root).resolve(),a.workers,a.update_pipeline)
