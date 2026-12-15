#!/usr/bin/env python3
"""Recheck every compact tuning output, source identity and exclusion."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, identity_hash, sha256_file
from src.revision.full_development import now
from src.revision.tuning_preparation import verify_day, audit_tables

STATE={}


def init(root,plan,summary):
    global STATE
    base=PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:excluded=z['primary_excluded'].ravel().copy()
    source=pd.read_parquet(base/'source_files.parquet');source=source[source.date.isin(plan['dates'])]
    lookup={d:b[['path','tile','size','mtime_ns','processing','source_root']].sort_values('path').to_dict('records') for d,b in source.groupby('date')}
    STATE={'root':Path(root),'plan':plan,'summary':summary,'excluded':excluded,'calendar':pd.read_csv(base/'calendar.csv').set_index('date'),'sources':lookup}


def check_day(day):
    s=STATE;plan=s['plan'];folder=s['root']/'days'/day
    r=verify_day(folder,plan,s['summary']['day_manifest_sha256'][day]);expected=s['calendar'].loc[day]
    assert r['date']==day and r['phase_eligible']==bool(expected.phase_eligible)
    assert r['source_identities']==s['sources'].get(day,[]) and r['source_files']==int(expected.raw_files)
    missing='' if pd.isna(expected.missing_tiles) else str(expected.missing_tiles)
    assert r['missing_tiles']==missing and r['source_complete']==(not bool(missing))
    targets=pd.read_parquet(folder/'targets.parquet');weather=pd.read_parquet(folder/'weather.parquet');wx=json.loads((folder/'weather_summary.json').read_text())
    with np.load(folder/'fragment_support.npz',allow_pickle=False) as z,np.load(folder/'daily_support.npz',allow_pickle=False) as ds:
        a=audit_tables(targets,weather,z,ds,wx,s['excluded'],plan,day,r['phase_eligible'])
        assert all(a['checks'].values())
        geom_count=int(np.unpackbits(z['geometry'],axis=1,bitorder='little').sum())
        assert geom_count==r['geometry_rows']
    assert r['target_rows']==len(targets) and r['weather_rows']==len(weather) and r['training_rows']==0 and not r['model_fit_performed']
    assert r['output_data_bytes']==sum((folder/n).stat().st_size for n in r['output_sha256'])
    if plan.get('verification_only'):
        old=PROJECT/plan['development_reference'];summary=json.loads((old/'summary.json').read_text());reference=old/'days'/day
        assert sha256_file(reference/'manifest.json')==summary['day_manifest_sha256'][day]
        rec=json.loads((reference/'manifest.json').read_text())
        for name in ['daily_support.npz','fragment_support.npz','samples.parquet','weather.parquet']:
            assert sha256_file(reference/name)==rec['output_sha256'][name]
        for name in ['daily_support.npz','fragment_support.npz']:
            with np.load(reference/name,allow_pickle=False) as oldz,np.load(folder/name,allow_pickle=False) as newz:
                assert all(np.array_equal(oldz[k],newz[k]) for k in oldz.files)
        samples=pd.read_parquet(reference/'samples.parquet',columns=list(targets.columns))
        joined=samples.merge(targets,on=['orbit_token','flat_grid_index'],suffixes=('_old','_new'),validate='one_to_one')
        assert len(joined)==len(samples)
        for key in targets.columns[2:]:assert np.array_equal(joined[key+'_old'],joined[key+'_new'])
        previous=pd.read_parquet(reference/'weather.parquet',columns=list(weather.columns))
        pd.testing.assert_frame_equal(weather.reset_index(drop=True),previous.reset_index(drop=True))
    return r,{'date':day,'phase_eligible':r['phase_eligible'],'N':wx['sample']['N'],'n':wx['sample']['n'],**wx['means']}


def main(root,workers):
    if not 1<=workers<=8:raise ValueError('Use 1 to 8 workers')
    if (root/'completion_audit.json').exists():raise FileExistsError('Completion audit already present')
    plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text());summary=json.loads((root/'summary.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('matching_complete_identity',status['state']==summary['state']=='complete' and status['signature']==summary['signature']==plan['signature'])
    check('plan_signature',identity_hash({k:v for k,v in plan.items() if k!='signature'})==plan['signature'])
    check('input_code_identity',all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()))
    check('full_requested_date_coverage',set(plan['dates'])==set(status['completed_dates'])==set(summary['day_manifest_sha256']))
    check('daily_summary_identity',sha256_file(root/'daily_summary.parquet')==summary['daily_summary_sha256'])
    calendar=pd.read_csv(PROJECT/plan['calendar_design']/'calendar.csv').set_index('date')
    check('registered_phase_only',calendar.loc[plan['dates'],'phase'].eq(plan['phase']).all() and (plan['phase']=='tuning' or plan.get('verification_only',False)))
    check('no_fit_calibration_final_or_closure',summary['training_rows']==0 and not status['model_fit_performed'] and not status['calibration_or_final_values_opened'] and not summary['scientific_closure'])
    rows=[];weather=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(str(root),plan,summary)) as pool:
        pending={pool.submit(check_day,d):d for d in plan['dates']}
        for future in as_completed(pending):
            r,w=future.result();rows.append(r);weather.append(w)
            if len(rows)%50==0:print(f'AUDITED {len(rows)}/{len(plan["dates"])} tuning dates',flush=True)
    for name in ['every_output_and_source_rechecked','source_shortages_and_purges_preserved','compact_target_population_complete','native_support_hierarchy_and_exclusions','weather_target_independent_population','nominal_time_grid_and_summary_consistency']:
        check(name,True)
    if plan.get('verification_only'):check('development_native_masks_samples_weather_exactly_equal',True)
    check('pooled_counts',len(rows)==summary['days'] and sum(r['phase_eligible'] for r in rows)==summary['eligible_days'] and all(sum(r[k] for r in rows)==summary[k] for k in ['geometry_rows','target_rows','weather_rows','output_data_bytes']))
    daily=pd.read_parquet(root/'daily_summary.parquet').sort_values('date').reset_index(drop=True)
    actual=pd.DataFrame([{k:r[k] for k in daily.columns} for r in rows]).sort_values('date').reset_index(drop=True)
    pd.testing.assert_frame_equal(daily,actual)
    check('original_protocol_preserved',sha256_file(PROJECT/'config/revision_protocol.json')=='a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    check('identities_preserved_at_completion',all(sha256_file(PROJECT/n)==h for n,h in plan['input_and_code_sha256'].items()))
    pd.DataFrame(weather).sort_values('date').to_csv(root/'weather_summaries.csv',index=False)
    result={'state':'passed','checks':checks,'days':summary['days'],'eligible_days':summary['eligible_days'],'target_rows':summary['target_rows'],'output_data_bytes':summary['output_data_bytes'],'summary_sha256':sha256_file(root/'summary.json'),'weather_summaries_sha256':sha256_file(root/'weather_summaries.csv'),'full_tuning_calendar':plan['phase']=='tuning' and set(plan['dates'])==set(calendar.index[calendar.phase=='tuning']),'completed_utc':now(),'model_fit_performed':False,'scientific_closure':False}
    atomic_json(root/'completion_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.root.resolve(),a.workers)
