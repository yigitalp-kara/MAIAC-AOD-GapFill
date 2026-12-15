#!/usr/bin/env python3
"""Register and prepare all eligible tuning station/fragment references."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.aeronet_tuning_cohort import RAW_COLUMNS,locations_by_year,raw_filters,prepare_measurements,references
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file


def now():return datetime.now(timezone.utc).isoformat()
def require(v,msg):
    if not v:raise ValueError(msg)
def read(path):return json.loads(path.read_text())


def make_plan(config,integration):
    d=read(config);base=PROJECT/d['calendar_design'];src=PROJECT/d['geometry_source']
    require(read(src/'plan.json')['signature']==d['geometry_signature'],'Different geometry source')
    for root in [base,src]:
        a=read(root/'completion_audit.json');require(a['state']=='passed' and all(a['checks'].values()),'Incomplete source')
    cal=pd.read_csv(base/'calendar.csv')
    dates=cal.loc[cal.phase.eq('tuning')&cal.phase_eligible,'date'].tolist()
    require(len(dates)==d['expected_dates'] and all(2017<=int(x[:4])<=2019 for x in dates),'Wrong calendar')
    if integration:dates=d['integration_dates']
    paths=[config,Path(__file__)]+[PROJECT/n for n in [d['protocol'],'src/revision/aeronet_tuning_cohort.py',
        'tests/test_aeronet_tuning_cohort.py','scripts/verify_aeronet_tuning_cohort.py','src/revision/build_daily_features.py']]
    paths += [base/n for n in ['plan.json','calendar.csv','station_locations_by_year.parquet','station_locations.parquet','spatial_masks.npz','completion_audit.json']]
    paths += [src/n for n in ['plan.json','summary.json','completion_audit.json']]
    file_hashes={str(p.resolve()):sha256_file(p) for p in paths}
    inputs={}
    for day in dates:
        folder=src/'days'/day;m=read(folder/'manifest.json')
        require(m['signature']==d['geometry_signature'] and m['phase_eligible'],'Wrong source day')
        inputs[day]={'manifest_sha256':sha256_file(folder/'manifest.json'),
            'fragment_sha256':m['output_sha256']['fragment_support.npz'],'source_complete':m['source_complete']}
    raw={}
    for year in sorted({int(x[:4]) for x in dates}):
        p=Path(d['aeronet_root'])/f'AERONET_V3_L2_AOD_{year}.parquet'
        raw[str(year)]={'path':str(p),'sha256':sha256_file(p),'size_bytes':p.stat().st_size}
    plan={**d,'dates':dates,'verification_subset':bool(integration),'source_sha256':file_hashes,
          'day_sources':inputs,'raw_sources':raw,'registered_utc':now()}
    plan['signature']=identity_hash(plan)
    return plan


def check_plan(plan,raw=True):
    require(identity_hash({k:v for k,v in plan.items() if k!='signature'})==plan['signature'],'Plan changed')
    for p,h in plan['source_sha256'].items():require(sha256_file(Path(p))==h,'Code/source changed: '+p)
    if raw:
        for r in plan['raw_sources'].values():require(sha256_file(Path(r['path']))==r['sha256'],'AERONET source changed')


def verify_folder(folder,plan):
    m=read(folder/'manifest.json');require(m['signature']==plan['signature'],'Different output plan')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed: '+str(folder/n))
    return m


def prepare_references(plan,out):
    existing=out/'measurements_manifest.json'
    if existing.exists():
        m=read(existing);require(m['signature']==plan['signature'],'Different measurement cache')
        for n,h in m['output_sha256'].items():require(sha256_file(out/n)==h,'Measurement cache changed')
        return
    base=PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:excluded=z['primary_excluded']
    loc=locations_by_year(pd.read_parquet(base/'station_locations_by_year.parquet'),
                         pd.read_parquet(base/'station_locations.parquet').drop_duplicates('site'),excluded)
    loc=loc[loc.year.isin([2017,2018,2019])].reset_index(drop=True)
    loc.to_parquet(out/'station_location_eligibility.parquet',index=False)
    (out/'measurements').mkdir(exist_ok=True);audits=[];files=['station_location_eligibility.parquet']
    for year,r in plan['raw_sources'].items():
        days=[x for x in plan['dates'] if x.startswith(year)]
        allowed=loc[loc.year.eq(int(year))&loc.eligible]
        require(len(allowed)>0,'No eligible station metadata')
        raw=pd.read_parquet(r['path'],columns=RAW_COLUMNS,filters=raw_filters(allowed,days))
        f=prepare_measurements(raw,allowed,days)
        audit=dict(year=int(year),dates=len(days),eligible_stations=allowed.site.nunique(),
                   eligible_locations=len(allowed),raw_rows=len(raw),valid_rows=int(f.reference_valid_measurement.sum()),
                   rejected=f.rejection_reason.value_counts().to_dict())
        audits.append(audit)
        for day in days:
            name='measurements/'+day+'.parquet';f[f.date.eq(day)].to_parquet(out/name,index=False);files.append(name)
        print('REFERENCES',json.dumps(audit),flush=True)
    atomic_json(existing,dict(signature=plan['signature'],years=audits,
        output_sha256={n:sha256_file(out/n) for n in files},completed_utc=now()))


def process_day(day,plan,out):
    out=Path(out);folder=out/'days'/day
    if (folder/'manifest.json').exists():return verify_folder(folder,plan)
    src=PROJECT/plan['geometry_source']/'days'/day;source=plan['day_sources'][day]
    require(sha256_file(src/'manifest.json')==source['manifest_sha256'],'Geometry manifest changed')
    require(sha256_file(src/'fragment_support.npz')==source['fragment_sha256'],'Geometry mask changed')
    loc=pd.read_parquet(out/'station_location_eligibility.parquet',filters=[('year','=',int(day[:4])),('eligible','=',True)])
    data=pd.read_parquet(out/'measurements'/f'{day}.parquet')
    with np.load(src/'fragment_support.npz',allow_pickle=False) as z:
        r,c=references(day,loc,data,z['tokens'],z,source['source_complete'],
                       plan['window_minutes'],plan['minimum_reference_measurements'])
    require(not r.duplicated(['location_id','orbit_token']).any(),'Duplicate reference identities')
    require(len(c)==len(loc) and c.geometry_fragments.sum()==len(r),'Incomplete location/day ledger')
    require(int(c.raw_measurements.sum())==len(data),'Unaccounted ground measurements')
    temp=folder.with_name('.'+day+'.partial');temp.mkdir(parents=True,exist_ok=True)
    r.to_parquet(temp/'references.parquet',index=False);c.to_parquet(temp/'coverage.parquet',index=False)
    m=dict(date=day,signature=plan['signature'],location_days=len(c),fragments=len(r),
        reference_fragments=int(r.reference_complete.sum()),
        actual_gap_n1_references=int(c.eligible_actual_gap_n1.sum()),
        actual_gap_n5_references=int(c.eligible_actual_gap_n5.sum()),
        source_complete=source['source_complete'],output_sha256={n:sha256_file(temp/n) for n in ['references.parquet','coverage.parquet']})
    atomic_json(temp/'manifest.json',m);temp.rename(folder)
    return m


def summarize(plan,out):
    manifests=[verify_folder(out/'days'/d,plan) for d in plan['dates']]
    rows=pd.concat([pd.read_parquet(out/'days'/d/'references.parquet') for d in plan['dates']],ignore_index=True)
    coverage=pd.concat([pd.read_parquet(out/'days'/d/'coverage.parquet') for d in plan['dates']],ignore_index=True)
    rows.to_parquet(out/'references.parquet',index=False);coverage.to_parquet(out/'coverage.parquet',index=False)
    groups=[]
    for label,mask in [('all_geometry',np.ones(len(rows),bool)),('observed_n1',rows.observed_n1),
                       ('actual_gap_n1',rows.actual_gap_n1),('actual_gap_n5',rows.actual_gap_n5)]:
        f=rows[mask & rows.primary_reference_eligible]
        groups.append(dict(cohort=label,fragments=len(f),dates=f.date.nunique(),stations=f.site.nunique(),
            station_days=len(f[['date','site']].drop_duplicates()),low_aod_le_0p2=int(f.aeronet_aod550.le(.2).sum()),
            high_aod_gt_0p8=int(f.aeronet_aod550.gt(.8).sum()),extreme_aod_gt_1p5=int(f.aeronet_aod550.gt(1.5).sum())))
    pd.DataFrame(groups).to_parquet(out/'cohort_counts.parquet',index=False)
    summary=dict(state='complete',signature=plan['signature'],dates=len(plan['dates']),
        stations=int(coverage.site.nunique()),location_days=len(coverage),fragments=len(rows),
        location_days_without_geometry=int(coverage.geometry_fragments.eq(0).sum()),
        location_days_without_measurements=int(coverage.raw_measurements.eq(0).sum()),
        sufficient_reference_fragments=int(rows.reference_complete.sum()),
        source_incomplete_dates=sum(not m['source_complete'] for m in manifests),cohorts=groups,
        verification_subset=plan['verification_subset'],model_predictions_computed=False,
        production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,completed_utc=now())
    atomic_json(out/'summary.json',summary)
    paths=[out/'measurements_manifest.json',out/'station_location_eligibility.parquet',out/'references.parquet',
           out/'coverage.parquet',out/'cohort_counts.parquet',out/'summary.json']
    paths += [out/'days'/d/'manifest.json' for d in plan['dates']]
    atomic_json(out/'completion_audit.json',dict(state='passed',signature=plan['signature'],
        checks={'every_registered_date':len(manifests)==len(plan['dates']),'all_daily_hashes':True,
            'all_station_location_days':True,'no_prediction_or_selection':True},
        output_sha256={str(p.relative_to(out)):sha256_file(p) for p in paths},completed_utc=now()))
    return summary


def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_tuning_cohort_v1.json')
    a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8)
    a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path)
    a.add_argument('--verify-after',action='store_true');args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            plan=read(out/'plan.json');require(plan['verification_subset']==args.integration,'Wrong run kind');check_plan(plan)
        else:
            require(not [p for p in out.iterdir() if p.name!='.lock'],'Unregistered nonempty output directory')
            plan=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Verified integration required')
                proof=read(args.integration_dir/'independent_verification.json');ip=read(args.integration_dir/'plan.json')
                require(proof['state']=='passed' and proof['signature']==ip['signature'],'Integration not verified')
                require(plan['source_sha256']==ip['source_sha256'] and plan['raw_sources']==ip['raw_sources'],'Integration source identity differs')
                for day in ip['dates']:require(plan['day_sources'][day]==ip['day_sources'][day],'Integration geometry differs')
            atomic_json(out/'plan.json',plan)
        if (out/'completion_audit.json').exists():
            audit=read(out/'completion_audit.json')
            for n,h in audit['output_sha256'].items():require(sha256_file(out/n)==h,'Completed output changed')
            m=read(out/'measurements_manifest.json')
            for n,h in m['output_sha256'].items():require(sha256_file(out/n)==h,'Completed measurements changed')
            for day in plan['dates']:verify_folder(out/'days'/day,plan)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',dates_total=len(plan['dates']),dates_completed=0,workers=args.workers,started_utc=now())
        atomic_json(out/'status.json',status)
        try:
            prepare_references(plan,out);(out/'days').mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures={pool.submit(process_day,d,plan,str(out)):d for d in plan['dates']}
                for future in as_completed(futures):
                    m=future.result();status.update(dates_completed=status['dates_completed']+1,last_day=m['date'],updated_utc=now())
                    atomic_json(out/'status.json',status)
                    if status['dates_completed']%50==0:print('PROGRESS',status['dates_completed'],flush=True)
            check_plan(plan);s=summarize(plan,out);status.update(state='complete',completed_utc=now())
            atomic_json(out/'status.json',status);print(json.dumps(s,indent=2),flush=True)
            if args.verify_after:
                fcntl.flock(lock,fcntl.LOCK_UN)
                subprocess.run([sys.executable,str(PROJECT/'scripts/verify_aeronet_tuning_cohort.py'),'--out-dir',str(out)],check=True)
                status.update(state='complete_and_independently_verified',verified_utc=now());atomic_json(out/'status.json',status)
        except Exception as exc:
            status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(out/'status.json',status);raise


if __name__=='__main__':main()
