#!/usr/bin/env python3
"""After frozen tuning choice, run unchanged audited compact-input preparation on calibration only."""
import argparse,os,sys,fcntl,json,multiprocessing,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED,as_completed
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision import tuning_preparation as base
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.full_development import preflight,now
import audit_tuning_preparation as audit
def read(p):return json.loads(Path(p).read_text())
def require(v,msg):
    if not v:raise ValueError(msg)
def frozen_guard(protocol):
    file=PROJECT/protocol['frozen_model'];m=read(file);s=read(file.parent/'status.json')
    require(m['state']=='frozen_tuning_choice' and s['state']=='frozen_tuning_choice' and m['production_model_selected'] and not m['calibration_or_final_values_opened'],'Model not frozen in tuning-only selection')
    require(identity_hash({k:v for k,v in m.items() if k!='signature'})==m['signature']==protocol['frozen_model_signature'],'Frozen model differs')
    require(sha256_file(PROJECT/m['bundle_relative_path'])==m['bundle_sha256'],'Forest changed')
    for n,h in m['sources_sha256'].items():require(sha256_file(PROJECT/n)==h,'Selection evidence changed '+n)
    return file,m
def config_plan():
    path=PROJECT/'config/calibration_preparation_v1.json';design=read(path);prpath=PROJECT/design['validation_protocol'];protocol=read(prpath)
    f,m=frozen_guard(protocol);require(design['phase']=='calibration' and design['years']==protocol['calibration_years']==[2020,2021],'Only calibration permitted')
    h=base.input_hashes(path,design)
    for p in [Path(__file__),prpath,f,f.parent/'status.json',PROJECT/m['bundle_relative_path'],PROJECT/'scripts/audit_tuning_preparation.py']:
        h[str(p.relative_to(PROJECT))]=sha256_file(p)
    cal=pd.read_csv(PROJECT/design['calendar_design']/'calendar.csv')
    dates=cal.loc[cal.phase=='calibration','date'].tolist()
    require(len(dates)==731 and int(cal.loc[cal.phase=='calibration','phase_eligible'].sum())==703,'Calibration calendar changed')
    plan={**design,'dates':dates,'input_and_code_sha256':h,'frozen_model_signature':m['signature'],'final_values_opened':False}
    plan['signature']=identity_hash(plan);return plan
def do_audit(out,plan,summary,workers):
    # Re-use exact pre-existing audited daily reader and table checks, but enforce calibration phase explicitly.
    require(len(plan['dates'])==731 and summary['eligible_days']==703 and summary['training_rows']==0,'Calibration scope changed')
    rows=[];weather=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=audit.init,initargs=(str(out),plan,summary),mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(audit.check_day,d):d for d in plan['dates']}
        for i,f in enumerate(as_completed(jobs),1):
            r,w=f.result();rows.append(r);weather.append(w)
            if i%50==0:print('AUDITED',i,len(jobs),flush=True)
    daily=pd.read_parquet(out/'daily_summary.parquet').sort_values('date').reset_index(drop=True)
    actual=pd.DataFrame([{k:r[k] for k in daily.columns} for r in rows]).sort_values('date').reset_index(drop=True)
    pd.testing.assert_frame_equal(daily,actual)
    require(all(sum(r[k] for r in rows)==summary[k] for k in ['geometry_rows','target_rows','weather_rows','output_data_bytes']),'Aggregate counts differ')
    for n,h in plan['input_and_code_sha256'].items():require(sha256_file(PROJECT/n)==h,'Frozen input or code changed '+n)
    pd.DataFrame(weather).sort_values('date').to_csv(out/'weather_summaries.csv',index=False)
    atomic_json(out/'completion_audit.json',dict(state='passed',checks={x:True for x in ['every_output_and_source_rechecked','calibration_only','frozen_model_preserved','purge_and_geographic_exclusions','native_count_geometry_target_identity','target_independent_weather_summary','pooled_counts','no_final_data_or_fit']},days=len(rows),eligible_days=703,target_rows=summary['target_rows'],output_data_bytes=summary['output_data_bytes'],summary_sha256=sha256_file(out/'summary.json'),weather_summaries_sha256=sha256_file(out/'weather_summaries.csv'),full_calibration_calendar=True,model_fit_performed=False,final_values_opened=False,scientific_closure=False,completed_utc=now()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();out=a.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    require(1<=a.workers<=8,'Use audited worker concurrency')
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=config_plan()
        if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Resume requires identical frozen plan and code')
        else:atomic_json(out/'plan.json',plan)
        dates=plan['dates'];status=dict(state='preflight',signature=plan['signature'],phase='calibration',dates_total=len(dates),eligible_total=703,dates_completed=0,workers=a.workers,started_utc=now(),model_fit_performed=False,calibration_values_opened=False,final_values_opened=False,production_model_selected=True)
        atomic_json(out/'status.json',status)
        try:
            preflight(plan,out);(out/'days').mkdir(exist_ok=True)
            rows=[base.compact(base.verify_day(out/'days'/d,plan)) for d in dates if (out/'days'/d/'manifest.json').exists()]
            done={r['date'] for r in rows}
            # The phase guard is committed before opening any science arrays.
            status.update(state='running',dates_completed=len(done),calibration_values_opened=True,updated_utc=now());atomic_json(out/'status.json',status)
            if len(done)!=len(dates):
                pending=iter(d for d in dates if d not in done)
                with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=base.init_worker,initargs=(plan,out)) as worker:
                    active={}
                    def dispatch():
                        while len(active)<a.workers:
                            d=next(pending,None)
                            if d is None:break
                            active[worker.submit(base.build_day,d)]=d
                    dispatch()
                    while active:
                        finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                        for f in finished:
                            d=active.pop(f);r=f.result();rows.append(r)
                            print('CALIBRATION PREP',len(rows),len(dates),d,r['target_rows'],flush=True)
                        dispatch();status.update(dates_completed=len(rows),current_dates=sorted(active.values()),updated_utc=now())
                        if rows:status['last_day']=rows[-1]
                        atomic_json(out/'status.json',status)
            if not (out/'summary.json').exists():
                pd.DataFrame(rows).sort_values('date').to_parquet(out/'daily_summary.parquet',index=False)
                summary=dict(state='complete',signature=plan['signature'],days=len(rows),eligible_days=sum(r['phase_eligible'] for r in rows),**{k:sum(r[k] for r in rows) for k in ['geometry_rows','target_rows','weather_rows','output_data_bytes']},day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in dates},daily_summary_sha256=sha256_file(out/'daily_summary.parquet'),training_rows=0,model_fit_performed=False,calibration_values_opened=True,final_values_opened=False,scientific_closure=False,completed_utc=now())
                atomic_json(out/'summary.json',summary)
            else:summary=read(out/'summary.json');require(summary['signature']==plan['signature'] and summary['day_manifest_sha256']=={d:sha256_file(out/'days'/d/'manifest.json') for d in dates},'Resume summary differs')
            status.update(state='auditing',dates_completed=len(dates),current_dates=[],updated_utc=now());atomic_json(out/'status.json',status)
            if not (out/'completion_audit.json').exists():do_audit(out,plan,summary,a.workers)
            cert=read(out/'completion_audit.json');require(cert['state']=='passed' and cert['summary_sha256']==sha256_file(out/'summary.json'),'Audit missing or changed')
            status.update(state='complete_and_audited',updated_utc=now(),audit_sha256=sha256_file(out/'completion_audit.json'));atomic_json(out/'status.json',status)
        except Exception as e:
            status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
