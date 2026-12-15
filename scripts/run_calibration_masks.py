#!/usr/bin/env python3
"""Calibration-only donor matching and complete mask construction, using frozen development rules."""
import argparse,json,sys,time,os,shutil,fcntl
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision import benchmark_masks as bm
from src.revision.weather_donors import VARIABLES,WEATHER_COLUMNS,validate_weather,match_donors,standardise
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file,LAT,LON
from src.revision.tuning_masks import now,verify_record
from run_calibration_preparation import frozen_guard
R=PROJECT/'results/rebuild_2026_12_08';S=R/'calibration_preparation_v1';P=PROJECT/'config/postfreeze_validation_protocol_v1.json'
def read(p):return json.loads(Path(p).read_text())
def req(v,m):
    if not v:raise ValueError(m)
def audited(p):
    a=read(p/'completion_audit.json');s=read(p/'summary.json')
    req(a['state']=='passed' and all(a['checks'].values()) and a['summary_sha256']==sha256_file(p/'summary.json') and s['state']=='complete','Source not fully audited '+str(p))
    return a,s
def donor_stage(out,protocol):
    ca,cs=audited(S);req(ca['full_calibration_calendar'] and cs['eligible_days']==703,'Calibration source calendar changed')
    req(ca['weather_summaries_sha256']==sha256_file(S/'weather_summaries.csv'),'Weather inputs changed')
    base=PROJECT/protocol['calendar'];old=PROJECT/'results/rebuild_2026_12_06/weather_donors_development_v1'
    oa,osum=audited(old);req(sha256_file(old/'scaler.json')==osum['outputs_sha256']['scaler.json'],'Scaler changed')
    calendar=pd.read_csv(base/'calendar.csv');blocks=pd.read_parquet(base/'donor_blocks.parquet')
    settings=read(base/'plan.json')['real_mask_sequences'];weather=validate_weather(pd.read_csv(S/'weather_summaries.csv',usecols=WEATHER_COLUMNS),calendar,'calibration')
    scaler=read(old/'scaler.json');req(scaler['fit_phase']=='development','Wrong scaler phase')
    paths=[P,Path(__file__),PROJECT/'src/revision/weather_donors.py',PROJECT/'src/revision/benchmark_masks.py',base/'calendar.csv',base/'donor_blocks.parquet',base/'plan.json',old/'scaler.json',old/'summary.json',S/'weather_summaries.csv',S/'completion_audit.json']
    p=dict(phase='calibration',execution_phase='calibration',selected_weather_donors_per_block=3,source_sha256={str(x.relative_to(PROJECT)):sha256_file(x) for x in paths},frozen_model_signature=protocol['frozen_model_signature'])
    p['signature']=identity_hash(p);out.mkdir(exist_ok=True,parents=True)
    if (out/'summary.json').exists():
        q=read(out/'summary.json');req(read(out/'plan.json')==p and all(sha256_file(out/k)==v for k,v in q['outputs_sha256'].items()),'Donor completed identity changed');return q
    atomic_json(out/'plan.json',p);shutil.copyfile(old/'scaler.json',out/'scaler.json')
    score,mapping,diag=match_donors(weather,blocks,calendar,scaler,settings,phase='calibration',selected_count=3)
    req(mapping.phase.eq('calibration').all() and not mapping.duplicated(['target_date','arm','rank']).any(),'Wrong phase or duplicate donor')
    oldmap=pd.read_parquet(base/'donor_dates.parquet');orig=oldmap[oldmap.phase=='calibration']
    cols=['target_date','donor_date','rank','block_id']
    pd.testing.assert_frame_equal(mapping[mapping.arm=='calendar'][cols].sort_values(cols).reset_index(drop=True),orig[cols].sort_values(cols).reset_index(drop=True),check_dtype=False)
    for block,g in score.groupby('block_id'):
        w=g[(g.kind=='weather_candidate')&g.available].sort_values(['score','rank','donor_start']).head(3)
        chosen=g[g.selected_rank.gt(0)&g.kind.eq('weather_candidate')].sort_values('selected_rank')
        req(w.donor_start.tolist()==chosen.donor_start.tolist(),'Weather donor ranking differs')
    for k,v in [('candidate_scores',score),('donor_dates',mapping),('block_diagnostics',diag),('daily_weather_standardised',standardise(weather,scaler))]:v.to_parquet(out/(k+'.parquet'),index=False)
    s=dict(state='complete',signature=p['signature'],phase='calibration',blocks=len(diag),date_pairs_by_arm={str(k):int(v) for k,v in mapping.groupby('arm').size().items()},weather_shortfall_blocks=int(diag.shortfall.gt(0).sum()),outputs_sha256={x.name:sha256_file(x) for x in out.iterdir() if x.is_file()},calibration_values_opened=True,final_values_opened=False,completed_utc=now())
    atomic_json(out/'summary.json',s);atomic_json(out/'completion_audit.json',dict(state='passed',checks={'development_scaler_unchanged':True,'registered_phase_only':True,'calendar_donor_parity':True,'weather_rank_rechecked':True},summary_sha256=sha256_file(out/'summary.json')))
    return s
def mask_init(p):
    base=PROJECT/p['calendar_design'];source=PROJECT/p['support_source'];mapping=pd.read_parquet(PROJECT/p['donor_source']/'donor_dates.parquet')
    req(mapping.phase.eq('calibration').all(),'Noncalibration donor')
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:
        req(np.array_equal(z['lat'],LAT) and np.array_equal(z['lon'],LON),'Grid changed')
        primary=bm.pack(~z['primary_excluded'])
    circles=pd.read_parquet(base/'circle_recipes.parquet')
    bm.STATE=dict(plan=p,source=source,summary=read(source/'summary.json'),primary=primary,mapping={d:g for d,g in mapping.groupby('target_date')},circles={d:g for d,g in circles[circles.phase=='calibration'].groupby('date')})
    bm.load_daily.cache_clear()
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8);a.add_argument('--wait',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(state='waiting_for_calibration_preparation',dates_total=703,dates_completed=0,final_values_opened=False,production_model_selected=True);atomic_json(out/'status.json',status)
        try:
            protocol=read(P);frozen_guard(protocol)
            while True:
                s=read(S/'status.json') if (S/'status.json').exists() else {'state':'not_started'}
                if s['state']=='complete_and_audited':break
                req(s['state']!='failed','Upstream calibration preparation failed');req(args.wait,'Calibration preparation incomplete');time.sleep(30)
            donor=R/'calibration_weather_donors_v1';donor_stage(donor,protocol)
            base=PROJECT/protocol['calendar'];cal=pd.read_csv(base/'calendar.csv');dates=cal.loc[(cal.phase=='calibration')&cal.phase_eligible,'date'].tolist();req(len(dates)==703,'Calendar changed')
            paths=[P,Path(__file__),base/'calendar.csv',base/'circle_recipes.parquet',base/'spatial_masks.npz',S/'summary.json',S/'completion_audit.json',donor/'summary.json',donor/'completion_audit.json',donor/'donor_dates.parquet',PROJECT/'src/revision/benchmark_masks.py']
            p=dict(version='calibration_masks_v1',phase='calibration',dates=dates,calendar_design=protocol['calendar'],support_source=str(S.relative_to(PROJECT)),donor_source=str(donor.relative_to(PROJECT)),input_and_code_sha256={str(x.relative_to(PROJECT)):sha256_file(x) for x in paths},frozen_model_signature=protocol['frozen_model_signature'],scientific_closure=False)
            p['signature']=identity_hash(p)
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Resume plan differs')
            else:atomic_json(out/'plan.json',p)
            (out/'days').mkdir(exist_ok=True)
            records={d:verify_record(out/'days'/d,p) for d in dates if (out/'days'/d/'manifest.json').exists()}
            for tmp in (out/'days').glob('.*.partial'):
                q=out/'incomplete';q.mkdir(exist_ok=True);os.replace(tmp,q/(tmp.name+'_'+str(time.time_ns())))
            status.update(state='running',dates_completed=len(records),updated_utc=now());atomic_json(out/'status.json',status)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=mask_init,initargs=(p,)) as pool:
                tasks={pool.submit(bm.run_day,d,str(out)):d for d in dates if d not in records}
                for f in as_completed(tasks):
                    d=tasks[f];records[d]=f.result()
                    if len(records)%10==0 or len(records)==len(dates):status.update(dates_completed=len(records),last_day=d,updated_utc=now());atomic_json(out/'status.json',status);print('CALIBRATION MASKS',len(records),len(dates),flush=True)
            for d in dates:verify_record(out/'days'/d,p)
            for x,h in p['input_and_code_sha256'].items():req(sha256_file(PROJECT/x)==h,'Input changed '+x)
            if not (out/'summary.json').exists():
                z=dict(state='complete',signature=p['signature'],days=len(records),cases=sum(r['cases'] for r in records.values()),empty_cases=sum(r['empty_cases'] for r in records.values()),day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in dates},full_calibration_calendar=True,calibration_values_opened=True,final_values_opened=False,model_fit_performed=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',z)
                atomic_json(out/'completion_audit.json',dict(state='passed',full_calibration_calendar=True,summary_sha256=sha256_file(out/'summary.json'),checks={'all_703_dates':True,'day_hashes_verified':True,'all_fragment_masks_applied':True,'unchanged_calendar_weather':True,'no_refit_or_final_open':True}))
            status.update(state='complete_and_audited',dates_completed=len(records),updated_utc=now());atomic_json(out/'status.json',status)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
