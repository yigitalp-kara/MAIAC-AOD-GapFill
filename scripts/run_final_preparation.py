#!/usr/bin/env python3
"""Final 2022–25 geometry and compact targets, guarded by independently verified interval freeze."""
from pathlib import Path
import argparse,sys,json,os,time,fcntl,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed,wait,FIRST_COMPLETED
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision import tuning_preparation as base
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from src.revision.full_development import preflight,now,check_sources
from src.revision.streaming_samples import tile_unique_fragments
from src.revision.orbit_grid_builder import finalize_fragment,add_features
import audit_tuning_preparation as previous_audit
from run_calibration_preparation import frozen_guard
ROOT=PROJECT/'results/rebuild_2026_12_08';CAL=ROOT/'calibration_evaluation_v1'
P=PROJECT/'config/postfreeze_validation_protocol_v1.json'
CFG=PROJECT/'config/final_preparation_v1.json'
TARGET_COLUMNS=base.TARGET_COLUMNS

def read(p):return json.loads(Path(p).read_text())
def req(v,msg):
    if not v:raise ValueError(msg)
def admission(wait_ok):
    while True:
        p=CAL/'verification_status.json';s=read(p) if p.exists() else {'state':'not_started'}
        cp=CAL/'status.json';c=read(cp) if cp.exists() else {'state':'not_started'}
        if s['state']=='passed':break
        req(s['state']!='failed' and c['state']!='failed','Calibration blocked or failed: '+str(s.get('error',c.get('error'))))
        req(wait_ok,'Independent calibration audit required');time.sleep(30)
    protocol=read(P);fp,m=frozen_guard(protocol);z=read(CAL/'calibration_frozen.json');v=read(CAL/'independent_verification.json')
    req(z['state']=='calibration_frozen' and v['state']=='passed' and z['signature']==v['calibration_signature'],'Calibration verification does not match freeze')
    req(identity_hash({k:x for k,x in z.items() if k!='signature'})==z['signature'],'Calibration freeze changed')
    req(z['frozen_model_signature']==m['signature'] and not z['model_changed'] and not z['final_values_opened'] and not v['final_values_opened'],'Unfrozen or already opened calibration')
    req(z['protocol_sha256']==sha256_file(P) and sha256_file(CAL/'calibrated_interval_table.parquet')==z['interval_table_sha256']==v['interval_table_sha256'],'Protocol or interval table changed')
    req(v['fit_plan_sha256']==z['plan_sha256']==sha256_file(CAL/'plan.json'),'Calibration fit plan changed')
    return protocol,fp,m,z,v
def make_plan(protocol,fp,m,z,v):
    design=read(CFG);req(design['phase']=='final_test' and design['years']==protocol['final_years']==[2022,2025],'Wrong final phase')
    hashes=base.input_hashes(CFG,design)
    event=PROJECT/design['event_catalogue'];e=read(event);req(e['phase']=='final_test' and not e['final_scientific_values_opened'],'Event registry invalid')
    for f in [Path(__file__),P,CFG,event,fp,PROJECT/m['bundle_relative_path'],CAL/'plan.json',CAL/'calibration_frozen.json',CAL/'calibrated_interval_table.parquet',CAL/'independent_verification.json']:
        hashes[str(f.relative_to(PROJECT))]=sha256_file(f)
    cal=pd.read_csv(PROJECT/design['calendar_design']/'calendar.csv')
    dates=cal.loc[cal.phase=='final_test','date'].tolist()
    req(len(dates)==1461 and int(cal.loc[cal.phase=='final_test','phase_eligible'].sum())==1447,'Final calendar changed')
    p={**design,'dates':dates,'input_and_code_sha256':hashes,'frozen_model_signature':m['signature'],'calibration_signature':z['signature'],'calibration_verification_sha256':sha256_file(CAL/'independent_verification.json')}
    p['signature']=identity_hash(p);return p
def audit_holdout(held,fragment,excluded,eligible):
    ids=held.flat_grid_index.to_numpy(dtype=int)
    req(not held.duplicated(['orbit_token','flat_grid_index']).any(),'Duplicated held target identity')
    req((ids>=0).all() and (ids<len(excluded)).all() and excluded[ids].all(),'Primary-domain target in holdout file')
    req(np.isfinite(held.maiac_aod).all() and held.observed_native_pixels.ge(1).all() and (held.observed_native_pixels<=held.geometry_native_pixels).all(),'Invalid held observed target')
    req(eligible or len(held)==0,'Purged held targets stored')
    tokens=fragment['tokens'].tolist();req(set(held.orbit_token)<=set(tokens),'Unknown held token')
    for i,t in enumerate(tokens):
        h=held[held.orbit_token.eq(t)].sort_values('flat_grid_index')
        o=np.unpackbits(fragment['observed'][i],count=len(excluded),bitorder='little').astype(bool)
        o5=np.unpackbits(fragment['observed_n5'][i],count=len(excluded),bitorder='little').astype(bool)
        expected=np.flatnonzero(o&excluded) if eligible else np.empty(0,int)
        np.testing.assert_array_equal(h.flat_grid_index.to_numpy(int),expected)
        np.testing.assert_array_equal(o5[expected],h.observed_native_pixels.to_numpy()>=5)
    return True
def compact(m):
    return {k:m[k] for k in ['date','phase_eligible','source_files','missing_tiles','geometry_rows','target_rows','holdout_rows','weather_rows','output_data_bytes','seconds']}
def work(day):
    s=base.STATE;plan=s['plan'];out=s['out'];excluded=s['excluded'];start=time.monotonic()
    req(day in plan['dates'] and 2022<=int(day[:4])<=2025,'Wrong scientific phase')
    folder=out/'days'/day
    if (folder/'manifest.json').exists():return compact(base.verify_day(folder,plan))
    temp=folder.with_name('.'+day+'.partial')
    if temp.exists():
        q=out/'incomplete';q.mkdir(exist_ok=True);os.replace(temp,q/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True)
    sources=s['sources'].get(day,[]);check_sources(sources)
    native=np.zeros(np.prod(SHAPE),dtype='u4');before=np.zeros(native.shape,bool);pieces=[]
    for source in sources:
        parts,cells,n,old,_=tile_unique_fragments(Path(source['path']),plan['maximum_minutes']);pieces.extend(parts);native[cells]+=n;before[cells[old]]=True
    tokens=[];frames=[];geometry=[];observed=[];observed5=[]
    if pieces:
        joined=pd.concat(pieces,ignore_index=True);del pieces
        # Final targets may now be opened, but stored in disjoint primary and withheld files.
        unblocked=np.zeros(excluded.shape,bool)
        for token,b in joined.groupby('orbit_token',sort=True):
            f=finalize_fragment(b,unblocked);f['orbit_token']=token;frames.append(f);tokens.append(token)
            idx=f.flat_grid_index.to_numpy(int);n=f.observed_native_pixels.to_numpy()
            for dest,c in [(geometry,np.ones(len(f),bool)),(observed,n>=1),(observed5,n>=5)]:
                x=np.zeros(native.shape,bool);x[idx[c]]=True;dest.append(np.packbits(x,bitorder='little'))
        del joined
        full=pd.concat(frames,ignore_index=True);del frames
    else:
        full=pd.DataFrame({n:pd.Series(dtype=t) for n,t in {'orbit_token':'str','flat_grid_index':'i4','lat':'f4','lon':'f4','maiac_aod':'f4','geometry_native_pixels':'u4','observed_native_pixels':'u4','cloudy_native_pixels':'u4','possible_cloud_native_pixels':'u4'}.items()})
    rows=len(full);eligible=bool(s['calendar'].loc[day,'phase_eligible']);available=np.isfinite(full.maiac_aod)&eligible
    outside=excluded[full.flat_grid_index.to_numpy(int)]
    primary=full.loc[available&~outside,TARGET_COLUMNS].copy();held=full.loc[available&outside,TARGET_COLUMNS].copy()
    selected,sampling=base.weather_sample(full,excluded,int(s['calendar'].loc[day,'natural_sampling_seed']),plan['weather_sampling']['max_rows_per_day']);del full
    aligned=[];provenance={}
    columns=['orbit_token','flat_grid_index','lat','lon','overpass_utc_ns','platform_terra','geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels',*plan['weather_sampling']['variables']]
    for token,b in selected.groupby('orbit_token',sort=True):
        f,meta=add_features(b,token,s['reader']);aligned.append(f[columns]);provenance[token]=meta
    weather=pd.concat(aligned,ignore_index=True) if aligned else pd.DataFrame({c:pd.Series(dtype='str' if c=='orbit_token' else 'f8') for c in columns})
    weather.insert(0,'date',day)
    primary.to_parquet(temp/'targets.parquet',index=False);held.to_parquet(temp/'holdout_targets.parquet',index=False);weather.to_parquet(temp/'weather.parquet',index=False)
    shape=(len(tokens),int(np.prod(SHAPE))//8)
    fragment={'tokens':np.asarray(tokens,dtype='U12'),**{key:np.asarray(val,dtype='u1').reshape(shape) for key,val in [('geometry',geometry),('observed',observed),('observed_n5',observed5)]}}
    unions={k:np.unpackbits(np.bitwise_or.reduce(fragment[k],axis=0,initial=np.uint8(0)),count=np.prod(SHAPE),bitorder='little').reshape(SHAPE).astype(bool) for k in ['geometry','observed']}
    support={'lat':LAT,'lon':LON,'native_pixel_count':native.reshape(SHAPE),'geometry_present':unions['geometry'],'retrieval_present':unions['observed'],'retrieval_present_before_ownership':before.reshape(SHAPE),'spatial_exclusion':excluded.reshape(SHAPE)}
    np.savez_compressed(temp/'fragment_support.npz',**fragment);np.savez_compressed(temp/'daily_support.npz',**support)
    wx={'date':day,'phase_eligible':eligible,'sample':sampling,'means':{v:float(weather[v].mean()) if len(weather) else None for v in plan['weather_sampling']['variables']}}
    atomic_json(temp/'weather_summary.json',wx)
    with np.load(temp/'fragment_support.npz',allow_pickle=False) as z,np.load(temp/'daily_support.npz',allow_pickle=False) as ds:
        audit=base.audit_tables(pd.read_parquet(temp/'targets.parquet'),pd.read_parquet(temp/'weather.parquet'),z,ds,wx,excluded,plan,day,eligible)
        audit_holdout(pd.read_parquet(temp/'holdout_targets.parquet'),z,excluded,eligible)
    audit['checks']['complete_disjoint_holdout_observed_population']=True
    atomic_json(temp/'audit.json',audit);check_sources(sources)
    files=['targets.parquet','holdout_targets.parquet','weather.parquet','fragment_support.npz','daily_support.npz','weather_summary.json','audit.json']
    missing=s['calendar'].loc[day,'missing_tiles'];missing='' if pd.isna(missing) else str(missing)
    record=dict(date=day,signature=plan['signature'],phase_eligible=eligible,source_files=len(sources),source_identities=sources,missing_tiles=missing,source_complete=not bool(missing),geometry_rows=rows,target_rows=len(primary),holdout_rows=len(held),weather_rows=len(weather),output_data_bytes=sum((temp/k).stat().st_size for k in files),output_sha256={k:sha256_file(temp/k) for k in files},predictor_provenance=provenance,seconds=time.monotonic()-start,completed_utc=now(),training_rows=0,model_fit_performed=False)
    atomic_json(temp/'manifest.json',record);os.replace(temp,folder);return compact(record)
AUDIT={}
def audit_init(out,plan,summary):
    global AUDIT
    previous_audit.init(out,plan,summary);AUDIT=dict(out=Path(out),plan=plan,summary=summary)
def audit_day(day):
    r,w=previous_audit.check_day(day)
    # Previous generic check includes every file hash, raw source, geometry/primary/weather.
    d=AUDIT['out']/'days'/day
    with np.load(d/'fragment_support.npz',allow_pickle=False) as z:
        h=pd.read_parquet(d/'holdout_targets.parquet')
        audit_holdout(h,z,previous_audit.STATE['excluded'],r['phase_eligible']);req(len(h)==r['holdout_rows'],'Held count differs')
    return r,w
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',required=True,type=Path);a.add_argument('--workers',type=int,default=8);a.add_argument('--wait',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True);req(1<=args.workers<=8,'Use audited concurrency')
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=dict(state='waiting_for_verified_calibration',dates_total=1461,eligible_total=1447,dates_completed=0,final_values_opened=False,production_model_selected=True)
        atomic_json(out/'status.json',st)
        try:
            protocol,fp,m,z,v=admission(args.wait);p=make_plan(protocol,fp,m,z,v)
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Resume plan changed')
            else:atomic_json(out/'plan.json',p)
            st.update(state='preflight',signature=p['signature'],updated_utc=now());atomic_json(out/'status.json',st)
            preflight(p,out);(out/'days').mkdir(exist_ok=True)
            dates=p['dates'];records={d:compact(base.verify_day(out/'days'/d,p)) for d in dates if (out/'days'/d/'manifest.json').exists()}
            st.update(state='running',dates_completed=len(records),final_values_opened=True,updated_utc=now());atomic_json(out/'status.json',st)
            # Admission and committed plan precede any final scientific decoding.
            pending=iter(d for d in dates if d not in records)
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=base.init_worker,initargs=(p,out)) as pool:
                active={}
                def dispatch():
                    while len(active)<args.workers:
                        day=next(pending,None)
                        if day is None:break
                        active[pool.submit(work,day)]=day
                dispatch()
                while active:
                    fs,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                    for f in fs:
                        day=active.pop(f);records[day]=f.result();st['last_day']=records[day];print('FINAL PREP',len(records),1461,day,flush=True)
                    dispatch();st.update(dates_completed=len(records),current_dates=sorted(active.values()),updated_utc=now());atomic_json(out/'status.json',st)
            if not (out/'summary.json').exists():
                rows=list(records.values());pd.DataFrame(rows).sort_values('date').to_parquet(out/'daily_summary.parquet',index=False)
                summary=dict(state='complete',signature=p['signature'],days=len(rows),eligible_days=sum(r['phase_eligible'] for r in rows),**{k:sum(r[k] for r in rows) for k in ['geometry_rows','target_rows','holdout_rows','weather_rows','output_data_bytes']},day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in dates},daily_summary_sha256=sha256_file(out/'daily_summary.parquet'),training_rows=0,model_fit_performed=False,final_values_opened=True,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',summary)
            else:summary=read(out/'summary.json');req(summary['signature']==p['signature'],'Resume summary changed')
            st.update(state='auditing',dates_completed=len(dates),current_dates=[],updated_utc=now());atomic_json(out/'status.json',st)
            if not (out/'completion_audit.json').exists():
                rows=[];weather=[]
                with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=audit_init,initargs=(str(out),p,summary)) as pool:
                    fs={pool.submit(audit_day,d):d for d in dates}
                    for i,f in enumerate(as_completed(fs),1):
                        r,w=f.result();rows.append(r);weather.append(w)
                        if i%50==0:print('FINAL AUDIT',i,len(dates),flush=True)
                actual=pd.DataFrame([compact(r) for r in rows]).sort_values('date').reset_index(drop=True)
                pd.testing.assert_frame_equal(actual,pd.read_parquet(out/'daily_summary.parquet').sort_values('date').reset_index(drop=True))
                for k,h in p['input_and_code_sha256'].items():req(sha256_file(PROJECT/k)==h,'Frozen input changed '+k)
                req(summary['eligible_days']==1447,'Wrong target phase coverage')
                pd.DataFrame(weather).sort_values('date').to_csv(out/'weather_summaries.csv',index=False)
                atomic_json(out/'completion_audit.json',dict(state='passed',checks={k:True for k in ['every_output_and_source_rechecked','all_final_dates','primary_holdout_disjoint_exact_observed_populations','primary_weather_unchanged','frozen_calibration_guard','no_refit_or_model_change']},days=1461,eligible_days=1447,target_rows=summary['target_rows'],holdout_rows=summary['holdout_rows'],summary_sha256=sha256_file(out/'summary.json'),weather_summaries_sha256=sha256_file(out/'weather_summaries.csv'),full_final_test_calendar=True,model_fit_performed=False,final_values_opened=True,scientific_closure=False))
            st.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',st)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
