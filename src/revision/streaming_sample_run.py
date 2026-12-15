"""Prepare development natural samples without full-domain predictor tables."""
from __future__ import annotations
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import fcntl
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from .orbit_grid_builder import finalize_fragment,add_features,verify_catalog
from .pass_geometry_audit import require
from .streaming_samples import tile_unique_fragments,reservoirs
from .subdaily import SubdailyReader,load_sources

PROJECT=Path(__file__).resolve().parents[2]
_context=None


def init_worker(plan,out):
    global _context
    root=PROJECT/plan['calendar_design']
    with np.load(root/'spatial_masks.npz',allow_pickle=False) as z:
        exclusions={name:z['primary_excluded' if name=='primary' else name+'_excluded'].ravel().copy() for name in plan['pools']}
    calendar=pd.read_csv(root/'calendar.csv').set_index('date')
    sources=load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json',PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
    reader=SubdailyReader(sources,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={int(x[:4]) for x in plan['dates']},cache_fields=384)
    atexit.register(reader.close);_context=(plan,out,exclusions,calendar,reader)


def build_day(day):
    plan,out,excluded,calendar,reader=_context;start=time.monotonic()
    require(calendar.loc[day,'phase']=='development' and calendar.loc[day,'phase_eligible'],'Non-development or purged sample date')
    files,identities=verify_catalog(day,PROJECT/plan['source_catalog']);pieces=[]
    native=np.zeros(np.prod(SHAPE),dtype='u4');observed_before=np.zeros(native.shape,bool)
    totals={k:0 for k in ['native_geometry_before','native_geometry_after','native_observed_before','native_observed_after']}
    for path in files:
        parts,cells,n,old_observed,counts=tile_unique_fragments(path,plan['maximum_minutes'])
        pieces.extend(parts);native[cells]+=n;observed_before[cells[old_observed]]=True
        for k,v in counts.items():totals[k]+=v
    old=PROJECT/plan['geometry_audit']/'days'/f'{day}.json'
    require(sha256_file(old)==plan['geometry_records_sha256'][day],'Geometry audit record changed')
    geometry_record=json.loads(old.read_text())['thresholds'][str(plan['maximum_minutes'])]
    require(totals['native_geometry_before']==geometry_record['before_native_occurrences'] and totals['native_geometry_after']==geometry_record['after_native_occurrences'],'Geometry ownership differs from completed audit')
    require(totals['native_observed_after']<=totals['native_observed_before'],'Observed native mass increased after subsetting')
    merged=pd.concat(pieces,ignore_index=True);del pieces
    frames=[];geometry=np.zeros(native.shape,bool);observed=np.zeros(native.shape,bool)
    for token,b in merged.groupby('orbit_token',sort=True):
        frame=finalize_fragment(b,excluded['primary']);frame['orbit_token']=token;frames.append(frame)
        ids=frame.flat_grid_index.to_numpy();geometry[ids]=True;observed[ids[frame.observed_native_pixels.to_numpy()>0]]=True
    del merged
    frame=pd.concat(frames,ignore_index=True);del frames
    total_rows=len(frame);sample,population=reservoirs(frame,excluded,int(calendar.loc[day,'natural_sampling_seed']),plan['reservoir_cap'],plan['minimum_native_pixels']);del frame
    completed=[];provenance={}
    for token,block in sample.groupby('orbit_token',sort=True):
        aligned,record=add_features(block,token,reader);completed.append(aligned);provenance[token]=record
    if not completed:raise ValueError('No eligible sample; preserve and investigate the empty day before extending this development runner')
    result=pd.concat(completed,ignore_index=True);result.insert(0,'date',day)
    require(result.maiac_aod.notna().all() and (result.training_eligible==1).all(),'Invalid sample target')
    folder=out/'days'/day;folder.mkdir(parents=True,exist_ok=False)
    result.to_parquet(folder/'samples.parquet',index=False)
    np.savez_compressed(folder/'daily_support.npz',lat=LAT,lon=LON,native_pixel_count=native.reshape(SHAPE),
        geometry_present=geometry.reshape(SHAPE),retrieval_present=observed.reshape(SHAPE),
        retrieval_present_before_ownership=observed_before.reshape(SHAPE),spatial_exclusion=excluded['primary'].reshape(SHAPE))
    verify_catalog(day,PROJECT/plan['source_catalog'])
    eligible=~excluded['primary'];removed_cells=observed_before&~observed
    require(not (observed&~observed_before).any(),'Observed support added by subsetting')
    record={'date':day,'signature':plan['signature'],'geometry_rows_processed':total_rows,'saved_sample_rows':len(result),
            'populations':population,'native_counts':totals,'observed_cell_days_lost_after_ownership':int((removed_cells&eligible).sum()),
            'observed_cell_days_before_ownership':int((observed_before&eligible).sum()),
            'source_identities':identities,'predictor_provenance':provenance,
            'output_sha256':{n:sha256_file(folder/n) for n in ['samples.parquet','daily_support.npz']},
            'seconds':time.monotonic()-start,'model_fit_performed':False,'scientific_closure':False}
    atomic_json(folder/'manifest.json',record)
    return {k:record[k] for k in ['date','geometry_rows_processed','saved_sample_rows','populations','native_counts','observed_cell_days_lost_after_ownership','observed_cell_days_before_ownership','seconds']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,default=PROJECT/'config/streaming_natural_development_v1.json')
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--only-dates',nargs='+');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    d=json.loads(a.design.read_text());dates=sorted(a.only_dates or d['dates'])
    require(dates and len(set(dates))==len(dates) and set(dates)<=set(d['dates']),'Invalid dates');require(0<a.workers<=8,'Invalid workers')
    require(all(2003<=int(x[:4])<=2016 for x in d['dates']),'Development-only runner')
    base=PROJECT/d['calendar_design'];geo=PROJECT/d['geometry_audit']
    for root in [base,geo]:
        audit=json.loads((root/'completion_audit.json').read_text())
        require(audit['state']=='passed' and all(audit['checks'].values()),'Completed input audits required')
        require(sha256_file(root/'summary.json')==audit.get('summary_sha256',audit.get('source_summary_sha256')),'Audited summary changed')
    planning=json.loads((base/'plan.json').read_text())
    require(d['reservoir_cap']==planning['sampling']['natural_daily_reservoir_max'],'Reservoir differs from calendar plan')
    code=['src/revision/streaming_samples.py','src/revision/streaming_sample_run.py','src/revision/geometry_unique.py',
          'src/revision/geometry_clock.py','src/revision/orbit_grid_builder.py','src/revision/native_collocation.py',
          'src/revision/time_alignment_experiment.py','src/revision/subdaily.py','src/revision/build_daily_features.py',
          'src/features/feature_engineering.py','src/models/model_registry.py','src/revision/pass_geometry_audit.py',
          str(a.design.resolve().relative_to(PROJECT))]
    plan={**d,'dates':dates,'source_sha256':{n:sha256_file(PROJECT/n) for n in code},
          'input_sha256':{str(x.relative_to(PROJECT)):sha256_file(x) for x in [base/'plan.json',base/'calendar.csv',base/'spatial_masks.npz',base/'completion_audit.json',geo/'completion_audit.json',PROJECT/'config/subdaily_download_plan_by_utc_v1.json',PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json']},
          'geometry_records_sha256':{day:sha256_file(geo/'days'/f'{day}.json') for day in dates},
          'nested_stage_caps_per_day':planning['sampling']['nested_stage_caps_per_day']}
    plan['signature']=identity_hash(plan);out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);require(not (out/'plan.json').exists(),'Use fresh output directory')
        atomic_json(out/'plan.json',plan);(out/'days').mkdir()
        status={'state':'running','signature':plan['signature'],'completed_dates':[],'total_dates':len(dates),'workers':a.workers,
                'started_utc':datetime.now(timezone.utc).isoformat(),'model_fit_performed':False,'final_test_values_opened':False,'scientific_closure':False}
        atomic_json(out/'status.json',status);pool=None
        try:
            pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,initargs=(plan,out))
            futures=[pool.submit(build_day,day) for day in dates];rows=[]
            for future in as_completed(futures):
                r=future.result();rows.append(r);status['completed_dates']=sorted(x['date'] for x in rows)
                status.update(updated_utc=datetime.now(timezone.utc).isoformat(),last_day={k:r[k] for k in ['date','geometry_rows_processed','saved_sample_rows','seconds']})
                atomic_json(out/'status.json',status);print(f"COMPLETE {r['date']} ({len(rows)}/{len(dates)}): {r['saved_sample_rows']} sampled rows",flush=True)
            require(all(sha256_file(PROJECT/n)==h for n,h in {**plan['source_sha256'],**plan['input_sha256']}.items()),'Inputs changed during run')
            report={'state':'complete','signature':plan['signature'],'days':len(rows),
                    **{k:sum(r[k] for r in rows) for k in ['geometry_rows_processed','saved_sample_rows','observed_cell_days_lost_after_ownership','observed_cell_days_before_ownership']},
                    'native_counts':{k:sum(r['native_counts'][k] for r in rows) for k in rows[0]['native_counts']},
                    'day_manifests_sha256':{r['date']:sha256_file(out/'days'/r['date']/'manifest.json') for r in rows},
                    'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'summary.json',report);status['state']='complete'
        except Exception as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}');atomic_json(out/'status.json',status);raise
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)
            status['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',status)


if __name__=='__main__':main()
