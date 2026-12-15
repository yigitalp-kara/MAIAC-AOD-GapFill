"""Resumable full-development sample/geometry preparation; no model fitting."""
from __future__ import annotations
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd
from .build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from .full_sampling import select_samples,quotas
from .geometry_unique import geometry_unique
from .orbit_grid_builder import finalize_fragment,add_features
from .pass_geometry_audit import require
from .streaming_samples import tile_unique_fragments
from .subdaily import SubdailyReader,load_sources
from src.models.model_registry import get_feature_lists

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from scripts.inventory_orbit_times import inventory_year
_context=None


def now():return datetime.now(timezone.utc).isoformat()


def check_sources(rows):
    for r in rows:
        stat=Path(r['path']).stat()
        require(stat.st_size==r['size'] and stat.st_mtime_ns==r['mtime_ns'],f"Raw source identity changed: {r['path']}")


def preflight(design,out):
    base=PROJECT/design['calendar_design'];p=json.loads((base/'plan.json').read_text())
    source_audit=PROJECT/p['source_header_audit'];source_plan=json.loads((source_audit/'summary.json').read_text())
    rows=[]
    for year in range(design['years'][0],design['years'][1]+1):
        _,_,invalid,digest,_=inventory_year(source_plan['config']['roots'],year)
        original=json.loads((source_audit/str(year)/'summary.json').read_text())
        require(not invalid and digest==original['source_stat_sha256'],f'Raw inventory changed in {year}')
        path=source_audit/str(year)/'orbits.csv'
        require(sha256_file(path)==original['output_files']['orbits.csv']['sha256'],'Orbit header manifest changed')
        f=pd.read_csv(path,usecols=['date','tile','platform','stamp_utc'])
        f['time']=pd.to_datetime(f.stamp_utc,utc=True);f=f.sort_values(['date','tile','platform','time'])
        keys=['date','tile','platform'];diff=f.groupby(keys,sort=False).time.diff().dt.total_seconds()
        component=(diff.isna()|(diff>design['maximum_minutes']*60)).cumsum()
        bounds=f.groupby(component).time.agg(['min','max']);spans=(bounds['max']-bounds['min']).dt.total_seconds()/60
        require((spans<=design['maximum_minutes']).all(),f'Overlong near-time metadata chain in {year}')
        rows.append({'year':year,'source_stat_sha256':digest,'orbits_manifest_sha256':sha256_file(path),'orbit_records':len(f),'maximum_group_span_minutes':float(spans.max())})
        print(f'PREFLIGHT {year}: {len(f)} orbit headers',flush=True)
    record={'state':'passed','years':rows,'science_arrays_read':False,'checked_utc':now()}
    atomic_json(out/'inventory_preflight.json',record)


def init_worker(plan,out):
    global _context
    from global_land_mask import globe
    base=PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:
        exclusions={p:z['primary_excluded' if p=='primary' else p+'_excluded'].ravel().copy() for p in plan['pools']}
    calendar=pd.read_csv(base/'calendar.csv').set_index('date')
    source=pd.read_parquet(base/'source_files.parquet');source=source[source.date.isin(plan['dates'])]
    lookup={d:b[['path','tile','size','mtime_ns','processing','source_root']].sort_values('path').to_dict('records') for d,b in source.groupby('date')}
    lat,lon=np.meshgrid(LAT,LON,indexing='ij');land=globe.is_land(lat,lon).ravel()
    sources=load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json',PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
    reader=SubdailyReader(sources,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years=set(range(plan['years'][0],plan['years'][1]+1)),cache_fields=384)
    atexit.register(reader.close);_context=(plan,out,exclusions,calendar,lookup,land,reader)


def compact(record):
    keys=['date','phase_eligible','source_files','missing_tiles','geometry_rows_processed','training_rows','weather_rows','output_data_bytes','seconds','empty_geometry','empty_training']
    return {k:record[k] for k in keys}


def verify_complete(folder,signature,check_raw=True):
    r=json.loads((folder/'manifest.json').read_text())
    require(r['signature']==signature,'Completed day belongs to a different scientific plan')
    for n,h in r['output_sha256'].items():require(sha256_file(folder/n)==h,f'Completed output changed: {folder/n}')
    if check_raw:check_sources(r['source_identities'])
    audit=json.loads((folder/'audit.json').read_text());require(audit['state']=='passed' and all(audit['checks'].values()),'Incomplete daily audit')
    return r


def check_day_tables(train,weather,support,fragment,info,exclusions,plan,phase_eligible):
    """Checks operate on files read back from disk before a daily commit."""
    checks={}
    def check(name,value):
        checks[name]=bool(value)
        require(value,name)
    check('unique_training_rows',not train.duplicated(['orbit_token','flat_grid_index']).any())
    check('training_targets_valid',train.maiac_aod.notna().all())
    check('phase_purge',phase_eligible or len(train)==0)
    ti=train.flat_grid_index.to_numpy(dtype=int)
    check('primary_exclusion',not exclusions['primary'][ti].any())
    if len(train):
        check('all_features_finite',np.isfinite(train[get_feature_lists()['all_derived']].to_numpy()).all())
        check('residual_consistency',np.allclose(train.residual,train.maiac_aod-train.cams_aod550))
    for name,pop in info['natural'].items():
        rank=train['rank_'+name];pool,minimum=name.rsplit('_n',1);pick=rank>0
        require(int(pick.sum())==pop['n']==min(plan['natural_reservoir_cap'],pop['N']),'Natural reservoir size mismatch')
        require(set(rank[pick])==set(range(1,pop['n']+1)),'Natural ranks incomplete')
        require(not exclusions[pool][ti[pick]].any() and (train.loc[pick,'observed_native_pixels']>=int(minimum)).all(),'Natural eligibility violated')
        if pop['N']:require(np.isclose(pop['inclusion_probability'],pop['n']/pop['N']) and np.isclose(pop['inverse_probability_weight'],pop['N']/pop['n']),'Wrong natural weight')
    check('all_natural_reservoirs',True)
    for name,pop in info['enriched'].items():
        rank=train['rank_enriched_'+name];pool,minimum=name.rsplit('_n',1)
        for h in range(8):
            pick=(rank>0)&(train.aod_stratum==h);n=pop['stored_n_h'][h]
            require(int(pick.sum())==n and set(rank[pick])==set(range(1,n+1)),'Enriched stratum ranks incomplete')
            require(not exclusions[pool][ti[pick]].any() and (train.loc[pick,'observed_native_pixels']>=int(minimum)).all(),'Enriched eligibility violated')
        for stage,budget in plan['enriched_sampling']['stage_budgets'].items():
            q=pop['stage_n_h'][stage];require(sum(q)==min(budget,sum(pop['N_h'])),'Unmatched sampling budget')
            require(q==quotas(pop['N_h'],plan['enriched_sampling']['relative_quota_weights'],budget).tolist(),'Stratum quotas changed')
            for h,n in enumerate(q):require(int(((rank>0)&(rank<=n)&(train.aod_stratum==h)).sum())==n,'Enriched prefix missing')
    check('all_enriched_reservoirs_and_stage_budgets',True)
    check('weather_population',len(weather)==info['weather']['n']==min(plan['weather_sampling']['max_rows_per_day'],info['weather']['N']))
    check('weather_geographic_exclusion',not exclusions['primary'][weather.flat_grid_index.to_numpy(dtype=int)].any())
    check('weather_values_finite',np.isfinite(weather[plan['weather_sampling']['variables']].to_numpy()).all())
    check('weather_has_no_target_magnitudes','maiac_aod' not in weather and 'residual' not in weather)
    geom=np.unpackbits(fragment['geometry'],axis=1,count=np.prod(SHAPE),bitorder='little').astype(bool)
    obs=np.unpackbits(fragment['observed'],axis=1,count=np.prod(SHAPE),bitorder='little').astype(bool)
    check('fragment_subset',not (obs&~geom).any())
    check('fragment_daily_unions',np.array_equal(geom.any(axis=0),support['geometry_present'].ravel()) and np.array_equal(obs.any(axis=0),support['retrieval_present'].ravel()))
    check('observed_subset_of_original',not (support['retrieval_present']&~support['retrieval_present_before_ownership']).any())
    check('geometry_has_source',not (support['geometry_present']&(support['native_pixel_count']==0)).any())
    check('spatial_mask',np.array_equal(support['spatial_exclusion'].ravel(),exclusions['primary']))
    token_ids={token:i for i,token in enumerate(fragment['tokens'])}
    for table,require_observed in [(train,True),(weather,False)]:
        for token,b in table.groupby('orbit_token'):
            i=token_ids[token];ids=b.flat_grid_index.to_numpy(dtype=int)
            require(geom[i,ids].all() and (not require_observed or obs[i,ids].all()),'Sample outside archived fragment support')
    check('sample_fragment_support',True)
    return {'state':'passed','checks':checks}


def build_day(day):
    plan,out,excluded,calendar,lookup,land,reader=_context;start=time.monotonic()
    final=out/'days'/day
    if (final/'manifest.json').exists():return compact(verify_complete(final,plan['signature']))
    temp=out/'days'/('.'+day+'.partial')
    if temp.exists():
        quarantine=out/'incomplete';quarantine.mkdir(exist_ok=True);temp.rename(quarantine/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True);sources=lookup.get(day,[]);check_sources(sources)
    pieces=[];native=np.zeros(np.prod(SHAPE),dtype='u4');observed_before=np.zeros(native.shape,bool)
    counts={k:0 for k in ['native_geometry_before','native_geometry_after','native_observed_before','native_observed_after']}
    for source in sources:
        parts,cells,n,old,stats=tile_unique_fragments(Path(source['path']),plan['maximum_minutes'])
        pieces.extend(parts);native[cells]+=n;observed_before[cells[old]]=True
        for k,v in stats.items():counts[k]+=v
    geometry=np.zeros(native.shape,bool);observed=np.zeros(native.shape,bool);frames=[];tokens=[];geomp=[];obsp=[]
    if pieces:
        merged=pd.concat(pieces,ignore_index=True);del pieces
        for token,b in merged.groupby('orbit_token',sort=True):
            f=finalize_fragment(b,excluded['primary']);f['orbit_token']=token;frames.append(f);ids=f.flat_grid_index.to_numpy()
            g=np.zeros(native.shape,bool);o=np.zeros(native.shape,bool);g[ids]=True;o[ids[f.observed_native_pixels.to_numpy()>0]]=True
            geometry|=g;observed|=o;tokens.append(token);geomp.append(np.packbits(g,bitorder='little'));obsp.append(np.packbits(o,bitorder='little'))
        del merged
        frame=pd.concat(frames,ignore_index=True);del frames
    else:
        frame=pd.DataFrame({n:pd.Series(dtype=t) for n,t in {'orbit_token':'str','flat_grid_index':'i4','lat':'f4','lon':'f4','maiac_aod':'f4','observed_native_pixels':'u4','geometry_native_pixels':'u4','cloudy_native_pixels':'u4','possible_cloud_native_pixels':'u4','c_obs':'f4','training_eligible':'u1','retrieval_missing':'u1'}.items()})
    total_rows=len(frame);phase_eligible=bool(calendar.loc[day,'phase_eligible'])
    selected,sampling=select_samples(frame,excluded,land,int(calendar.loc[day,'natural_sampling_seed']),plan,phase_eligible);del frame
    aligned=[];provenance={}
    for token,b in selected.groupby('orbit_token',sort=True):
        table,meta=add_features(b,token,reader);aligned.append(table);provenance[token]=meta
    if aligned:result=pd.concat(aligned,ignore_index=True)
    else:
        result=selected.copy()
        for n in set(get_feature_lists()['all_derived'])|{'residual','overpass_utc_ns','platform_terra'}:
            if n not in result:result[n]=pd.Series(dtype='f4')
    result.insert(0,'date',day);train=result[result.training_sample].copy()
    weather_cols=['date','orbit_token','flat_grid_index','lat','lon','is_land','overpass_utc_ns','platform_terra','geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels',*plan['weather_sampling']['variables']]
    weather=result.loc[result.weather_sample,weather_cols].copy()
    train.to_parquet(temp/'samples.parquet',index=False);weather.to_parquet(temp/'weather.parquet',index=False)
    np.savez_compressed(temp/'daily_support.npz',lat=LAT,lon=LON,native_pixel_count=native.reshape(SHAPE),geometry_present=geometry.reshape(SHAPE),retrieval_present=observed.reshape(SHAPE),retrieval_present_before_ownership=observed_before.reshape(SHAPE),spatial_exclusion=excluded['primary'].reshape(SHAPE))
    packed_width=(np.prod(SHAPE)+7)//8
    np.savez_compressed(temp/'fragment_support.npz',tokens=np.asarray(tokens,dtype='U12'),geometry=np.asarray(geomp,dtype='u1').reshape((-1,packed_width)),observed=np.asarray(obsp,dtype='u1').reshape((-1,packed_width)))
    atomic_json(temp/'sampling.json',sampling)
    weather_summary={v:float(weather[v].mean()) if len(weather) else None for v in plan['weather_sampling']['variables']}
    atomic_json(temp/'weather_summary.json',{'date':day,'phase_eligible':phase_eligible,'sample':sampling['weather'],'means':weather_summary})
    with np.load(temp/'daily_support.npz',allow_pickle=False) as support,np.load(temp/'fragment_support.npz',allow_pickle=False) as fragment:
        audit=check_day_tables(pd.read_parquet(temp/'samples.parquet'),pd.read_parquet(temp/'weather.parquet'),support,fragment,sampling,excluded,plan,phase_eligible)
    atomic_json(temp/'audit.json',audit);check_sources(sources)
    files=['samples.parquet','weather.parquet','daily_support.npz','fragment_support.npz','sampling.json','weather_summary.json','audit.json']
    missing=calendar.loc[day,'missing_tiles'];missing='' if pd.isna(missing) else str(missing)
    record={'date':day,'signature':plan['signature'],'phase_eligible':phase_eligible,'source_files':len(sources),'missing_tiles':missing,
        'source_identities':sources,'source_identity_policy':plan['source_policy'],'geometry_rows_processed':total_rows,
        'training_rows':len(train),'weather_rows':len(weather),'empty_geometry':not len(tokens),'empty_training':not len(train),
        'native_counts':counts,'observed_cell_days_lost_after_ownership':int((observed_before&~observed&~excluded['primary']).sum()),
        'predictor_provenance':provenance,'output_sha256':{n:sha256_file(temp/n) for n in files},
        'output_data_bytes':sum((temp/n).stat().st_size for n in files),'seconds':time.monotonic()-start,'completed_utc':now(),
        'model_fit_performed':False,'scientific_closure':False}
    atomic_json(temp/'manifest.json',record);os.replace(temp,final);return compact(record)


def source_inputs(design,design_path):
    code=['src/revision/full_development.py','src/revision/full_sampling.py','src/revision/full_record_design.py','scripts/inventory_orbit_times.py',
          'src/revision/streaming_samples.py','src/revision/geometry_unique.py','src/revision/geometry_clock.py','src/revision/native_collocation.py',
          'src/revision/orbit_grid_builder.py','src/revision/build_daily_features.py','src/revision/pass_geometry_audit.py','src/revision/subdaily.py',
          'src/features/feature_engineering.py','src/models/model_registry.py','config/revision_protocol.json',str(design_path.relative_to(PROJECT))]
    base=PROJECT/design['calendar_design'];verified=PROJECT/design['verified_development_run']
    inputs=[base/n for n in ['plan.json','summary.json','calendar.csv','source_files.parquet','spatial_masks.npz','completion_audit.json']]
    inputs += [verified/'summary.json',verified/'completion_audit.json',PROJECT/'config/subdaily_download_plan_by_utc_v1.json',PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json']
    for root in [base,verified]:
        audit=json.loads((root/'completion_audit.json').read_text());require(audit['state']=='passed' and all(audit['checks'].values()),'Completed input audit required')
        require(sha256_file(root/'summary.json')==audit['summary_sha256'],'Audited summary changed')
    return {n:sha256_file(PROJECT/n) for n in code},{str(n.relative_to(PROJECT)):sha256_file(n) for n in inputs}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,default=PROJECT/'config/full_development_samples_v1.json')
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--only-dates',nargs='+');p.add_argument('--resume',action='store_true');a=p.parse_args()
    d=json.loads(a.design.read_text());calendar=pd.read_csv(PROJECT/d['calendar_design']/'calendar.csv')
    dates=calendar.loc[calendar.phase==d['phase'],'date'].tolist();require(d['phase']=='development' and d['years']==[2003,2016],'This runner permits only development science inputs')
    if a.only_dates:require(set(a.only_dates)<=set(dates) and len(set(a.only_dates))==len(a.only_dates),'Invalid smoke dates');dates=sorted(a.only_dates)
    require(1<=a.workers<=8,'Use 1-8 workers');code,inputs=source_inputs(d,a.design.resolve())
    plan={**d,'dates':dates,'source_sha256':code,'input_sha256':inputs};plan['signature']=identity_hash(plan)
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            require(a.resume,'Existing plan requires explicit --resume');require(json.loads((out/'plan.json').read_text())==plan,'Resume plan or input identity changed')
        else:atomic_json(out/'plan.json',plan)
        state={'state':'preflight','signature':plan['signature'],'total_dates':len(dates),'completed_dates':[],'workers':a.workers,'started_utc':now(),'model_fit_performed':False,'final_test_values_opened':False,'scientific_closure':False}
        atomic_json(out/'status.json',state);pool=None
        try:
            preflight(d,out);(out/'days').mkdir(exist_ok=True);rows=[]
            for day in dates:
                if (out/'days'/day/'manifest.json').exists():rows.append(compact(verify_complete(out/'days'/day,plan['signature'])))
            done={r['date'] for r in rows};pending=iter(d for d in dates if d not in done)
            state.update(state='running',completed_dates=sorted(done),resumed_days=len(done));atomic_json(out/'status.json',state)
            pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,initargs=(plan,out));active={}
            def dispatch():
                for _ in range(a.workers-len(active)):
                    day=next(pending,None)
                    if day is None:break
                    active[pool.submit(build_day,day)]=day
            dispatch()
            while active:
                finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                for future in finished:
                    day=active.pop(future)
                    try:r=future.result()
                    except Exception:
                        state['failed_date']=day;raise
                    rows.append(r);state.update(completed_dates=sorted(x['date'] for x in rows),last_day=r)
                    print(f"COMPLETE {day} ({len(rows)}/{len(dates)}): {r['training_rows']} training, {r['weather_rows']} weather rows",flush=True)
                require(all(sha256_file(PROJECT/n)==h for n,h in code.items()),'Source code changed during preparation')
                dispatch();state.update(current_dates=sorted(active.values()),updated_utc=now());atomic_json(out/'status.json',state)
            require(all(sha256_file(PROJECT/n)==h for n,h in inputs.items()),'Planning inputs changed')
            pd.DataFrame(rows).sort_values('date').to_csv(out/'daily_summary.csv',index=False)
            summary={'state':'complete','signature':plan['signature'],'days':len(rows),'eligible_days':sum(r['phase_eligible'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ['geometry_rows_processed','training_rows','weather_rows','output_data_bytes']},
                'empty_geometry_dates':[r['date'] for r in rows if r['empty_geometry']],
                'empty_training_eligible_dates':[r['date'] for r in rows if r['empty_training'] and r['phase_eligible']],
                'missing_source_dates':[r['date'] for r in rows if r['missing_tiles']],
                'day_manifest_sha256':{day:sha256_file(out/'days'/day/'manifest.json') for day in dates},
                'daily_summary_sha256':sha256_file(out/'daily_summary.csv'),'all_daily_audits_passed':True,'model_fit_performed':False,'scientific_closure':False}
            atomic_json(out/'summary.json',summary);state.update(state='complete',current_dates=[],completed_utc=now())
        except Exception as exc:
            state.update(state='failed',error=f'{type(exc).__name__}: {exc}',updated_utc=now());atomic_json(out/'status.json',state)
            if pool:
                for future in active:future.cancel()
            raise
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)
            state['updated_utc']=now();atomic_json(out/'status.json',state)


if __name__=='__main__':main()
