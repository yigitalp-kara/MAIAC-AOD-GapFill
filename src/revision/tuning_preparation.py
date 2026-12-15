"""Compact, resumable tuning targets and geometry; never fits a model."""
from __future__ import annotations
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .build_daily_features import LAT, LON, SHAPE, atomic_json, identity_hash, sha256_file
from .full_development import preflight, check_sources, now
from .full_record_design import seed_for
from .streaming_samples import tile_unique_fragments
from .orbit_grid_builder import finalize_fragment, add_features
from .native_collocation import parse_orbit_timestamps
from .subdaily import SubdailyReader, load_sources

PROJECT = Path(__file__).resolve().parents[2]
STATE = {}
TARGET_COLUMNS = ['orbit_token', 'flat_grid_index', 'maiac_aod', 'geometry_native_pixels',
                  'observed_native_pixels', 'cloudy_native_pixels', 'possible_cloud_native_pixels']
VERIFY_DATES = ['2003-01-01', '2003-01-05', '2011-06-03', '2016-12-17']


def weather_sample(frame, excluded, seed, cap):
    frame = frame.sort_values(['orbit_token', 'flat_grid_index']).reset_index(drop=True)
    eligible = np.flatnonzero(~excluded[frame.flat_grid_index.to_numpy(dtype=int)])
    seed = seed_for(seed, 'weather')
    rows = np.random.default_rng(seed).permutation(eligible)[:cap]
    selected = frame.iloc[np.sort(rows)].copy()
    N, n = len(eligible), len(selected)
    return selected, {'N': N, 'n': n, 'seed': seed, 'inclusion_probability': n/N if N else None,
                      'inverse_probability_weight': N/n if n else None}


def init_worker(plan, out):
    global STATE
    base = PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz', allow_pickle=False) as z:
        excluded = z['primary_excluded'].ravel().copy()
    calendar = pd.read_csv(base/'calendar.csv').set_index('date')
    source = pd.read_parquet(base/'source_files.parquet')
    source = source[source.date.isin(plan['dates'])]
    lookup = {d: b[['path','tile','size','mtime_ns','processing','source_root']].sort_values('path').to_dict('records') for d,b in source.groupby('date')}
    sources = load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json', PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
    reader = SubdailyReader(sources, PROJECT/'data/subdaily_predictors/header_index_v1', allowed_years=set(range(plan['years'][0],plan['years'][1]+1)), cache_fields=384)
    atexit.register(reader.close)
    STATE = {'plan':plan, 'out':Path(out), 'excluded':excluded, 'calendar':calendar, 'sources':lookup, 'reader':reader}


def audit_tables(targets, weather, fragment, support, wx, excluded, plan, day, eligible):
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value: raise ValueError(name+': '+day)
    size = int(np.prod(SHAPE)); tokens = list(fragment['tokens'])
    check('fragment_shape_and_identity',len(tokens)==len(set(tokens)) and all(fragment[k].shape==(len(tokens),size//8) for k in ['geometry','observed','observed_n5']))
    geom, obs, obs5 = [np.unpackbits(fragment[k],axis=1,count=size,bitorder='little').astype(bool) for k in ['geometry','observed','observed_n5']]
    check('native_support_hierarchy',not (obs & ~geom).any() and not (obs5 & ~obs).any())
    check('daily_union_and_grid',np.array_equal(geom.any(axis=0),support['geometry_present'].ravel()) and np.array_equal(obs.any(axis=0),support['retrieval_present'].ravel()) and np.array_equal(support['lat'],LAT) and np.array_equal(support['lon'],LON))
    check('source_and_ownership',not (support['geometry_present'] & (support['native_pixel_count']==0)).any() and not (support['retrieval_present'] & ~support['retrieval_present_before_ownership']).any())
    check('geographic_exclusion',np.array_equal(support['spatial_exclusion'].ravel(),excluded))
    check('purged_target_values_absent',eligible or len(targets)==0)
    check('unique_compact_targets',not targets.duplicated(['orbit_token','flat_grid_index']).any())
    ids = targets.flat_grid_index.to_numpy(dtype=int)
    check('target_values_and_counts',np.isfinite(targets.maiac_aod).all() and not excluded[ids].any() and (targets.observed_native_pixels>0).all() and (targets.observed_native_pixels<=targets.geometry_native_pixels).all())
    expected = int((obs & ~excluded[None,:]).sum()) if eligible else 0
    check('entire_observed_population_stored',len(targets)==expected)
    for i, token in enumerate(tokens):
        stamp,_,_ = parse_orbit_timestamps(str(token),1)[0]
        check_token = stamp.strftime('%Y-%m-%d')==day
        b = targets[targets.orbit_token==token]; idx = b.flat_grid_index.to_numpy(dtype=int)
        assert check_token and (not len(b) or obs[i,idx].all())
        if eligible:
            assert len(b)==int((obs[i] & ~excluded).sum())
            assert np.array_equal(obs5[i,idx],b.observed_native_pixels.to_numpy()>=5)
    check('target_token_time_and_support',set(targets.orbit_token)<=set(tokens))
    wi = weather.flat_grid_index.to_numpy(dtype=int)
    check('weather_uniform_geometry_population',len(weather)==wx['sample']['n']==min(plan['weather_sampling']['max_rows_per_day'],wx['sample']['N']) and wx['sample']['N']==int((geom & ~excluded[None,:]).sum()))
    check('weather_no_targets_or_duplicates','maiac_aod' not in weather and 'residual' not in weather and not weather.duplicated(['orbit_token','flat_grid_index']).any() and not excluded[wi].any())
    check('weather_features_finite',np.isfinite(weather[plan['weather_sampling']['variables']].to_numpy()).all())
    for token,b in weather.groupby('orbit_token'):
        i=tokens.index(token);idx=b.flat_grid_index.to_numpy(dtype=int);stamp,platform,_=parse_orbit_timestamps(token,1)[0]
        assert geom[i,idx].all() and (b.overpass_utc_ns==stamp.value).all() and (b.platform_terra==(platform=='Terra')).all()
        assert np.allclose(b.lat,LAT[idx//SHAPE[1]]) and np.allclose(b.lon,LON[idx%SHAPE[1]])
    for v,m in wx['means'].items():
        assert (not len(weather) and m is None) or np.isclose(weather[v].mean(),m,rtol=1e-7,atol=1e-9)
    check('weather_clock_grid_and_summary',True)
    return {'state':'passed','checks':checks}


def verify_day(folder, plan, expected_hash=None):
    if expected_hash and sha256_file(folder/'manifest.json')!=expected_hash: raise ValueError('Manifest changed')
    r=json.loads((folder/'manifest.json').read_text())
    if r['signature']!=plan['signature']: raise ValueError('Different plan signature')
    check_sources(r['source_identities'])
    if not all(sha256_file(folder/n)==h for n,h in r['output_sha256'].items()): raise ValueError('Output changed')
    a=json.loads((folder/'audit.json').read_text())
    if a['state']!='passed' or not all(a['checks'].values()): raise ValueError('Daily audit failed')
    return r


def compact(r):
    return {k:r[k] for k in ['date','phase_eligible','source_files','missing_tiles','geometry_rows','target_rows','weather_rows','output_data_bytes','seconds']}


def build_day(day):
    s=STATE;plan=s['plan'];out=s['out'];excluded=s['excluded'];start=time.monotonic()
    folder=out/'days'/day
    if (folder/'manifest.json').exists(): return compact(verify_day(folder,plan))
    temp=folder.with_name('.'+day+'.partial')
    if temp.exists():
        quarantine=out/'incomplete';quarantine.mkdir(exist_ok=True);temp.rename(quarantine/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True)
    sources=s['sources'].get(day,[]);check_sources(sources)
    native=np.zeros(np.prod(SHAPE),dtype='u4');before=np.zeros(native.shape,bool);pieces=[]
    for source in sources:
        parts,cells,n,old,_=tile_unique_fragments(Path(source['path']),plan['maximum_minutes'])
        pieces.extend(parts);native[cells]+=n;before[cells[old]]=True
    tokens=[];frames=[];geometry=[];observed=[];observed5=[]
    if pieces:
        merged=pd.concat(pieces,ignore_index=True);del pieces
        for token,b in merged.groupby('orbit_token',sort=True):
            f=finalize_fragment(b,excluded);f['orbit_token']=token;frames.append(f);tokens.append(token)
            ids=f.flat_grid_index.to_numpy(dtype=int);n=f.observed_native_pixels.to_numpy()
            for dest,condition in [(geometry,np.ones(len(f),bool)),(observed,n>=1),(observed5,n>=5)]:
                field=np.zeros(native.shape,bool);field[ids[condition]]=True;dest.append(np.packbits(field,bitorder='little'))
        del merged
        frame=pd.concat(frames,ignore_index=True);del frames
    else:
        frame=pd.DataFrame({n:pd.Series(dtype=t) for n,t in {'orbit_token':'str','flat_grid_index':'i4','lat':'f4','lon':'f4','maiac_aod':'f4','geometry_native_pixels':'u4','observed_native_pixels':'u4','cloudy_native_pixels':'u4','possible_cloud_native_pixels':'u4'}.items()})
    geometry_rows=len(frame);eligible=bool(s['calendar'].loc[day,'phase_eligible'])
    targets=frame.loc[np.isfinite(frame.maiac_aod)&eligible,TARGET_COLUMNS].copy()
    selected,sampling=weather_sample(frame,excluded,int(s['calendar'].loc[day,'natural_sampling_seed']),plan['weather_sampling']['max_rows_per_day']);del frame
    aligned=[];provenance={}
    columns=['orbit_token','flat_grid_index','lat','lon','overpass_utc_ns','platform_terra','geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels',*plan['weather_sampling']['variables']]
    for token,b in selected.groupby('orbit_token',sort=True):
        f,meta=add_features(b,token,s['reader']);aligned.append(f[columns]);provenance[token]=meta
    weather=pd.concat(aligned,ignore_index=True) if aligned else pd.DataFrame({c:pd.Series(dtype='str' if c=='orbit_token' else 'f8') for c in columns})
    weather.insert(0,'date',day)
    targets.to_parquet(temp/'targets.parquet',index=False);weather.to_parquet(temp/'weather.parquet',index=False)
    shape=(len(tokens),int(np.prod(SHAPE))//8)
    fragment={'tokens':np.asarray(tokens,dtype='U12'),**{name:np.asarray(values,dtype='u1').reshape(shape) for name,values in [('geometry',geometry),('observed',observed),('observed_n5',observed5)]}}
    unions={name:np.unpackbits(np.bitwise_or.reduce(fragment[name],axis=0,initial=np.uint8(0)),count=np.prod(SHAPE),bitorder='little').reshape(SHAPE).astype(bool) for name in ['geometry','observed']}
    support={'lat':LAT,'lon':LON,'native_pixel_count':native.reshape(SHAPE),'geometry_present':unions['geometry'],'retrieval_present':unions['observed'],'retrieval_present_before_ownership':before.reshape(SHAPE),'spatial_exclusion':excluded.reshape(SHAPE)}
    np.savez_compressed(temp/'fragment_support.npz',**fragment);np.savez_compressed(temp/'daily_support.npz',**support)
    wx={'date':day,'phase_eligible':eligible,'sample':sampling,'means':{v:float(weather[v].mean()) if len(weather) else None for v in plan['weather_sampling']['variables']}}
    atomic_json(temp/'weather_summary.json',wx)
    with np.load(temp/'fragment_support.npz',allow_pickle=False) as z,np.load(temp/'daily_support.npz',allow_pickle=False) as ds:
        audit=audit_tables(pd.read_parquet(temp/'targets.parquet'),pd.read_parquet(temp/'weather.parquet'),z,ds,wx,excluded,plan,day,eligible)
    atomic_json(temp/'audit.json',audit);check_sources(sources)
    files=['targets.parquet','weather.parquet','fragment_support.npz','daily_support.npz','weather_summary.json','audit.json']
    missing=s['calendar'].loc[day,'missing_tiles'];missing='' if pd.isna(missing) else str(missing)
    record={'date':day,'signature':plan['signature'],'phase_eligible':eligible,'source_files':len(sources),'source_identities':sources,'missing_tiles':missing,'source_complete':not bool(missing),'geometry_rows':geometry_rows,'target_rows':len(targets),'weather_rows':len(weather),'output_data_bytes':sum((temp/n).stat().st_size for n in files),'output_sha256':{n:sha256_file(temp/n) for n in files},'predictor_provenance':provenance,'seconds':time.monotonic()-start,'completed_utc':now(),'training_rows':0,'model_fit_performed':False}
    atomic_json(temp/'manifest.json',record);os.replace(temp,folder);return compact(record)


def input_hashes(design_path, design):
    previous=PROJECT/design['development_reference']
    plan=json.loads((previous/'plan.json').read_text());paths=set(plan['source_sha256'])
    paths.update(['src/revision/tuning_preparation.py','src/revision/temporal_support.py','config/temporal_support_v1.json','scripts/audit_tuning_preparation.py','scripts/run_tuning_preparation_pipeline.py',str(design_path.relative_to(PROJECT))])
    for root in [previous,PROJECT/design['calendar_design'],PROJECT/'results/rebuild_2026_12_06/native_target_recheck_v1',PROJECT/'results/rebuild_2026_12_06/benchmark_masks_development_v1',PROJECT/'results/rebuild_2026_12_06/weather_donors_development_v1']:
        a=json.loads((root/'completion_audit.json').read_text())
        if a['state']!='passed' or not all(a['checks'].values()) or sha256_file(root/'summary.json')!=a['summary_sha256']: raise ValueError('Audited prerequisite changed')
        paths.update(str((root/n).relative_to(PROJECT)) for n in ['summary.json','completion_audit.json'])
    base=PROJECT/design['calendar_design']
    paths.update(str((base/n).relative_to(PROJECT)) for n in ['plan.json','calendar.csv','source_files.parquet','spatial_masks.npz'])
    paths.update(['config/subdaily_download_plan_by_utc_v1.json','results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json'])
    return {n:sha256_file(PROJECT/n) for n in sorted(paths)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--only-dates',nargs='+');p.add_argument('--development-check',action='store_true');a=p.parse_args()
    design_path=PROJECT/'config/tuning_preparation_v1.json';design=json.loads(design_path.read_text());calendar=pd.read_csv(PROJECT/design['calendar_design']/'calendar.csv')
    if a.development_check:
        design.update(phase='development',years=[2003,2016],verification_only=True);dates=VERIFY_DATES
    else:
        if design['phase']!='tuning' or design['years']!=[2017,2019]: raise ValueError('Only tuning science is permitted')
        dates=calendar.loc[calendar.phase=='tuning','date'].tolist()
    if a.only_dates:
        if len(a.only_dates)!=len(set(a.only_dates)) or not set(a.only_dates)<=set(dates):raise ValueError('Invalid date subset')
        dates=sorted(a.only_dates)
    if not 1<=a.workers<=8:raise ValueError('Use 1 to 8 workers')
    hashes=input_hashes(design_path,design);plan={**design,'dates':dates,'input_and_code_sha256':hashes};plan['signature']=identity_hash(plan)
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if not a.resume or json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume requires identical frozen plan and explicit --resume')
        else:atomic_json(out/'plan.json',plan)
        state={'state':'preflight','signature':plan['signature'],'started_utc':now(),'total_dates':len(dates),'completed_dates':[],'workers':a.workers,'model_fit_performed':False,'calibration_or_final_values_opened':False,'scientific_closure':False};atomic_json(out/'status.json',state)
        try:
            preflight(design,out);(out/'days').mkdir(exist_ok=True)
            rows=[compact(verify_day(out/'days'/d,plan)) for d in dates if (out/'days'/d/'manifest.json').exists()]
            done={r['date'] for r in rows};pending=iter(d for d in dates if d not in done)
            state.update(state='running',resumed_days=len(done),completed_dates=sorted(done));atomic_json(out/'status.json',state)
            # A completed resume must preserve the audited summary identity.
            # Rewriting its completion timestamp would invalidate an existing audit.
            if len(done)==len(dates) and (out/'summary.json').exists():
                prior=json.loads((out/'summary.json').read_text())
                if prior['signature']!=plan['signature'] or prior['state']!='complete' or sha256_file(out/'daily_summary.parquet')!=prior['daily_summary_sha256']:
                    raise ValueError('Completed summary identity changed')
                if prior['day_manifest_sha256']!={d:sha256_file(out/'days'/d/'manifest.json') for d in dates}:
                    raise ValueError('Completed daily manifest identity changed')
                if not all(sha256_file(PROJECT/n)==h for n,h in hashes.items()):raise ValueError('Frozen inputs/code changed')
                state.update(state='complete',current_dates=[],completed_utc=prior['completed_utc'],completed_resume_identity_preserved=True)
                return
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,initargs=(plan,out)) as pool:
                active={}
                def dispatch():
                    for _ in range(a.workers-len(active)):
                        day=next(pending,None)
                        if day is None:break
                        active[pool.submit(build_day,day)]=day
                dispatch()
                try:
                    while active:
                        finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                        for future in finished:
                            day=active.pop(future)
                            try:r=future.result()
                            except Exception:state['failed_date']=day;raise
                            rows.append(r);state.update(completed_dates=sorted(x['date'] for x in rows),last_day=r)
                            print(f"COMPLETE {day} ({len(rows)}/{len(dates)}): {r['target_rows']} evaluation targets",flush=True)
                        if not all(sha256_file(PROJECT/n)==h for n,h in hashes.items()):raise ValueError('Frozen inputs/code changed')
                        dispatch();state.update(current_dates=sorted(active.values()),updated_utc=now());atomic_json(out/'status.json',state)
                except Exception:
                    for f in active:f.cancel()
                    raise
            pd.DataFrame(rows).sort_values('date').to_parquet(out/'daily_summary.parquet',index=False)
            summary={'state':'complete','signature':plan['signature'],'days':len(rows),'eligible_days':sum(r['phase_eligible'] for r in rows),**{k:sum(r[k] for r in rows) for k in ['geometry_rows','target_rows','weather_rows','output_data_bytes']},'day_manifest_sha256':{d:sha256_file(out/'days'/d/'manifest.json') for d in dates},'daily_summary_sha256':sha256_file(out/'daily_summary.parquet'),'training_rows':0,'model_fit_performed':False,'scientific_closure':False,'completed_utc':now()}
            atomic_json(out/'summary.json',summary);state.update(state='complete',current_dates=[],completed_utc=now())
        except Exception as exc:
            state.update(state='failed',error=f'{type(exc).__name__}: {exc}');raise
        finally:
            state['updated_utc']=now();atomic_json(out/'status.json',state)


if __name__=='__main__':main()
