#!/usr/bin/env python3
"""Native geometry, aligned predictors and complete daily AERONET references."""
import argparse,atexit,fcntl,json,os,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.aeronet_tuning_inputs import tile_mapping,tile_cells,combine_cells,add_cell_features,link_references
from src.revision.build_daily_features import LAT,LON,atomic_json,identity_hash,sha256_file
from src.revision.subdaily import SubdailyReader,load_sources,stat_identity
from src.revision.tuning_inputs import audit_features
from src.models.model_registry import get_feature_lists
STATE={}


def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def require(v,message):
    if not v:raise ValueError(message)
def raw_identity(records):
    for r in records:
        s=Path(r['path']).stat();require(s.st_size==r['size'] and s.st_mtime_ns==r['mtime_ns'],'Raw MAIAC changed: '+r['path'])


def make_plan(config,integration):
    d=read(config);co=PROJECT/d['cohort_source'];geo=PROJECT/d['geometry_source'];base=PROJECT/d['calendar_design']
    cp=read(co/'plan.json');proof=read(co/'independent_verification.json');ca=read(co/'completion_audit.json')
    require(cp['signature']==d['cohort_signature']==proof['signature'] and proof['state']=='passed','Complete verified cohort required')
    require(not cp['verification_subset'] and len(cp['dates'])==1067,'Full cohort required')
    for n,h in ca['output_sha256'].items():require(sha256_file(co/n)==h,'Cohort output changed')
    gp=read(geo/'plan.json');ga=read(geo/'completion_audit.json')
    require(gp['signature']==d['geometry_signature'] and ga['state']=='passed','Geometry source differs')
    cal=pd.read_csv(base/'calendar.csv');dates=cal.loc[cal.phase.eq('tuning')&cal.phase_eligible,'date'].tolist()
    require(dates==cp['dates'] and len(dates)==d['expected_dates'],'Calendar differs')
    sources=pd.read_parquet(base/'source_files.parquet');sources=sources[sources.date.isin(dates)].sort_values(['date','path'])
    cols=['path','tile','size','mtime_ns','processing','source_root']
    maps={k:b.iloc[0][cols].to_dict() for k,b in sources.groupby('tile',sort=True)}
    counts={day:read(co/'days'/day/'manifest.json')['fragments'] for day in dates};offsets={};total=0
    for day in dates:offsets[day]=total;total+=counts[day]
    require(total==194188,'Cohort row universe differs')
    selected=d['integration_dates'] if integration else dates
    paths=[config,Path(__file__)]+[PROJECT/n for n in [d['protocol'],d['acquisition_manifest'],d['acquisition_completion'],
        'src/revision/aeronet_tuning_inputs.py','scripts/verify_aeronet_tuning_inputs.py','tests/test_aeronet_tuning_inputs.py',
        'src/revision/build_daily_features.py','src/revision/orbit_grid_builder.py','src/revision/native_collocation.py',
        'src/revision/geometry_unique.py','src/revision/geometry_clock.py','src/revision/subdaily.py',
        'src/revision/tuning_inputs.py','src/features/feature_engineering.py','src/models/model_registry.py']]
    paths += [co/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json','station_location_eligibility.parquet']]
    paths += [base/n for n in ['calendar.csv','source_files.parquet','spatial_masks.npz']]
    paths += [geo/n for n in ['plan.json','summary.json','completion_audit.json']]
    inputs={}
    for day in selected:
        m=read(geo/'days'/day/'manifest.json');cm=read(co/'days'/day/'manifest.json')
        require(m['phase_eligible'] and m['signature']==d['geometry_signature'],'Wrong source phase')
        inputs[day]=dict(geometry_manifest_sha256=sha256_file(geo/'days'/day/'manifest.json'),
            geometry_sha256={n:m['output_sha256'][n] for n in ['fragment_support.npz','targets.parquet','weather.parquet']},
            cohort_manifest_sha256=sha256_file(co/'days'/day/'manifest.json'),cohort_sha256=cm['output_sha256'],
            source_complete=bool(m['source_complete']),reference_rows=counts[day],reference_offset=offsets[day],
            raw_sources=sources.loc[sources.date.eq(day),cols].to_dict('records'))
    grib=load_sources(PROJECT/d['acquisition_manifest'],PROJECT/d['acquisition_completion'])
    p={**d,'dates':selected,'verification_subset':bool(integration),'mapping_sources':maps,'day_sources':inputs,
       'grib_identity':[{k:s[k] for k in ['id','path','bytes','mtime_ns','recorded_sha256']} for s in grib],
       'source_sha256':{str(p.resolve()):sha256_file(p) for p in paths},'registered_utc':now()}
    p['signature']=identity_hash(p);return p


def check_identity(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for name,h in p['source_sha256'].items():require(sha256_file(Path(name))==h,'Code/source changed: '+name)
    for r in p['grib_identity']:
        s=stat_identity(r['path']);require(all(s[k]==r[k] for k in ['path','bytes','mtime_ns']),'Predictor source changed')
    raw_identity(list(p['mapping_sources'].values()))


def prepare_mappings(p,out):
    path=out/'mapping_manifest.json'
    if path.exists():
        m=read(path);require(m['signature']==p['signature'],'Mapping signature differs')
        for n,h in m['output_sha256'].items():require(sha256_file(out/n)==h,'Mapping changed')
        return
    loc=pd.read_parquet(PROJECT/p['cohort_source']/'station_location_eligibility.parquet',filters=[('eligible','=',True)])
    wanted=np.sort(loc.flat_grid_index.unique());(out/'mappings').mkdir(exist_ok=True);files=[];counts={}
    for tile,source in p['mapping_sources'].items():
        raw_identity([source]);mapping=tile_mapping(source['path'],wanted)
        name='mappings/'+tile+'.npz';np.savez_compressed(out/name,**mapping);files.append(name)
        counts[tile]=dict(cells=len(np.unique(mapping['grid_indices'])),native_positions=len(mapping['positions']))
    atomic_json(path,dict(signature=p['signature'],unique_station_cells=len(wanted),tiles=counts,
        output_sha256={n:sha256_file(out/n) for n in files},completed_utc=now()))
    print('MAPPING',len(wanted),'cells;',sum(v['cells']>0 for v in counts.values()),'intersecting tiles',flush=True)


def init(p,out):
    global STATE
    base=PROJECT/p['calendar_design']
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:excluded=z['primary_excluded'].ravel().copy()
    sources=load_sources(PROJECT/p['acquisition_manifest'],PROJECT/p['acquisition_completion'])
    reader=SubdailyReader(sources,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=384)
    atexit.register(reader.close)
    mapping={}
    for tile in p['mapping_sources']:
        with np.load(Path(out)/'mappings'/f'{tile}.npz',allow_pickle=False) as z:mapping[tile]={k:z[k].copy() for k in z.files}
    STATE=dict(plan=p,out=Path(out),excluded=excluded,reader=reader,mappings=mapping)


def checked_inputs(p,day):
    source=p['day_sources'][day];co=PROJECT/p['cohort_source']/'days'/day;geo=PROJECT/p['geometry_source']/'days'/day
    for folder,key in [(co,'cohort'),(geo,'geometry')]:
        require(sha256_file(folder/'manifest.json')==source[key+'_manifest_sha256'],'Source manifest changed')
        for n,h in source[key+'_sha256'].items():require(sha256_file(folder/n)==h,'Daily source changed: '+str(folder/n))
    raw_identity(source['raw_sources']);return co,geo


def verify_day(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'] and m['date']==folder.name,'Different output plan')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed')
    return m


def work(day):
    s=STATE;p=s['plan'];out=s['out'];folder=out/'days'/day;start=time.monotonic()
    if (folder/'manifest.json').exists():return verify_day(folder,p)
    co,geo=checked_inputs(p,day);refs=pd.read_parquet(co/'references.parquet');coverage=pd.read_parquet(co/'coverage.parquet')
    wanted=np.sort(refs.flat_grid_index.unique());parts=[];opened=0
    for raw in p['day_sources'][day]['raw_sources']:
        mapping=s['mappings'][raw['tile']]
        if np.isin(mapping['grid_indices'],wanted).any():
            parts.append(tile_cells(raw['path'],mapping,wanted,p['maximum_minutes']));opened+=1
    cells=combine_cells(parts,s['excluded'])
    expected=set(zip(refs.orbit_token,refs.flat_grid_index));actual=set(zip(cells.orbit_token,cells.flat_grid_index))
    require(actual==expected,'Raw geometry differs from the frozen reference universe')
    known=pd.read_parquet(geo/'targets.parquet',filters=[('flat_grid_index','in',wanted.tolist())])
    observed=cells[cells.observed_native_pixels.gt(0)]
    merged=observed.merge(known,on=['orbit_token','flat_grid_index'],how='outer',validate='one_to_one',suffixes=('_new','_old'),indicator=True)
    require(merged._merge.eq('both').all(),'Original observed population differs')
    for key in ['geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']:
        np.testing.assert_array_equal(merged[key+'_new'],merged[key+'_old'])
    np.testing.assert_allclose(merged.maiac_aod_new,merged.maiac_aod_old,rtol=3e-7,atol=1e-8)
    features,provenance=add_cell_features(cells,s['reader'],day)
    require(np.isfinite(features[get_feature_lists()['all_derived']].to_numpy()).all(),'Nonfinite RF feature')
    # Manual time brackets and four-corner interpolation from the established audit.
    audit=audit_features(features,provenance,s['reader'],pd.read_parquet(geo/'weather.parquet'),LAT,LON)
    links,daily=link_references(refs,features,p['day_sources'][day]['reference_offset'],coverage)
    require(len(links)==p['day_sources'][day]['reference_rows'],'Reference universe changed')
    temp=folder.with_name('.'+day+'.partial')
    if temp.exists():
        quarantine=out/'incomplete';quarantine.mkdir(exist_ok=True);temp.rename(quarantine/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True)
    for name,f in [('features',features),('reference_links',links),('daily_references',daily)]:
        f.to_parquet(temp/(name+'.parquet'),index=False);pd.testing.assert_frame_equal(f,pd.read_parquet(temp/(name+'.parquet')))
    atomic_json(temp/'predictor_provenance.json',provenance)
    detail=dict(**audit,native_observed_rows_checked=len(known),raw_tiles_opened=opened,
        original_missingness_and_geometry_matches=True,all_features_finite=True,reference_row_identity=True)
    atomic_json(temp/'audit.json',dict(state='passed',details=detail))
    checked_inputs(p,day)
    m=dict(date=day,signature=p['signature'],feature_rows=len(features),reference_rows=len(links),
        location_days=len(daily),raw_gap_rows=int(features.observed_native_pixels.eq(0).sum()),
        complete_daily_references=int(daily.primary_reference_eligible.sum()),source_complete=p['day_sources'][day]['source_complete'],
        details=detail,output_sha256={n.name:sha256_file(n) for n in temp.iterdir()},seconds=time.monotonic()-start,completed_utc=now())
    atomic_json(temp/'manifest.json',m);os.replace(temp,folder);return m


def summarize(p,out):
    records=[verify_day(out/'days'/d,p) for d in p['dates']]
    counts=pd.DataFrame([{k:r[k] for k in ['date','feature_rows','reference_rows','location_days','raw_gap_rows','complete_daily_references','source_complete','seconds']} for r in records])
    counts.to_parquet(out/'daily_counts.parquet',index=False)
    for name in ['reference_links','daily_references']:
        pd.concat([pd.read_parquet(out/'days'/d/(name+'.parquet')) for d in p['dates']],ignore_index=True).to_parquet(out/(name+'.parquet'),index=False)
    summary=dict(state='complete',signature=p['signature'],dates=len(p['dates']),verification_subset=p['verification_subset'],
        **{k:int(counts[k].sum()) for k in ['feature_rows','reference_rows','location_days','raw_gap_rows','complete_daily_references']},
        manual_raw_predictor_checks=sum(r['details']['manual_raw_predictor_checks'] for r in records),
        original_observed_rows_checked=sum(r['details']['native_observed_rows_checked'] for r in records),
        median_day_seconds=float(counts.seconds.median()),model_inference_performed=False,model_fit_performed=False,
        production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,completed_utc=now())
    atomic_json(out/'summary.json',summary)
    files=[out/n for n in ['summary.json','mapping_manifest.json','daily_counts.parquet','reference_links.parquet','daily_references.parquet']]
    files += [out/'days'/d/'manifest.json' for d in p['dates']]
    atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],
        checks={k:True for k in ['full_registered_calendar','every_daily_output_hash','original_targets_and_masks','aligned_predictors','same_reference_universe','unchanged_source_code','no_model_inference']},
        output_sha256={str(f.relative_to(out)):sha256_file(f) for f in files},completed_utc=now()))
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_tuning_inputs_v1.json')
    parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--integration',action='store_true');parser.add_argument('--integration-dir',type=Path)
    parser.add_argument('--verify-after',action='store_true');args=parser.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Different run scope');check_identity(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Unregistered nonempty output')
            p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Verified integration required')
                proof=read(args.integration_dir/'independent_verification.json');ip=read(args.integration_dir/'plan.json')
                require(proof['state']=='passed' and proof['signature']==ip['signature'],'Unverified integration')
                for key in ['source_sha256','grib_identity','mapping_sources']:require(p[key]==ip[key],'Integration identity differs')
                for day in ip['dates']:require(p['day_sources'][day]==ip['day_sources'][day],'Integration date identity differs')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Changed complete output')
            for n,h in read(out/'mapping_manifest.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Changed mapping')
            for day in p['dates']:verify_day(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',dates_total=len(p['dates']),dates_completed=0,workers=args.workers,started_utc=now())
        atomic_json(out/'status.json',status)
        try:
            prepare_mappings(p,out);(out/'days').mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out))) as pool:
                futures={pool.submit(work,d):d for d in p['dates']}
                for f in as_completed(futures):
                    r=f.result();status.update(dates_completed=status['dates_completed']+1,last_day=r['date'],last_day_seconds=r['seconds'],updated_utc=now())
                    atomic_json(out/'status.json',status)
                    if args.integration or status['dates_completed']%25==0:print('PROGRESS',status['dates_completed'],r['date'],round(r['seconds'],2),flush=True)
            check_identity(p);summary=summarize(p,out);status.update(state='complete',completed_utc=now());atomic_json(out/'status.json',status)
            print(json.dumps(summary,indent=2),flush=True)
            if args.verify_after:
                fcntl.flock(lock,fcntl.LOCK_UN)
                subprocess.run([sys.executable,str(PROJECT/'scripts/verify_aeronet_tuning_inputs.py'),'--out-dir',str(out)],check=True)
                status.update(state='complete_and_independently_verified',verified_utc=now());atomic_json(out/'status.json',status)
        except Exception as exc:
            status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(out/'status.json',status);raise


if __name__=='__main__':main()
