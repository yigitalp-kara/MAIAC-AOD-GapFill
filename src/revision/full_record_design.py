"""Freeze metadata-only full-calendar sampling, exclusions and mask recipes."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .build_daily_features import LAT, LON, SHAPE, atomic_json, sha256_file
from .run_experiments import training_exclusion, inside_region

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from scripts.inventory_orbit_times import inventory_year
R=6371.0088


def output_fingerprints(out):
    return {q.name:sha256_file(q) for q in sorted(out.iterdir())
            if q.suffix in ['.parquet','.csv','.npz','.json']
            and q.name not in ['status.json','summary.json','completion_audit.json']}


def seed_for(seed,*labels):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,[seed,*labels])).encode()).digest()[:8],'little')


def calendar(design):
    frames=[]
    for phase,(first,last) in design['phase_years'].items():
        days=pd.date_range(f'{first}-01-01',f'{last}-12-31',freq='D')
        frames.append(pd.DataFrame({'date':days,'phase':phase}))
    f=pd.concat(frames,ignore_index=True).sort_values('date').reset_index(drop=True)
    if f.date.duplicated().any() or len(f)!=len(pd.date_range(f.date.min(),f.date.max())):
        raise ValueError('Overlapping or noncontiguous phases')
    f['phase_eligible']=True;f['boundary_purge']=''
    margin=pd.Timedelta(days=design['boundary_purge_days_each_side'])
    boundaries=f.loc[f.phase.ne(f.phase.shift())&f.index.to_series().gt(0),'date']
    for boundary in boundaries:
        use=(f.date>=boundary-margin)&(f.date<boundary+margin)
        f.loc[use,'phase_eligible']=False;f.loc[use,'boundary_purge']=boundary.strftime('%Y-%m-%d')
    f['year']=f.date.dt.year;f['month']=f.date.dt.month;f['date']=f.date.dt.strftime('%Y-%m-%d')
    f['natural_sampling_seed']=[seed_for(design['seed'],'natural',d) for d in f.date]
    return f


def unit_xyz(lat,lon):
    lat,lon=np.deg2rad(lat),np.deg2rad(lon)
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def station_components(locations,design):
    sites=sorted(locations.site.unique());parent={s:s for s in sites}
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    if len(locations):
        xyz=unit_xyz(locations.lat.to_numpy(),locations.lon.to_numpy())
        chord=2*np.sin(design['station_holdout']['cluster_distance_km']/(2*R))
        for a,b in cKDTree(xyz).query_pairs(chord):join(locations.site.iloc[a],locations.site.iloc[b])
    groups={}
    for site in sites:groups.setdefault(root(site),[]).append(site)
    output=[]
    for members in groups.values():
        canonical=json.dumps(sorted(members),ensure_ascii=False,separators=(',',':'))
        digest=hashlib.sha256((str(design['seed'])+'|stations|'+canonical).encode()).hexdigest()
        held=int(digest[:16],16)%design['station_holdout']['holdout_hash_modulus']==design['station_holdout']['holdout_hash_remainder']
        for site in members:output.append({'site':site,'component':digest,'held_station':held,'component_sites':len(members)})
    return pd.DataFrame(output,columns=['site','component','held_station','component_sites'])


def donor_sequences(f,design):
    settings=design['real_mask_sequences'];blocks=[];mapping=[]
    for phase,part in f.groupby('phase',sort=False):
        dates=pd.to_datetime(part.date).reset_index(drop=True)
        valid=part.phase_eligible.to_numpy();bad=np.r_[0,np.cumsum(~valid)]
        # Anchor month/day in a leap year, so February 29 is never silently aliased.
        seasonal=np.array([pd.Timestamp(2000,d.month,d.day).dayofyear for d in dates])
        eligible=np.flatnonzero(valid)
        for offset in range(0,len(eligible),settings['block_days']):
            selected=eligible[offset:offset+settings['block_days']]
            if not np.all(np.diff(selected)==1):raise ValueError('A block crosses a purged date')
            start,end=int(selected[0]),int(selected[-1]);length=len(selected)
            delta=np.abs(seasonal-seasonal[start]);delta=np.minimum(delta,366-delta)
            candidates=np.arange(len(dates)-length+1)
            ok=(bad[candidates+length]-bad[candidates]==0)&(delta[candidates]<=settings['donor_season_distance_days'])
            ok&=(candidates+length<=start)|(candidates>end)
            if settings['different_start_year']:ok&=dates.dt.year.to_numpy()[candidates]!=dates.iloc[start].year
            candidates=candidates[ok]
            block_id=f'{phase}_{dates.iloc[start]:%Y%m%d}_{length:02d}'
            for kind,count in [('calendar',settings['calendar_donors_per_block']),('weather_candidate',settings['weather_candidates_per_block'])]:
                rng=np.random.default_rng(seed_for(design['seed'],block_id,kind))
                chosen=rng.permutation(candidates)[:count]
                if not len(chosen):
                    blocks.append({'block_id':block_id,'phase':phase,'kind':kind,'rank':0,'target_start':str(dates.iloc[start].date()),'length':length,'donor_start':None,'candidate_count':0})
                for rank,index in enumerate(chosen,1):
                    blocks.append({'block_id':block_id,'phase':phase,'kind':kind,'rank':rank,'target_start':str(dates.iloc[start].date()),'length':length,'donor_start':str(dates.iloc[index].date()),'candidate_count':len(candidates)})
                    if kind=='calendar':
                        for step in range(length):
                            mapping.append({'block_id':block_id,'phase':phase,'rank':rank,'offset':step,
                                'target_date':str(dates.iloc[start+step].date()),'donor_date':str(dates.iloc[index+step].date())})
    return pd.DataFrame(blocks),pd.DataFrame(mapping)


def source_inventory(design,out,progress):
    audit=PROJECT/design['source_header_audit'];summary=json.loads((audit/'summary.json').read_text())
    if summary['status']!='complete' or summary['errors']:raise ValueError('Header source is not complete')
    all_files=[];records=[]
    for year in range(2003,2026):
        p=audit/str(year);old=json.loads((p/'summary.json').read_text())
        _,duplicates,invalid,digest,count=inventory_year(summary['config']['roots'],year)
        if invalid or digest!=old['source_stat_sha256']:raise ValueError(f'Raw inventory changed for {year}')
        if sha256_file(p/'files.csv')!=old['output_files']['files.csv']['sha256']:raise ValueError('Source file manifest changed')
        f=pd.read_csv(p/'files.csv',usecols=['date','tile','path','source_root','processing','size','mtime_ns','status','domain_intersects'])
        if not (f.status=='ok').all():raise ValueError('Unaudited source file')
        all_files.append(f);records.append({'year':year,'source_stat_sha256':digest,'selected_files':len(f),'candidates':count,'duplicate_candidates':len(duplicates),'files_manifest_sha256':sha256_file(p/'files.csv')})
        progress(stage='source_inventory',completed_years=year-2002)
    result=pd.concat(all_files,ignore_index=True)
    if result.duplicated(['date','tile']).any():raise ValueError('Duplicate selected source')
    result.to_parquet(out/'source_files.parquet',index=False);atomic_json(out/'source_inventory_verification.json',{'years':records,'scientific_arrays_opened':False})
    return result


def station_metadata(design,out,progress):
    columns=design['station_holdout']['metadata_columns'];locations=[];records=[]
    for year in range(2003,2026):
        p=Path(design['aeronet_root'])/f'AERONET_V3_L2_AOD_{year}.parquet';before=p.stat();pieces=[];invalid=0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=262144,columns=columns):
            f=batch.to_pandas().rename(columns={columns[0]:'site',columns[1]:'lat',columns[2]:'lon'})
            f['lat']=pd.to_numeric(f.lat,errors='coerce');f['lon']=pd.to_numeric(f.lon,errors='coerce')
            valid=f.site.notna()&np.isfinite(f.lat)&np.isfinite(f.lon)&f.lat.between(-90,90)&f.lon.between(-180,180)
            invalid+=int((~valid).sum());f=f[valid]
            f=f[f.lat.between(10,50,inclusive='left')&f.lon.between(-30,70,inclusive='left')].drop_duplicates()
            pieces.append(f)
        f=pd.concat(pieces,ignore_index=True).drop_duplicates();f['year']=year
        after=p.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Station source changed')
        locations.append(f);records.append({'year':year,'path':str(p),'size':before.st_size,'mtime_ns':before.st_mtime_ns,'metadata_locations':len(f),'invalid_coordinate_rows':invalid,'decoded_columns':columns})
        progress(stage='station_metadata',completed_station_years=year-2002)
    by_year=pd.concat(locations,ignore_index=True);by_year.to_parquet(out/'station_locations_by_year.parquet',index=False)
    unique=by_year[['site','lat','lon']].drop_duplicates().sort_values(['site','lat','lon']).reset_index(drop=True)
    mapping=station_components(unique,design);unique=unique.merge(mapping,on='site',validate='many_to_one')
    unique.to_parquet(out/'station_locations.parquet',index=False);mapping.to_csv(out/'station_groups.csv',index=False)
    atomic_json(out/'station_metadata_sources.json',{'files':records,'scientific_value_columns_decoded':[],'metadata_output_sha256':sha256_file(out/'station_locations_by_year.parquet')})
    return unique,mapping


def spatial_masks(design,locations,out):
    lat,lon=np.meshgrid(LAT,LON,indexing='ij');outer=design['spatial_holdout'];margin=design['grid_support_margin_km']
    masks={'outer_core':inside_region(lat,lon,outer),'outer_excluded':training_exclusion(lat,lon,{**outer,'buffer_km':outer['buffer_km']+margin})}
    held=locations[locations.held_station];station=np.zeros(SHAPE,bool)
    if len(held):
        xyz=unit_xyz(held.lat.to_numpy(),held.lon.to_numpy());tree=cKDTree(xyz)
        distance,_=tree.query(unit_xyz(lat.ravel(),lon.ravel()),workers=1)
        station=(distance<=2*np.sin((design['station_holdout']['training_exclusion_radius_km']+margin)/(2*R))).reshape(SHAPE)
    masks['station_excluded']=station;masks['primary_excluded']=station|masks['outer_excluded']
    for band in design['spatial_folds']['validation_bands']:
        region={'lat_min':10,'lat_max':50,'lon_min':band['lon_min'],'lon_max':band['lon_max'],'buffer_km':design['spatial_folds']['buffer_km']+margin}
        validation=(lon>=band['lon_min'])&(lon<band['lon_max'])&~masks['primary_excluded']
        masks[f"{band['id']}_validation"]=validation
        masks[f"{band['id']}_excluded"]=training_exclusion(lat,lon,region)|masks['primary_excluded']
        if (validation&~masks[f"{band['id']}_excluded"]).any():raise ValueError('Spatial fit/validation leakage')
    np.savez_compressed(out/'spatial_masks.npz',lat=LAT,lon=LON,**masks)
    return {k:int(v.sum()) for k,v in masks.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,default=PROJECT/'config/full_record_design_v1.json');p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    a.design=a.design.resolve();out=a.out_dir.resolve();design=json.loads(a.design.read_text())
    if design['phase_years']!=json.loads((PROJECT/'config/revision_protocol.json').read_text())['phase_years']:raise ValueError('Frozen phases changed')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():raise ValueError('Use a fresh planning directory')
        code=['src/revision/full_record_design.py','scripts/inventory_orbit_times.py','src/revision/run_experiments.py','src/core/spatial_oi.py','src/revision/build_daily_features.py','config/revision_protocol.json',str(a.design.relative_to(PROJECT))]
        plan={**design,'source_sha256':{n:sha256_file(PROJECT/n) for n in code}}
        atomic_json(out/'plan.json',plan)
        state={'state':'running','started_utc':datetime.now(timezone.utc).isoformat(),'scientific_arrays_opened':False,'model_fit_performed':False,'scientific_closure':False}
        def progress(**kwargs):
            state.update(**kwargs,updated_utc=datetime.now(timezone.utc).isoformat());atomic_json(out/'status.json',state);print(json.dumps(kwargs),flush=True)
        try:
            progress(stage='source_inventory');sources=source_inventory(design,out,progress);f=calendar(design)
            tiles=Counter(tuple(sorted(x)) for _,x in sources.groupby('date').tile);expected=set(tiles.most_common(1)[0][0])
            if len(expected)!=50:raise ValueError('Unexpected source tile universe')
            by_date={day:b for day,b in sources.groupby('date')}
            f['raw_files']=[len(by_date[d]) if d in by_date else 0 for d in f.date]
            f['missing_tiles']=['|'.join(sorted(expected-set(by_date[d].tile))) if d in by_date else '|'.join(sorted(expected)) for d in f.date]
            f['recovered_files']=[int(by_date[d].source_root.str.contains('/raw_recovery/').sum()) if d in by_date else 0 for d in f.date]
            f.to_csv(out/'calendar.csv',index=False)
            locations,groups=station_metadata(design,out,progress);progress(stage='geographic_exclusions');counts=spatial_masks(design,locations,out)
            progress(stage='mask_recipes');blocks,mapping=donor_sequences(f,design);blocks.to_parquet(out/'donor_blocks.parquet',index=False);mapping.to_parquet(out/'donor_dates.parquet',index=False)
            circles=[]
            for row in f.itertuples():
                for repeat in range(design['circular_masks']['repeats']):
                    seed=seed_for(design['seed'],'circle',row.date,repeat);index=int(np.random.default_rng(seed).integers(np.prod(SHAPE)))
                    for radius in design['circular_masks']['radii_km']:
                        circles.append({'date':row.date,'phase':row.phase,'phase_eligible':row.phase_eligible,'repeat':repeat,'seed':seed,'centre_grid_index':index,'lat':LAT[index//SHAPE[1]],'lon':LON[index%SHAPE[1]],'radius_km':radius})
            pd.DataFrame(circles).to_parquet(out/'circle_recipes.parquet',index=False)
            for name,digest in plan['source_sha256'].items():
                if sha256_file(PROJECT/name)!=digest:raise ValueError('Planner source changed')
            report={'state':'complete','days':len(f),'phase_counts':f.groupby('phase').size().to_dict(),'eligible_phase_counts':f[f.phase_eligible].groupby('phase').size().to_dict(),'purged_dates':int((~f.phase_eligible).sum()),'source_files':len(sources),'recovery_files':int(f.recovered_files.sum()),'missing_tile_days':int(sum(len(x.split('|')) for x in f.missing_tiles if x)),'incomplete_source_dates':f.loc[f.missing_tiles!='','date'].tolist(),'stations':len(groups),'station_components':groups.component.nunique(),'held_stations':int(groups.held_station.sum()),'held_components':groups.loc[groups.held_station,'component'].nunique(),'station_coordinate_variants':len(locations),'spatial_mask_counts':counts,'donor_blocks':len(blocks),'donor_date_pairs':len(mapping),'empty_donor_blocks':int(blocks.donor_start.isna().sum()),'circle_recipes':len(circles),'scientific_arrays_opened':False,'model_fit_performed':False,'scientific_closure':False,'limitations':design['claims'],'outputs_sha256':output_fingerprints(out),'completed_utc':datetime.now(timezone.utc).isoformat()}
            atomic_json(out/'summary.json',report);progress(state='complete',stage=None)
        except Exception as exc:
            progress(state='failed',error=f'{type(exc).__name__}: {exc}');raise


if __name__=='__main__':main()
