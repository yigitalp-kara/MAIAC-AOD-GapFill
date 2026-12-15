"""Development-only near-time geometry overlap, without AOD/QA array reads."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .build_daily_features import SHAPE, atomic_json, identity_hash, sha256_file
from .geometry_clock import geometry_mask
from .native_collocation import parse_orbit_timestamps, tile_bounds
from .orbit_grid_builder import grid_mapping, verify_catalog

PROJECT=Path(__file__).resolve().parents[2]


def require(value,message):
    if not value:raise ValueError(message)


def roi_occupancy(positions,native_shape,geometry_shape):
    """Native ROI centre counts for each exactly nested geometry footprint."""
    ny,nx=native_shape;gy,gx=geometry_shape
    require(ny%gy==0 and nx%gx==0,'Geometry must nest exactly in native grid')
    positions=np.asarray(positions,dtype=np.int64)
    require(np.all((positions>=0)&(positions<ny*nx)),'Native position outside tile')
    require(len(np.unique(positions))==len(positions),'Duplicate native positions')
    index=(positions//nx//(ny//gy))*gx+(positions%nx//(nx//gx))
    return np.bincount(index,minlength=gy*gx).reshape(gy,gx)


def pair_overlaps(geometry,stamps,occupancy,maximum_minutes):
    require(len(geometry)==len(stamps),'Geometry/timestamp dimension mismatch')
    require(tuple(geometry.shape[1:])==tuple(occupancy.shape),'Occupancy shape mismatch')
    rows=[]
    for i,(a,platform,token_a) in enumerate(stamps):
        for j in range(i+1,len(stamps)):
            b,p,token_b=stamps[j]
            minutes=abs((b-a).total_seconds())/60
            if p!=platform or minutes>maximum_minutes:continue
            overlap=int(occupancy[np.asarray(geometry[i],bool)&np.asarray(geometry[j],bool)].sum())
            rows.append({'platform':platform,'token_a':token_a,'token_b':token_b,
                         'delta_minutes':minutes,'overlap_native_positions':overlap})
    return rows


def support_counts(source,geometry,observed,excluded):
    source,geometry,observed,excluded=[np.asarray(x,bool) for x in (source,geometry,observed,excluded)]
    require(len({x.shape for x in (source,geometry,observed,excluded)})==1,'Support shape mismatch')
    require(not (geometry&~source).any(),'Geometry outside source')
    require(not (observed&~geometry).any(),'Retrieval outside geometry')
    valid=~excluded
    result={'source_absent':int((~source&valid).sum()),
            'source_present_geometry_absent':int((source&~geometry&valid).sum()),
            'geometry_present_retrieval_missing':int((geometry&~observed&valid).sum()),
            'observed':int((observed&valid).sum())}
    require(sum(result.values())==int(valid.sum()),'Support states do not partition domain')
    return {**result,'excluded':int(excluded.sum()),'total_cells':source.size}


def audit_tile(path,maximum_minutes):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        attrs=h.attributes();aod=h.select('Optical_Depth_055')
        count,ny,nx=aod.info()[2]  # Metadata only; no target array is decoded.
        stamps=parse_orbit_timestamps(attrs['Orbit_time_stamp'],count)
        require(int(attrs['Orbit_amount'])==count,'Orbit_amount mismatch')
        v,s=h.select('cosVZA'),h.select('cosSZA')
        geometry=geometry_mask(v.get(),v.attributes(),s.get(),s.attributes())
        require(geometry.shape[0]==count,'Geometry orbit dimension mismatch')
        positions,_,_=grid_mapping(tuple(tile_bounds(attrs['StructMetadata.0'])),(ny,nx))
        occupancy=roi_occupancy(positions,(ny,nx),geometry.shape[1:])
        pairs=pair_overlaps(geometry,stamps,occupancy,maximum_minutes)
        total=int(np.sum(geometry*occupancy[None,:,:],dtype=np.int64))
        tile=path.name.split('.')[2]
        return {'tile':tile,'native_roi_positions':len(positions),'orbit_records':count,
                'geometry_native_occurrences':total,'pairs':[{**x,'tile':tile} for x in pairs]}
    finally:h.end()


def audit_day(day,plan,out):
    start=time.monotonic();catalog=PROJECT/plan['source_catalog'];grid=PROJECT/plan['grid_source']/'days'/day
    files,identities=verify_catalog(day,catalog)
    record_path=grid/'manifest.json'
    require(sha256_file(record_path)==plan['grid_manifest_sha256'][day],'Grid manifest changed')
    record=json.loads(record_path.read_text())
    require(record['source_identities']==identities,'Grid and geometry source identities differ')
    support=grid/'daily_support.npz'
    require(sha256_file(support)==record['output_sha256']['daily_support.npz'],'Support checksum mismatch')
    with np.load(support,allow_pickle=False) as d:
        require(d['native_pixel_count'].shape==SHAPE,'Unexpected domain shape')
        counts=support_counts(d['native_pixel_count']>0,d['geometry_present'],d['retrieval_present'],d['spatial_exclusion'])
    tiles=[audit_tile(p,plan['maximum_pair_minutes']) for p in files]
    pairs=[x for t in tiles for x in t['pairs']]
    rows=pd.DataFrame(pairs,columns=['platform','token_a','token_b','delta_minutes','overlap_native_positions','tile'])
    rows.insert(0,'date',day);rows.to_parquet(out/'days'/f'{day}.parquet',index=False)
    thresholds={}
    for threshold in plan['threshold_minutes']:
        selected=rows[rows.delta_minutes<=threshold]
        thresholds[str(threshold)]={'tested_pairs':len(selected),'positive_pairs':int((selected.overlap_native_positions>0).sum()),
                                    'overlap_native_pair_occurrences':int(selected.overlap_native_positions.sum())}
    verify_catalog(day,catalog)
    result={'date':day,'signature':plan['signature'],'files':len(files),'orbit_records':sum(t['orbit_records'] for t in tiles),
            'geometry_native_occurrences':sum(t['geometry_native_occurrences'] for t in tiles),
            'support_counts':counts,'thresholds':thresholds,'source_identities':identities,
            'support_sha256':sha256_file(support),'pairs_sha256':sha256_file(out/'days'/f'{day}.parquet'),
            'seconds':time.monotonic()-start}
    atomic_json(out/'days'/f'{day}.json',result)
    return {k:v for k,v in result.items() if k!='source_identities'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design',type=Path,default=PROJECT/'config/pass_geometry_development_v1.json')
    parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--only-dates',nargs='+');a=parser.parse_args()
    d=json.loads(a.design.read_text());dates=sorted(a.only_dates or d['dates'])
    require(0<a.workers<=8,'Use one to eight workers')
    require(dates and len(set(dates))==len(dates) and set(dates)<=set(d['dates']),'Invalid audit dates')
    require(all(2003<=int(x[:4])<=2016 for x in d['dates']),'Development dates only')
    require(max(d['threshold_minutes'])<=d['maximum_pair_minutes'],'Uncomputed pair threshold')
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (out/'plan.json').exists(),'Use a fresh audit directory')
        code=['src/revision/pass_geometry_audit.py','src/revision/geometry_clock.py','src/revision/native_collocation.py',
              'src/revision/orbit_grid_builder.py','src/revision/time_alignment_experiment.py','src/revision/subdaily.py',
              'src/revision/build_daily_features.py',str(a.design.resolve().relative_to(PROJECT))]
        plan={**d,'dates':dates,'source_sha256':{p:sha256_file(PROJECT/p) for p in code},
              'catalog_manifest_sha256':sha256_file(PROJECT/d['source_catalog']/'manifest.json'),
              'grid_manifest_sha256':{day:sha256_file(PROJECT/d['grid_source']/'days'/day/'manifest.json') for day in dates}}
        plan['signature']=identity_hash(plan);atomic_json(out/'plan.json',plan);(out/'days').mkdir()
        state={'state':'running','started_utc':datetime.now(timezone.utc).isoformat(),'signature':plan['signature'],
               'completed_dates':[],'total_dates':len(dates),'workers':a.workers,'aod_qa_arrays_read':False,
               'final_test_values_opened':False,'model_fit_performed':False,'scientific_closure':False}
        atomic_json(out/'status.json',state);pool=None
        try:
            pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'))
            futures={pool.submit(audit_day,day,plan,out):day for day in dates};records=[]
            for future in as_completed(futures):
                record=future.result();records.append(record)
                state['completed_dates']=sorted(r['date'] for r in records)
                state['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',state)
                print(f"COMPLETE {record['date']} ({len(records)}/{len(dates)})",flush=True)
            for n,h in plan['source_sha256'].items():require(sha256_file(PROJECT/n)==h,'Audit code changed')
            require(sha256_file(PROJECT/d['source_catalog']/'manifest.json')==plan['catalog_manifest_sha256'],'Catalogue changed')
            totals={t:{k:sum(r['thresholds'][t][k] for r in records) for k in records[0]['thresholds'][t]} for t in records[0]['thresholds']}
            report={'state':'complete','signature':plan['signature'],'days':len(records),'thresholds':totals,
                    'geometry_native_occurrences':sum(r['geometry_native_occurrences'] for r in records),
                    'support_counts':{k:sum(r['support_counts'][k] for r in records) for k in records[0]['support_counts']},
                    'day_records_sha256':{r['date']:sha256_file(out/'days'/f"{r['date']}.json") for r in records},
                    'interpretation':d['overlap_definition'],'absent_geometry':d['absent_geometry'],
                    'aod_qa_arrays_read':False,'scientific_closure':False}
            atomic_json(out/'summary.json',report);state['state']='complete'
        except Exception as exc:
            state.update(state='failed',error=f'{type(exc).__name__}: {exc}')
            atomic_json(out/'status.json',state)
            raise
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)
            state['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',state)


if __name__=='__main__':main()
