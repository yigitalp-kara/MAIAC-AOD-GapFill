"""Verify geometry ownership and threshold sensitivity on native development files."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import fcntl
import json
import multiprocessing
from pathlib import Path
import numpy as np
from .build_daily_features import atomic_json,identity_hash,sha256_file
from .geometry_clock import geometry_mask
from .geometry_unique import geometry_unique
from .native_collocation import parse_orbit_timestamps,tile_bounds
from .orbit_grid_builder import grid_mapping,verify_catalog
from .pass_geometry_audit import roi_occupancy,pair_overlaps,require

PROJECT=Path(__file__).resolve().parents[2]


def audit_tile(path,thresholds):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        attrs=h.attributes();count,ny,nx=h.select('Optical_Depth_055').info()[2]
        stamps=parse_orbit_timestamps(attrs['Orbit_time_stamp'],count)
        view,sun=h.select('cosVZA'),h.select('cosSZA');v=view.get();s=sun.get()
        geometry=geometry_mask(v,view.attributes(),s,sun.attributes())
        va=view.attributes();cosine=(v.astype(float)-va.get('add_offset',0))*va['scale_factor']
        positions,_,_=grid_mapping(tuple(tile_bounds(attrs['StructMetadata.0'])),(ny,nx))
        weights=roi_occupancy(positions,(ny,nx),geometry.shape[1:]);results={};masks={}
        before=int(np.sum(geometry*weights[None],dtype=np.int64))
        for threshold in thresholds:
            kept,groups=geometry_unique(geometry,cosine,stamps,threshold);masks[threshold]=kept
            for g in groups:
                subset=g['indices']
                require(np.array_equal(kept[subset].any(axis=0),geometry[subset].any(axis=0)),'Geometry union changed')
                require((kept[subset].sum(axis=0)<=1).all(),'Duplicate geometry ownership')
            remaining=pair_overlaps(kept,stamps,weights,threshold)
            require(not any(r['overlap_native_positions'] for r in remaining),'Near-time overlap survives')
            after=int(np.sum(kept*weights[None],dtype=np.int64))
            results[str(threshold)]={'before_native_occurrences':before,'after_native_occurrences':after,
                'removed_native_occurrences':before-after,'groups':len(groups),
                'maximum_group_span_minutes':max((g['span_minutes'] for g in groups),default=0),
                'remaining_native_pair_overlap':sum(r['overlap_native_positions'] for r in remaining)}
        reference=masks[max(thresholds)]
        for threshold in thresholds:
            results[str(threshold)]['ownership_changes_vs_maximum_native_occurrences']=int(np.sum((masks[threshold]!=reference)*weights[None],dtype=np.int64))
        return results
    finally:h.end()


def audit_day(day,plan,out):
    files,identities=verify_catalog(day,PROJECT/plan['source_catalog'])
    original=PROJECT/plan['pair_audit']/'days'/f'{day}.json'
    require(sha256_file(original)==plan['pair_records_sha256'][day],'Pair audit record changed')
    old=json.loads(original.read_text());require(identities==old['source_identities'],'Source identities differ')
    rows=[audit_tile(p,plan['threshold_minutes']) for p in files];combined={}
    for t in rows[0]:
        combined[t]={k:(max(r[t][k] for r in rows) if k=='maximum_group_span_minutes' else sum(r[t][k] for r in rows)) for k in rows[0][t]}
        require(combined[t]['before_native_occurrences']==old['geometry_native_occurrences'],'Native geometry counts differ from independent pair audit')
    verify_catalog(day,PROJECT/plan['source_catalog'])
    result={'date':day,'signature':plan['signature'],'files':len(files),'thresholds':combined,
            'source_identity_verified':True,'geometry_and_pair_invariants_passed':True}
    atomic_json(out/'days'/f'{day}.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,default=PROJECT/'config/geometry_unique_development_v1.json')
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--only-dates',nargs='+');a=p.parse_args()
    d=json.loads(a.design.read_text());dates=sorted(a.only_dates or d['dates'])
    require(dates and len(set(dates))==len(dates) and set(dates)<=set(d['dates']),'Invalid audit dates')
    require(all(2003<=int(x[:4])<=2016 for x in d['dates']),'Development dates only');require(0<a.workers<=8,'Invalid worker count')
    source=PROJECT/d['pair_audit'];state=json.loads((source/'status.json').read_text())
    require(state['state']=='complete','Complete pair audit required')
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);require(not (out/'plan.json').exists(),'Use fresh output directory')
        code=['src/revision/geometry_unique.py','src/revision/geometry_unique_audit.py','src/revision/pass_geometry_audit.py',
              'src/revision/geometry_clock.py','src/revision/orbit_grid_builder.py','src/revision/native_collocation.py',
              'src/revision/time_alignment_experiment.py','src/revision/subdaily.py','src/revision/build_daily_features.py',str(a.design.resolve().relative_to(PROJECT))]
        plan={**d,'dates':dates,'source_sha256':{n:sha256_file(PROJECT/n) for n in code},
              'pair_records_sha256':{day:sha256_file(source/'days'/f'{day}.json') for day in dates}}
        plan['signature']=identity_hash(plan);atomic_json(out/'plan.json',plan);(out/'days').mkdir()
        status={'state':'running','signature':plan['signature'],'completed_dates':[],'total_dates':len(dates),
                'workers':a.workers,'aod_qa_arrays_read':False,'model_fit_performed':False,'scientific_closure':False,
                'started_utc':datetime.now(timezone.utc).isoformat()}
        atomic_json(out/'status.json',status);pool=None
        try:
            pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'));rows=[]
            futures=[pool.submit(audit_day,day,plan,out) for day in dates]
            for future in as_completed(futures):
                record=future.result();rows.append(record);status['completed_dates']=sorted(r['date'] for r in rows)
                status['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',status)
                print(f"COMPLETE {record['date']} ({len(rows)}/{len(dates)})",flush=True)
            require(all(sha256_file(PROJECT/n)==h for n,h in plan['source_sha256'].items()),'Source changed')
            totals={t:{k:(max(r['thresholds'][t][k] for r in rows) if k=='maximum_group_span_minutes' else sum(r['thresholds'][t][k] for r in rows)) for k in rows[0]['thresholds'][t]} for t in rows[0]['thresholds']}
            summary={'state':'complete','signature':plan['signature'],'days':len(rows),'thresholds':totals,
                     'day_records_sha256':{r['date']:sha256_file(out/'days'/f"{r['date']}.json") for r in rows},
                     'all_geometry_invariants_passed':True,'aod_qa_arrays_read':False,'scientific_closure':False,
                     'remaining':'Native QA/retrieval availability impact, station/grid recheck and streaming sample integration before fit.'}
            atomic_json(out/'summary.json',summary);status['state']='complete'
        except Exception as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}');atomic_json(out/'status.json',status);raise
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)
            status['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',status)


if __name__=='__main__':main()
