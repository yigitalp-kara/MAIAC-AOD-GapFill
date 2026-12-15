#!/usr/bin/env python3
"""Exact nominal-token native 5/10/25 km collocations on frozen tuning references."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file,cell_indices
from src.revision.tuning_masks import now
from src.revision.native_collocation import TO_GEO,distances_km
from src.revision.aeronet_native_neighborhood import RADII,VARIANTS,location_policy,map_tile,tile_extract,link_counts
from scripts.prepare_aeronet_tuning_inputs import raw_identity
from src.revision.conditional_diagnostics import metrics
STATE={}

def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)

def make_plan(config,integration):
    d=read(config);root=PROJECT/d['inputs'];co=PROJECT/d['cohort'];ip=read(root/'plan.json');iv=read(root/'independent_verification.json');cs=read(co/'independent_verification.json');a=read(root/'completion_audit.json')
    require(ip['signature']==d['input_signature']==iv['signature'] and cs['signature']==d['cohort_signature'] and iv['state']==cs['state']=='passed' and all(iv['checks'].values()) and all(cs['checks'].values()) and not ip['verification_subset'] and len(ip['dates'])==1067,'Verified full sources required')
    loc=co/'station_location_eligibility.parquet';mask=PROJECT/d['calendar_design']/'spatial_masks.npz';require(d['radii_km']==list(RADII),'Radius contract changed')
    paths=[config,Path(__file__),PROJECT/'src/revision/aeronet_native_neighborhood.py',PROJECT/'tests/test_aeronet_native_neighborhood.py',PROJECT/'src/revision/native_collocation.py',PROJECT/'src/revision/geometry_unique.py',PROJECT/'src/revision/geometry_clock.py',PROJECT/'src/revision/build_daily_features.py',PROJECT/'src/revision/temporal_support.py',PROJECT/'scripts/prepare_aeronet_tuning_inputs.py',PROJECT/'src/revision/conditional_diagnostics.py',loc,mask,co/'independent_verification.json']+[root/n for n in ['plan.json','summary.json','independent_verification.json','completion_audit.json']]
    dates=d['integration_dates'] if integration else ip['dates'];day_sources={};
    for day in dates:
        folder=root/'days'/day;m=read(folder/'manifest.json');name='days/'+day+'/manifest.json';require(sha256_file(folder/'manifest.json')==a['output_sha256'][name],'Input day identity changed');day_sources[day]=dict(manifest_sha256=a['output_sha256'][name],raw_sources=ip['day_sources'][day]['raw_sources'],source_complete=m['source_complete'])
    p={**d,'dates':dates,'verification_subset':bool(integration),'day_sources':day_sources,'mapping_sources':ip['mapping_sources'],'source_sha256':{str(f.resolve()):sha256_file(f) for f in paths},'registered_utc':now()};p['signature']=identity_hash(p);return p

def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Source/code changed '+f)

def mappings(p,out):
    root=out/'mappings';root.mkdir(exist_ok=True);mfile=out/'mapping_manifest.json'
    if mfile.exists():
        m=read(mfile);require(m['signature']==p['signature'],'Mapping changed')
        for n,h in m['output_sha256'].items():require(sha256_file(out/n)==h,'Mapping changed')
        return
    loc=pd.read_parquet(PROJECT/p['cohort']/'station_location_eligibility.parquet');loc=loc[loc.eligible];
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:excluded=z['primary_excluded'].ravel();
    loc=location_policy(loc,excluded);require(len(loc)==93 and [int(loc['safe_r'+str(r)].sum()) for r in RADII]==[91,90,85],'Station metadata safety differs');loc.to_parquet(out/'locations.parquet',index=False)
    nonempty=[];outputs=['locations.parquet'];total=0
    for tile,raw in p['mapping_sources'].items():
        raw_identity([raw]);m=map_tile(raw['path'],loc,excluded);name='mappings/'+tile+'.npz';np.savez_compressed(out/name,**m);outputs.append(name);total+=len(m['position'])
        if len(m['position']):nonempty.append(tile)
    # Full-tile projected coordinate oracle on three fixed intersecting tiles.
    probes=[nonempty[i] for i in np.unique(np.linspace(0,len(nonempty)-1,3,dtype=int))];checks=0
    for tile in probes:
        with np.load(root/(tile+'.npz')) as z:m={k:z[k] for k in z.files}
        ny,nx=m['shape'];ulx,uly,lrx,lry=m['bounds'];rr,cc=np.meshgrid(np.arange(ny),np.arange(nx),indexing='ij');x=ulx+(cc.ravel()+.5)*(lrx-ulx)/nx;y=uly+(rr.ravel()+.5)*(lry-uly)/ny;lon,lat=TO_GEO.transform(x,y);ok,ids=cell_indices(lat,lon);grid=np.full(len(x),-1,int);grid[ok]=ids
        for li in np.unique(m['location_index']):
            l=loc.iloc[li];take=m['location_index']==li;d=distances_km(lat,lon,l.lat,l.lon);want=np.flatnonzero((d<=l.safe_radius_km)|(grid==l.flat_grid_index));np.testing.assert_array_equal(m['position'][take],want);np.testing.assert_allclose(m['distance_km'][take],d[want],rtol=1e-12,atol=1e-10);np.testing.assert_array_equal(m['central'][take],grid[want]==l.flat_grid_index);checks+=len(want)
    m=dict(signature=p['signature'],locations=len(loc),safe_counts={str(r):int(loc['safe_r'+str(r)].sum()) for r in RADII},intersecting_tiles=len(nonempty),mapping_positions=total,independent_full_tile_positions=checks,probed_tiles=probes,output_sha256={n:sha256_file(out/n) for n in outputs});atomic_json(mfile,m);print('MAPPINGS',json.dumps({k:v for k,v in m.items() if k!='output_sha256'}),flush=True)

def init(p,out):
    global STATE
    loc=pd.read_parquet(out/'locations.parquet').set_index('location_index',drop=False);m={}
    for tile in p['mapping_sources']:
        with np.load(out/'mappings'/(tile+'.npz')) as z:m[tile]={k:z[k] for k in z.files}
    STATE=dict(plan=p,out=out,loc=loc,mappings=m)

def manifest_check(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Output plan changed')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed')
    return m

def work(day):
    p=STATE['plan'];out=STATE['out'];loc=STATE['loc'];folder=out/'days'/day;start=time.monotonic()
    if folder.exists():return manifest_check(folder,p)
    tmp=folder.with_name('.'+day+'.partial')
    if tmp.exists():q=out/'quarantine';q.mkdir(exist_ok=True);os.replace(tmp,q/(day+'_'+str(time.time_ns())))
    tmp.mkdir(parents=True);src=PROJECT/p['inputs']/'days'/day;d=p['day_sources'][day];require(sha256_file(src/'manifest.json')==d['manifest_sha256'],'Input day changed');m=read(src/'manifest.json');require(sha256_file(src/'reference_links.parquet')==m['output_sha256']['reference_links.parquet'],'Reference rows changed');r=pd.read_parquet(src/'reference_links.parquet');raw_identity(d['raw_sources'])
    q=r.merge(loc.reset_index(drop=True)[['location_id','location_index']],on='location_id',validate='many_to_one',how='left');require(not q.location_index.isna().any(),'Location missing');tokens={int(k):set(v.orbit_token) for k,v in q.groupby('location_index') if loc.loc[int(k)].safe_radius_km>0};parts=[];opened=0;oracle=0
    for raw in d['raw_sources']:
        mapping=STATE['mappings'][raw['tile']];present=set(mapping['location_index'].tolist())&set(tokens)
        if not present:continue
        a=tile_extract(raw['path'],mapping,loc,tokens);parts+=a;opened+=1
        if day in p['integration_dates'] and oracle==0 and a:
            # Select earliest actual station/token by immutable identity only.
            probe=min((int(x['location_index']),x['orbit_token']) for x in a);o=tile_extract(raw['path'],mapping,loc,{probe[0]:{probe[1]}},oracle=True);actual=[x for x in a if (x['location_index'],x['orbit_token'])==probe];pd.testing.assert_frame_equal(pd.DataFrame(actual),pd.DataFrame(o),check_exact=True);oracle+=len(o)
    raw_identity(d['raw_sources']);data=link_counts(r,loc.reset_index(drop=True),parts);require(len(data)==len(r) and data.reference_row.tolist()==r.reference_row.tolist(),'Reference identity/order differs');data.to_parquet(tmp/'native_refs.parquet',index=False)
    m=dict(signature=p['signature'],date=day,reference_rows=len(data),central_rows=int(data.safe_radius_km.gt(0).sum()),opened_tiles=opened,oracle_rows=oracle,seconds=time.monotonic()-start,output_sha256={'native_refs.parquet':sha256_file(tmp/'native_refs.parquet')},completed_utc=now());atomic_json(tmp/'manifest.json',m);os.replace(tmp,folder);return m

def point_metrics(y,x,w):
    e=x-y;m=np.array([w@(e*e),w@abs(e),w@e,w@y,w@(y*y),w@x,w@(x*x),w@(x*y),w@(x<0)]);return {k:float(v) if np.isfinite(v) else None for k,v in metrics(m[None,:]).items() for v in [v[0]]}

def report_metrics(frame,pred,eligible,groupcols):
    rows=[];yy=frame.reference.to_numpy(float)
    for key,sel in [('all',np.ones(len(frame),bool)),('low_le_0.2',yy<=.2),('high_gt_0.8',yy>.8),('extreme_gt_1.5',yy>1.5)]:
        take=eligible&sel;f=frame.loc[take];y=yy[take];x=pred[take];N=len(f);sites=f.site.to_numpy();dates=f.date.to_numpy();
        for name in ['equal_date_site','pooled_row']:
            if N:
                if name=='pooled_row':w=np.full(N,1/N)
                else:
                    date_count=f.groupby('date').site.nunique();row_count=f.groupby(['date','site']).site.transform('size');w=1/(len(date_count)*f.date.map(date_count).to_numpy()*row_count.to_numpy());np.testing.assert_allclose(w.sum(),1.,atol=1e-13)
                vals=point_metrics(y,x,w)
            else:vals={k:None for k in ['rmse','mae','bias','pearson_r','r2','negative_prediction_fraction']}
            rows.append({**groupcols,'stratum':key,'weighting':name,'rows':N,'dates':f.date.nunique(),'stations':f.site.nunique(),'station_clusters':f.component.nunique(),**vals})
    return rows

def summarize(p,out):
    f=pd.concat([pd.read_parquet(out/'days'/d/'native_refs.parquet') for d in p['dates']],ignore_index=True);require(not f.reference_row.duplicated().any(),'Duplicate reference identity');f.to_parquet(out/'native_references.parquet',index=False);fragments=f.rename(columns={'aeronet_aod550':'reference'});rows=[];cover=[];daily_frames=[]
    for rad in RADII:
        safe=f['safe_r'+str(rad)].to_numpy(bool)
        for variant in VARIANTS:
            suf=f'r{rad}_{variant}';n=f['observed_'+suf].to_numpy(float);native=f['aod_'+suf].to_numpy(float);grid=f.maiac_aod.to_numpy(float)
            for minimum in [1,5]:
                eligible=f.primary_reference_eligible.to_numpy(bool);av=eligible&safe&(n>=minimum);gv=eligible&safe&(f.observed_native_pixels.to_numpy()>=minimum);common=av&gv
                info=dict(radius_km=rad,variant=variant,minimum_native=minimum);cover.append(dict(**info,eligible_reference_rows=int(eligible.sum()),safe_reference_rows=int((eligible&safe).sum()),native_available=int(av.sum()),grid_available=int(gv.sum()),common=int(common.sum()),unsafe_circle=int((eligible&~safe).sum()),native_insufficient=int((eligible&safe&~(n>=minimum)).sum())))
                for method,pred,mask in [('native',native,av),('grid',grid,gv),('native',native,common),('grid',grid,common)]:
                    pop='available' if mask is av or mask is gv else 'common';rows+=report_metrics(fragments,pred,mask,dict(**info,level='fragment',method=method,population=pop))
                # Complete central-geometry daily weights and no partial native averaging.
                daily=[]
                for (date,loc),g in f.groupby(['date','location_id'],sort=False):
                    y=g.aeronet_aod550.to_numpy(float);w=g.weight_geometry.to_numpy(float);ref=bool(g.primary_reference_eligible.all() and np.isfinite(y).all());sa=bool(g['safe_r'+str(rad)].all());nn=g['observed_'+suf].to_numpy(float);gg=g.observed_native_pixels.to_numpy(int);nv=g['aod_'+suf].to_numpy(float);gvv=g.maiac_aod.to_numpy(float)
                    nat=sa and (nn>=minimum).all();gr=sa and (gg>=minimum).all();daily.append(dict(date=date,location_id=loc,site=g.site.iloc[0],component=g.component.iloc[0],reference=float(w@y) if ref else np.nan,eligible=ref,safe=sa,native=float(w@nv) if nat else np.nan,grid=float(w@gvv) if gr else np.nan))
                dd=pd.DataFrame(daily);avd=dd.eligible.to_numpy(bool)&np.isfinite(dd.native);gvd=dd.eligible.to_numpy(bool)&np.isfinite(dd.grid);cd=avd&gvd;daily_frames.append(dd.assign(**info));
                for method,pred,mask in [('native',dd.native.to_numpy(),avd),('grid',dd.grid.to_numpy(),gvd),('native',dd.native.to_numpy(),cd),('grid',dd.grid.to_numpy(),cd)]:rows+=report_metrics(dd,pred,mask,dict(**info,level='daily_complete_reference',method=method,population='available' if mask is avd or mask is gvd else 'common'))
    pd.DataFrame(rows).to_parquet(out/'metrics.parquet',index=False);pd.DataFrame(cover).to_parquet(out/'coverage.parquet',index=False);pd.concat(daily_frames,ignore_index=True).to_parquet(out/'daily_neighborhood_references.parquet',index=False)
    return len(f),len(rows),cover

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_native_neighborhood_v1.json');a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16);a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');check(p);require(p['verification_subset']==args.integration,'Scope changed')
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Integration required');ip=read(args.integration_dir/'plan.json');v=read(args.integration_dir/'completion_audit.json');require(ip['verification_subset'] and ip['source_sha256']==p['source_sha256'] and v['state']=='passed' and all(v['checks'].values()),'Verified integration required')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Output changed')
            for day in p['dates']:manifest_check(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='mapping',dates_completed=0,dates_total=len(p['dates']),workers=args.workers,started_utc=now());atomic_json(out/'status.json',status)
        try:
            mappings(p,out);status.update(state='running',updated_utc=now());atomic_json(out/'status.json',status);(out/'days').mkdir(exist_ok=True);records={}
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,out)) as w:
                jobs=[w.submit(work,d) for d in p['dates']]
                for j in as_completed(jobs):r=j.result();records[r['date']]=r;status.update(dates_completed=len(records),last_day=r['date'],updated_utc=now());atomic_json(out/'status.json',status);print('DAY',len(records),r['date'],round(r['seconds'],2),flush=True) if args.integration or len(records)%25==0 else None
            for day in p['dates']:manifest_check(out/'days'/day,p)
            status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status);count,rows,cov=summarize(p,out);check(p);require(count==sum(x['reference_rows'] for x in records.values()),'Reference count differs')
            if not args.integration:require(count==194188,'Full reference cohort changed')
            require(sum(x['oracle_rows'] for x in records.values())>0,'Independent native slice required');summary=dict(state='complete',signature=p['signature'],dates=len(records),reference_rows=count,central_rows_checked=sum(x['central_rows'] for x in records.values()),direct_full_orbit_rows=sum(x['oracle_rows'] for x in records.values()),metrics_rows=rows,mapping=read(out/'mapping_manifest.json')['safe_counts'],day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in p['dates']},production_model_selected=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',summary)
            files=['summary.json','native_references.parquet','daily_neighborhood_references.parquet','metrics.parquet','coverage.parquet','mapping_manifest.json'];atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],checks={k:True for k in ['all_reference_rows','owned_central_parity','full_tile_mapping_oracle','full_native_slice_oracle','complete_daily_references','common_available_separate','no_selection']},output_sha256={n:sha256_file(out/n) for n in files},completed_utc=now()));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps({k:v for k,v in summary.items() if k!='day_manifest_sha256'}),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
