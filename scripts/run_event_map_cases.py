#!/usr/bin/env python3
"""Tuning-only production-style event composites with common geometry and exclusions."""
import argparse, os, time, json, sys, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision.build_daily_features import LAT,LON,SHAPE,sha256_file,atomic_json
from src.revision.streaming_samples import tile_unique_fragments
from src.revision.orbit_grid_builder import finalize_fragment,add_features
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.full_development import check_sources
from src.revision.fusion_numerics import support_rows,collapse_support,kernel_moments,support_weight,blend
from src.revision.temporal_support import token_indices
from src.revision.rf_stage_b import predict_factorial
from controlled_cost_worker import model_loader,kernel_args
from src.revision.aeronet_fragment_scores import forest_id
from src.revision.tuning_masks import now
def read(p):return json.loads(Path(p).read_text())
def require(v,m):
    if not v:raise ValueError(m)
def checked(root,day,files):
    summary=read(root/'summary.json'); folder=root/'days'/day;m=read(folder/'manifest.json')
    require(sha256_file(folder/'manifest.json')==summary['day_manifest_sha256'][day],'Manifest differs '+str(root))
    for f in files:require(sha256_file(folder/f)==m['output_sha256'][f],'File differs '+str(folder/f))
    return folder
def worker(conf,case,out):
    start=time.monotonic();day=case['date'];d=out/'cases'/day
    if (d/'manifest.json').exists():
        m=read(d/'manifest.json')
        require(all(sha256_file(d/k)==h for k,h in m['output_sha256'].items()),'Case output changed');return m
    d.mkdir(parents=True,exist_ok=False)
    ev=read(PROJECT/conf['catalogue']/'plan.json');require(day in ev['windows'] and ev['windows'][day]['core'],'Not documented core date')
    cost_plan=read(PROJECT/conf['cost']/'plan.json');cp=read(PROJECT/cost_plan['case_root']/'plan.json')
    cal=PROJECT/cp['calendar_design'];target=checked(PROJECT/conf['target_source'],day,['fragment_support.npz','daily_support.npz','targets.parquet','weather.parquet'])
    require(read(target/'manifest.json')['source_complete'],'Source incomplete')
    inn=checked(PROJECT/conf['innovation_source'],day,['innovations.parquet'])
    feature=checked(PROJECT/cp['feature_source'],day,['features.parquet'])
    with np.load(cal/'spatial_masks.npz',allow_pickle=False) as z: excluded=z['primary_excluded'].ravel().astype(bool)
    yy=np.flatnonzero((LAT>=case['region'][0])&(LAT<case['region'][1]));xx=np.flatnonzero((LON>=case['region'][2])&(LON<case['region'][3]))
    allowed_cells=(yy[:,None]*len(LON)+xx[None,:]).ravel()
    qlookup=np.full(np.prod(SHAPE),-1,dtype='i4');qlookup[allowed_cells]=np.arange(len(allowed_cells))
    N=len(allowed_cells);shape=(len(yy),len(xx));dense_allowed=~excluded[allowed_cells]
    # Independent raw reconstruction follows frozen native ownership; crop fragments after ownership.
    cols=['path','tile','size','mtime_ns','processing','source_root']
    source=pd.read_parquet(cal/'source_files.parquet',filters=[('date','=',day)]).sort_values('path')
    sources=source[cols].to_dict('records');check_sources(sources)
    pieces=[]
    for r in sources:
        ps,*_=tile_unique_fragments(Path(r['path']),30)
        for f in ps:
            crop=qlookup[f.flat_grid_index.to_numpy(int)]>=0
            if crop.any():pieces.append(f.loc[crop].copy())
    check_sources(sources);require(pieces,'No crop geometry')
    merged=pd.concat(pieces,ignore_index=True);del pieces
    frames={}
    for token,rows in merged.groupby('orbit_token',sort=True):
        f=finalize_fragment(rows,excluded);f['orbit_token']=token;frames[token]=f
    del merged
    # Compare the raw rebuild to all frozen grid and observed targets in the crop.
    with np.load(target/'fragment_support.npz',allow_pickle=False) as z:
        tokens=z['tokens'].tolist()
        for i,t in enumerate(tokens):
            geom=np.unpackbits(z['geometry'][i],count=np.prod(SHAPE),bitorder='little').astype(bool)[allowed_cells]
            obs=np.unpackbits(z['observed'][i],count=np.prod(SHAPE),bitorder='little').astype(bool)[allowed_cells]
            f=frames.get(t);v=np.zeros(N,bool);o=v.copy()
            if f is not None:
                k=qlookup[f.flat_grid_index.to_numpy(int)];v[k]=True;o[k]=f.observed_native_pixels.to_numpy()>0
            np.testing.assert_array_equal(v,geom);np.testing.assert_array_equal(o,obs)
    require(set(frames)<=set(tokens),'Unknown raw token')
    all_target=pd.read_parquet(target/'targets.parquet');s=pd.read_parquet(inn/'innovations.parquet')
    np.testing.assert_array_equal(s.source_row,np.arange(len(all_target)))
    np.testing.assert_allclose(s.innovation,all_target.maiac_aod.to_numpy('f8')-s.cams_aod550.to_numpy('f8'),rtol=0,atol=0)
    all_target['cams_aod550']=s.cams_aod550.to_numpy()
    del s
    crop=all_target[qlookup[all_target.flat_grid_index.to_numpy(int)]>=0]
    obscols=['orbit_token','flat_grid_index','maiac_aod','geometry_native_pixels','observed_native_pixels']
    rfraw=pd.concat([f[f.maiac_aod.notna()][obscols] for f in frames.values()],ignore_index=True).sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    crop=crop[obscols].sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    pd.testing.assert_frame_equal(rfraw,crop,check_dtype=False,check_exact=True)
    oldfeat=pd.read_parquet(feature/'features.parquet',columns=['orbit_token','flat_grid_index']+cp['feature_names'])
    oldfeat=oldfeat[qlookup[oldfeat.flat_grid_index.to_numpy(int)]>=0]
    # Load only three fixed RF backgrounds. No refit.
    byid={forest_id(m):m for m in cp['models']}
    mids=conf['model_ids'][:3]
    models={k:model_loader(byid[k])[:2] for k in mids}
    reader=SubdailyReader(load_sources(PROJECT/cp['acquisition_manifest'],PROJECT/cp['acquisition_completion']),PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=96)
    names=['cams_unblended','cams_filler']+conf['model_ids']
    sums={k:np.zeros(N) for k in names};rawsum=np.zeros(N);rawden=np.zeros(N,dtype='i8');den=np.zeros(N,dtype='i8');miss=np.zeros(N,dtype='i8');ncheck=0;used=0
    mask=np.zeros(np.prod(SHAPE)//8,dtype='u1')
    try:
        for token,f0 in frames.items():
            f=f0[~excluded[f0.flat_grid_index.to_numpy(int)]].copy()
            if not len(f):continue
            f,prov=add_features(f,token,reader);X=f[cp['feature_names']].to_numpy('f4')
            require(np.isfinite(X).all(),'Nonfinite required predictors')
            common=f[['orbit_token','flat_grid_index']+cp['feature_names']].merge(oldfeat,on=['orbit_token','flat_grid_index'],suffixes=('_new','_old'),validate='one_to_one')
            for k in cp['feature_names']:np.testing.assert_array_equal(common[k+'_new'],common[k+'_old'])
            ncheck+=len(common)
            idx=qlookup[f.flat_grid_index.to_numpy(int)];weight=f.geometry_native_pixels.to_numpy('i8');obs=f.observed_native_pixels.to_numpy()>0;maiac=f.maiac_aod.to_numpy('f8');cams=f.cams_aod550.to_numpy('f8');require(np.array_equal(obs,np.isfinite(maiac)),'Raw ownership/validity mismatch')
            den[idx]+=weight;miss[idx[~obs]]+=weight[~obs];rawsum[idx[obs]]+=weight[obs]*maiac[obs];rawden[idx[obs]]+=weight[obs]
            sums['cams_unblended'][idx]+=weight*cams
            for key in names[1:]:sums[key][idx[obs]]+=weight[obs]*maiac[obs]
            if not (~obs).any():continue
            q=f[~obs];cq=cams[~obs];x=X[~obs,:];wi=weight[~obs];qi=idx[~obs]
            b={}
            for k,(model,meta) in models.items():
                b[k]=predict_factorial(model,x,cq,meta['input_feature_indices'],meta['target_definition'])
                require(np.isfinite(b[k]).all(),'RF missing prediction')
            selected=[tokens[j] for j in token_indices(tokens,token,30)]
            source=all_target[all_target.orbit_token.isin(selected)]
            support=collapse_support(support_rows(source,selected,token,mask,~excluded,30,1))
            m20=kernel_moments(*kernel_args(q,support),20,1);m40=kernel_moments(*kernel_args(q,support),40,1)
            w20=support_weight(m20,20,1.75,1.);w40=support_weight(m40,40,1.75,.1)
            vals={**b,'cams_filler':cq,conf['model_ids'][3]:blend(b[mids[1]],cq,m40,w40),conf['model_ids'][4]:blend(b[mids[2]],cq,m40,w40),conf['model_ids'][5]:blend(cq,cq,m20,w20,spatial_only=True)}
            require(set(vals)==set(names[1:]),'Map recipe mismatch')
            for key,v in vals.items():
                require(np.isfinite(v).all(),'Nonfinite fill');sums[key][qi]+=wi*v
            used+=len(q);print(day,token,'query',len(q),flush=True)
    finally: reader.close()
    require(ncheck>0,'No predictor overlap')
    require(np.array_equal(rawden+miss,den),'Daily denominator disagreement')
    # For all geometry-complete raw cells, every filler equals the raw value exactly.
    arrays={k:np.divide(v,den,out=np.full(N,np.nan),where=den>0).reshape(shape) for k,v in sums.items()}
    raw=np.divide(rawsum,rawden,out=np.full(N,np.nan),where=rawden>0)
    no_gap=(den>0)&(miss==0)
    for k in names[1:]:
        np.testing.assert_array_equal(arrays[k].ravel()[no_gap],raw[no_gap])
        require(np.array_equal(np.isfinite(arrays[k].ravel()),den>0),'Incomplete daily product')
    # Daily support union must match frozen allowed geometry and retrieval unions.
    with np.load(target/'daily_support.npz') as z:
        np.testing.assert_array_equal(den>0,z['geometry_present'].ravel()[allowed_cells]&dense_allowed)
        np.testing.assert_array_equal(rawden>0,z['retrieval_present'].ravel()[allowed_cells]&dense_allowed)
    arrays.update(raw_observed_partial=raw.reshape(shape),geometry_weight=den.reshape(shape),observed_geometry_weight=rawden.reshape(shape),missing_geometry_weight=miss.reshape(shape),excluded=(~dense_allowed).reshape(shape),lat=LAT[yy],lon=LON[xx])
    np.savez_compressed(d/'maps.npz',**arrays)
    m=dict(date=day,label=case['label'],region=case['region'],rows=shape[0],columns=shape[1],raw_observed_fragments=len(rfraw),observed_feature_parity_rows=ncheck,missing_fragments=used,geometry_cells=int((den>0).sum()),fully_observed_cells=int(no_gap.sum()),gap_cells=int((miss>0).sum()),excluded_cells=int((~dense_allowed).sum()),seconds=time.monotonic()-start,checks=['all_raw_observed_fragments_exact','full_cropped_geometry_bitmaps','frozen_feature_overlap','observed_unchanged_on_complete_cells','missing_weights_and_daily_geometry_union','all_geometry_complete_predictions'],production_model_selected=False,calibration_or_final_values_opened=False,output_sha256={'maps.npz':sha256_file(d/'maps.npz')})
    atomic_json(d/'manifest.json',m);return m
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=3);args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True);(out/'cases').mkdir(exist_ok=True)
    cfg=PROJECT/'config/event_map_cases_v1.json';conf=read(cfg)
    require(read(PROJECT/conf['catalogue']/'status.json')['state']=='complete_and_audited','Event catalogue not audited')
    require(read(PROJECT/conf['cost']/'independent_verification.json')['state']=='passed','Cost source not independently verified')
    cp=read(PROJECT/conf['cost']/'plan.json')
    plan={**conf,'config_sha256':sha256_file(cfg),'code_sha256':sha256_file(Path(__file__)),'event_plan_sha256':sha256_file(PROJECT/conf['catalogue']/'plan.json'),'cost_plan_sha256':sha256_file(PROJECT/conf['cost']/'plan.json'),'cost_cases_plan_sha256':sha256_file(PROJECT/cp['case_root']/'plan.json')}
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Plan changed')
    else:atomic_json(out/'plan.json',plan)
    status=dict(state='running',cases_total=len(conf['cases']),cases_completed=0,started_utc=now());atomic_json(out/'status.json',status)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(worker,conf,c,out):c for c in conf['cases']};results=[]
            for f in as_completed(futures):
                r=f.result();results.append(r);status.update(cases_completed=len(results),last_date=r['date'],updated_utc=now());atomic_json(out/'status.json',status);print('CASE COMPLETE',r['date'],r['seconds'],flush=True)
        summary=dict(state='complete_and_audited',records=sorted(results,key=lambda x:x['date']),production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',summary);status.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',status)
    except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
