#!/usr/bin/env python3
"""Independent daily product cohort, arithmetic and period report verification."""
import argparse,sys,subprocess,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_aeronet_daily_scores_v2 import read,require,check,manifest_check,oracle_moments


def verify_context(root,p,pool,n):
    root=Path(root);N=len(p['candidate_ids']);T=len(p['tasks']);G=len(p['strata']);periods=p['periods'];name=pool+'_n'+str(n)
    b=np.zeros((8,T,G,N,9));s=np.zeros_like(b);rb=np.zeros((8,G,1,9));rs=np.zeros_like(rb);cn=np.zeros((8,T,G),int);nd=np.zeros_like(cn)
    names={(a,t,g):{k:set() for k in ['sites','locations','clusters']} for a in range(8) for t in range(T) for g in range(G)};checked=0;moments=0
    with np.load(PROJECT/p['spatial_masks'],allow_pickle=False) as z:
        keep=~z['primary_excluded'].ravel()
        if pool!='primary':keep &= z[pool+'_validation'].ravel()
    for date in p['dates']:
        f=root/'days'/date;sf=PROJECT/p['inputs']/'days'/date;sm=read(sf/'manifest.json');require(sha256_file(sf/'manifest.json')==p['day_sources'][date]['inputs'],'Source identity changed')
        require(sha256_file(sf/'daily_references.parquet')==sm['output_sha256']['daily_references.parquet'],'Daily source change')
        exp=pd.read_parquet(sf/'daily_references.parquet');exp=exp.loc[keep[exp.flat_grid_index.to_numpy(int)]].reset_index(drop=True)
        d=pd.read_parquet(f/(pool+'_daily_identity.parquet'));pd.testing.assert_frame_equal(d,exp,check_exact=True)
        c=pd.read_parquet(f/'coverage.parquet');c=c[c.pool.eq(pool)&c.minimum_native.eq(n)].reset_index(drop=True)
        with np.load(f/(name+'_daily.npz'),allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        y=d.aeronet_aod550_geometry.to_numpy(float);eligible=d.primary_reference_eligible.to_numpy(bool);missing=d['actual_gap_n'+str(n)+'_fragments'].to_numpy(int);geom=d.geometry_fragments.to_numpy(int);raw_complete=d['raw_maiac_complete_n'+str(n)].to_numpy(bool)
        np.testing.assert_allclose(arrays['reference'],y,rtol=1e-12,atol=1e-13,equal_nan=True)
        require(arrays['product'].shape==arrays['masked'].shape==(N,len(d)),'Daily output dimensions differ')
        for x in ['product','masked']:require(np.isfinite(arrays[x][:,geom>0]).all() and np.isnan(arrays[x][:,geom==0]).all(),'Missing day prediction policy differs')
        require(np.isfinite(arrays['raw'][raw_complete]).all() and np.isnan(arrays['raw'][~raw_complete]).all(),'Raw complete policy differs')
        np.testing.assert_allclose(arrays['product'][:-2,raw_complete],np.broadcast_to(arrays['raw'][raw_complete],arrays['product'][:-2,raw_complete].shape),rtol=1e-13,atol=1e-13)
        np.testing.assert_array_equal(arrays['product'][-2:],arrays['masked'][-2:])
        groups=np.array([np.ones(len(y),bool),y<=.2,(y>.2)&(y<=.5),(y>.5)&(y<=.8),(y>.8)&(y<=1),(y>1)&(y<=1.5),y>1.5,y>.8,y>1.5]);base=[eligible,eligible&(missing>0),eligible&(geom==missing),eligible,eligible&raw_complete]
        for t,k in enumerate(base):
            sel=groups&k;part=c.iloc[t*G:(t+1)*G];np.testing.assert_array_equal(part.fragments,sel.sum(axis=1));np.testing.assert_array_equal(part.stratum,p['strata']);require(part.task.eq(p['tasks'][t]).all(),'Task label differs')
            for g,row in enumerate(part.itertuples()):
                for key,col in [('sites','site'),('locations','location_id'),('clusters','component')]:require(set(getattr(row,key))==set(d.loc[sel[g],col]),'Daily coverage set differs')
            # Independently verify full moments on fixed dates and coverage on all dates.
            if date in p['integration_dates']:
                obs=arrays['product'] if t<3 else arrays['masked'];bb,ss=oracle_moments(d,y,obs,sel)
                np.testing.assert_allclose(arrays['balanced'][:,t],bb,equal_nan=True,rtol=1e-10,atol=3e-12);np.testing.assert_allclose(arrays['pooled'][:,t],ss,rtol=1e-10,atol=3e-11);moments+=bb.size+ss.size
                if t==4:
                    bb,ss=oracle_moments(d,y,arrays['raw'][None,:],sel);np.testing.assert_allclose(arrays['raw_balanced'],bb[0],equal_nan=True,rtol=1e-10,atol=3e-12);np.testing.assert_allclose(arrays['raw_pooled'],ss[0],rtol=1e-10,atol=3e-11);moments+=bb.size+ss.size
        count=c.fragments.to_numpy().reshape(T,G);stamp=pd.Timestamp(date);season={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}[stamp.month]
        for a in [0,periods.index(str(stamp.year)),periods.index(season)]:
            b[a]+=np.nan_to_num(arrays['balanced'].transpose(1,2,0,3));s[a]+=arrays['pooled'].transpose(1,2,0,3);rb[a]+=np.nan_to_num(arrays['raw_balanced'])[:,None,:];rs[a]+=arrays['raw_pooled'][:,None,:];cn[a]+=count;nd[a]+=count>0
            for i,row in enumerate(c.itertuples()):
                t,g=divmod(i,G)
                for k in ['sites','locations','clusters']:names[a,t,g][k].update(getattr(row,k))
        checked+=len(d)
    report_count=0
    for raw in [False,True]:
        f=pd.read_parquet(root/'reports'/(name+('_raw_maiac.parquet' if raw else '_metrics.parquet')));models=1 if raw else N;tasks=[p['tasks'][-1]] if raw else p['tasks'];count=cn[:,4:5] if raw else cn;dates=nd[:,4:5] if raw else nd
        nums=[rb[:,None],rs[:,None]] if raw else [b,s];vals=[]
        for num,den in zip(nums,[dates,count]):
            avg=np.divide(num,den[...,None,None],out=np.full_like(num,np.nan),where=den[...,None,None]>0);mse,mae,bias,y,y2,x,x2,xy,negative=np.moveaxis(avg,-1,0);vy=np.maximum(y2-y*y,0);vx=np.maximum(x2-x*x,0)
            vals.append(dict(rmse=np.sqrt(np.maximum(mse,0)),mae=mae,bias=bias,pearson_r=np.clip(np.divide(xy-x*y,np.sqrt(vy*vx),out=np.full_like(mse,np.nan),where=(vy>1e-14)&(vx>1e-14)),-1,1),r2=1-np.divide(mse,vy,out=np.full_like(mse,np.nan),where=vy>1e-14),negative_prediction_fraction=negative))
        for k in vals[0]:np.testing.assert_allclose(f[k],np.stack([vals[0][k],vals[1][k]],axis=-2).ravel(),rtol=1e-10,atol=3e-12,equal_nan=True)
        np.testing.assert_array_equal(f.period,np.repeat(periods,len(tasks)*G*2*models));np.testing.assert_array_equal(f.task,np.tile(np.repeat(tasks,G*2*models),8));np.testing.assert_array_equal(f.stratum,np.tile(np.repeat(p['strata'],2*models),8*len(tasks)));np.testing.assert_array_equal(f.weighting,np.tile(np.repeat(['equal_date_site_location','pooled_location_day'],models),8*len(tasks)*G));np.testing.assert_array_equal(f.candidate_id,np.tile(['raw_maiac'] if raw else p['candidate_ids'],len(f)//models))
        for col,arr in [('location_days',count),('dates',dates)]:np.testing.assert_array_equal(f[col],np.broadcast_to(arr[...,None,None],(*arr.shape,2,models)).ravel())
        for col,key in [('stations','sites'),('locations','locations'),('station_clusters','clusters')]:
            arr=np.array([[[len(names[a,t,g][key]) for g in range(G)] for t in ([4] if raw else range(T))] for a in range(8)]);np.testing.assert_array_equal(f[col],np.broadcast_to(arr[...,None,None],(*arr.shape,2,models)).ravel())
        require(f.pool.eq(pool).all() and f.minimum_native.eq(n).all(),'Report label mismatch');report_count+=len(f)
    return dict(context=name,location_days_checked=checked,score_moments_checked=moments,report_rows_checked=report_count)

def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8);args=a.parse_args();root=args.out_dir.resolve();p=read(root/'plan.json');check(p);s=read(root/'summary.json');v=read(root/'completion_audit.json');require(s['state']=='complete' and v['state']=='passed','Incomplete run')
    for n,h in v['output_sha256'].items():require(sha256_file(root/n)==h,'Report changed')
    for date in p['dates']:
        folder=root/'days'/date;manifest_check(folder,p);require(sha256_file(folder/'manifest.json')==s['day_manifest_sha256'][date],'Daily manifest changed')
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as w:
        jobs=[w.submit(verify_context,str(root),p,pool,n) for pool in p['pools'] for n in p['minimum_native']]
        for j in as_completed(jobs):res=j.result();results.append(res);print('VERIFIED',json.dumps(res),flush=True)
    require(sum(x['report_rows_checked'] for x in results)==s['report_rows'],'Report total mismatch')
    if not p['verification_subset']:
        require(s['coverage']['primary_n1']['product_all']['location_days']==17331,'Complete reference cohort changed')
        require(s['coverage']['primary_n1']['product_any_gap']['location_days']==4192 and s['coverage']['primary_n5']['product_any_gap']['location_days']==5853,'Actual-gap daily cohort changed')
    files=[x for x in root.rglob('*') if x.is_file() and x.name not in ['status.json','.lock','independent_verification.json'] and 'quarantine' not in x.parts];before={str(x.relative_to(root)):sha256_file(x) for x in files}
    cmd=[sys.executable,str(PROJECT/'scripts/run_aeronet_daily_scores_v2.py'),'--out-dir',str(root),'--workers','1'];
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,cwd=PROJECT,check=True,capture_output=True);require(before=={str(x.relative_to(root)):sha256_file(x) for x in files},'Resume changed data');check(p)
    proof=dict(state='passed',signature=p['signature'],verifier_sha256=sha256_file(Path(__file__)),contexts=len(results),report_rows_checked=sum(x['report_rows_checked'] for x in results),location_days_checked=sum(x['location_days_checked'] for x in results),score_moments_checked=sum(x['score_moments_checked'] for x in results),unchanged_resume_files=len(files),checks={k:True for k in ['all_source_location_day_identities','complete_reference_and_raw_population','candidate_daily_geometry_coverage','observations_preserved','separate_unblended_baselines','independent_report_aggregation','completed_resume_unchanged']},scientific_closure=False,production_model_selected=False,verified_utc=now());atomic_json(root/'independent_verification.json',proof);print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
