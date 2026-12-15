#!/usr/bin/env python3
"""Full-calendar masked common-support spatial structure from frozen predictions."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.spatial_structure import R,GROUPS,MOMENTS,LAG_EDGES,GRADIENT_EDGES,pairs,pair_weights,statistics
from src.revision.conditional_diagnostics import weights as point_weights
import scripts.run_conditional_diagnostics as source_runner
STATE={}

def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)

def make_plan(config,integration):
    d=read(config);r=PROJECT/d['conditional_source'];cp=read(r/'plan.json');s=read(r/'summary.json');a=read(r/'completion_audit.json');v=read(r/'independent_verification.json')
    require(cp['signature']==s['signature']==d['conditional_signature'] and s['state']=='complete' and s['dates']==1067 and not cp['verification_subset'] and v['state']=='passed' and all(v['checks'].values()) and a['state']=='passed' and all(a['checks'].values()) and a['summary_sha256']==sha256_file(r/'summary.json'),'Full verified source required')
    require(d['lag_edges_km']==LAG_EDGES.tolist() and d['gradient_edges_aod_per_100km']==GRADIENT_EDGES.tolist(),'Changed structure contract')
    source_hashes={str(PROJECT/f):h for f,h in cp['input_and_code_sha256'].items()}
    for f,h in source_hashes.items():require(sha256_file(Path(f))==h,'Source changed '+f)
    paths=[config,Path(__file__),PROJECT/'src/revision/spatial_structure.py',PROJECT/'tests/test_spatial_structure.py',r/'plan.json',r/'summary.json',r/'completion_audit.json',r/'independent_verification.json']+[r/('n'+n+'_catalogue.parquet') for n in ['1','5']]
    for f in paths:source_hashes[str(f.resolve())]=sha256_file(f)
    p={**d,'dates':d['integration_dates'] if integration else cp['dates'],'verification_subset':bool(integration),'pools':cp['pools'],'sources':cp['sources'],'development_bias':cp['development_bias'],'source_days':s['day_manifest_sha256'],'groups':list(GROUPS),'moments':list(MOMENTS),'source_sha256':source_hashes,'registered_utc':now()};p['signature']=identity_hash(p);return p

def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Registered source changed '+f)

def init(p,out):
    global STATE
    source_runner.init(p,out);STATE=source_runner.STATE

def check_folder(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Output signature differs')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Changed output '+str(folder/n))
    return m

def direct_pairs(targets,links,cases):
    qi=links.eval_row.to_numpy(int);ci=links.case_row.to_numpy(int);q=targets.iloc[qi];ids=q.flat_grid_index.to_numpy(int);token=q.orbit_token.to_numpy();lat=np.deg2rad(LAT[ids//len(LON)]);lon=np.deg2rad(LON[ids%len(LON)]);records=[]
    for j,row in cases.iterrows():
        if row.arm not in ['calendar','weather'] or not row.source_complete:continue
        pos=np.flatnonzero(ci==j)
        for ii,a in enumerate(pos):
            b=pos[ii+1:];b=b[token[b]==token[a]];h=np.sin((lat[b]-lat[a])/2)**2+np.cos(lat[a])*np.cos(lat[b])*np.sin((lon[b]-lon[a])/2)**2;ds=2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))
            for second,d in zip(b[(ds>0)&(ds<=200.)],ds[(ds>0)&(ds<=200.)]):
                diff=abs(ids[a]-ids[second]);ew=diff==1 and ids[a]//len(LON)==ids[second]//len(LON);ns=diff==len(LON);k=int(np.searchsorted([10.,25.,50.,100.,200.],d,side='left'));records.append((j,a,second,d,k,ew,ns))
    return pd.DataFrame(records,columns=['case_row','first','second','distance_km','lag','ew','ns']).sort_values(['case_row','first','second']).reset_index(drop=True)

def independent_statistics(pred,y,f,cases):
    values=np.vstack([pred,y]);i=f['first'].to_numpy(int);j=f['second'].to_numpy(int);dist=f.distance_km.to_numpy(float);ci=f.case_row.to_numpy(int);delta=values[:,j]-values[:,i];grad=np.abs(delta)*100/dist;ref=y[j]-y[i];rg=np.abs(ref)*100/dist
    x=[.5*delta**2,np.abs(delta),grad,(delta-ref)**2,np.abs(grad-rg)];n=len(values);b=np.full((n,8,5),np.nan);s=np.zeros_like(b);bh=np.full((n,3,11),np.nan);ph=np.zeros_like(bh)
    for g,sel in enumerate([f.lag.eq(k).to_numpy() for k in range(5)]+[f.ew.to_numpy(bool),f.ns.to_numpy(bool),(f.ew|f.ns).to_numpy(bool)]):
        if not sel.any():continue
        armsets=[];pooled=np.zeros((n,5));phist=np.zeros((n,11))
        for arm in ['calendar','weather']:
            casevals=[];casehist=[]
            for c in np.unique(ci[sel]):
                row=cases.iloc[c]
                if row.arm!=arm:continue
                take=sel&(ci==c);vals=np.stack([np.sum(v[:,take],axis=1) for v in x],axis=-1);mass=row.N*(row.N-1)/(row.n_256*(row.n_256-1));pooled+=vals*mass;casevals.append(vals/take.sum())
                if g>=5:
                    v=grad[:,take];h=[];low=-np.inf
                    for high in [*GRADIENT_EDGES,np.inf]:h.append(np.sum((v>low)&(v<=high),axis=1));low=high
                    h=np.stack(h,axis=-1);phist+=h*mass;casehist.append(h/take.sum())
            if casevals:armsets.append((np.mean(casevals,axis=0),np.mean(casehist,axis=0) if g>=5 else None))
        b[:,g]=np.mean([v[0] for v in armsets],axis=0);s[:,g]=pooled
        if g>=5:bh[:,g-5]=np.mean([v[1] for v in armsets],axis=0);ph[:,g-5]=phist
    return b,s,bh,ph

def work(day):
    p=STATE['plan'];out=STATE['out'];folder=out/'days'/day;start=time.monotonic()
    if folder.exists():return check_folder(folder,p)
    tmp=folder.with_name('.'+day+'.partial')
    if tmp.exists():q=out/'quarantine';q.mkdir(exist_ok=True);os.replace(tmp,q/(day+'_'+str(time.time_ns())))
    tmp.mkdir(parents=True);covs=[];checks=oracle=0;pair_total=0
    for native in ['1','5']:
        for pool in p['pools']:
            targets,links,cases,m=source_runner.inputs(native,day,pool);pred,models=source_runner.predictions(native,day,pool,targets,links,m);y=targets.maiac_aod.to_numpy(float)[links.eval_row.to_numpy(int)]
            w,_,_=point_weights(targets,links,cases);risk=(pred-y)**2@w[0]
            np.testing.assert_allclose(risk,STATE['risks'][native].loc[day,[x['result_id'] for x in models]],rtol=2e-12,atol=2e-14);checks+=len(models)
            f=pairs(targets,links,cases);bw,pw,cov=pair_weights(f,cases);b,s,bh,ph=statistics(pred,y,f,bw,pw);pair_total+=len(f)
            require(np.isfinite(b[:,cov.sample_pairs.gt(0)]).all() and np.isnan(b[:,cov.sample_pairs.eq(0)]).all(),'Empty pair group mismatch')
            if day in p['integration_dates']:
                direct=direct_pairs(targets,links,cases)
                for col in ['case_row','first','second','lag','ew','ns']:np.testing.assert_array_equal(f[col],direct[col])
                np.testing.assert_allclose(f.distance_km,direct.distance_km,rtol=1e-11,atol=1e-8)
                ob,osum,oh,oph=independent_statistics(pred,y,direct,cases)
                for actual,expected in [(b,ob),(s,osum),(bh,oh),(ph,oph)]:np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=3e-11,equal_nan=True);oracle+=actual.size
            # Reference is appended even on empty groups; it must have exactly zero paired increment/gradient error.
            np.testing.assert_array_equal(b[-1,cov.sample_pairs.gt(0),3:],np.zeros((cov.sample_pairs.gt(0).sum(),2)))
            name='n'+native+'_'+pool;f.to_parquet(tmp/(name+'_pairs.parquet'),index=False);np.savez_compressed(tmp/(name+'_statistics.npz'),balanced=b,pooled=s,hist_balanced=bh,hist_pooled=ph)
            covs.append(cov.assign(date=day,pool=pool,minimum_native=int(native),source_complete=bool(cases.source_complete.all())))
    c=pd.concat(covs,ignore_index=True);c.to_parquet(tmp/'coverage.parquet',index=False)
    manifest=dict(signature=p['signature'],date=day,pair_memberships=pair_total,point_risks_checked=checks,independent_moment_values=oracle,seconds=time.monotonic()-start,output_sha256={x.name:sha256_file(x) for x in tmp.iterdir()},completed_utc=now());atomic_json(tmp/'manifest.json',manifest);os.replace(tmp,folder);return manifest

def aggregate(p,out):
    root=out/'reports';root.mkdir(exist_ok=True);all_cov=[];total=0;empty=0
    for native in ['1','5']:
        for pool in p['pools']:
            name='n'+native+'_'+pool;models=[m['result_id'] for m in p['sources'][native]['models'] if m['pool']==pool]+['raw_maiac'];N=len(models);G=len(GROUPS)
            b=np.zeros((8,N,G,5));s=np.zeros_like(b);bh=np.zeros((8,N,3,11));ph=np.zeros_like(bh);nd=np.zeros((8,G),int);cnt=np.zeros((8,G),int);mass=np.zeros((8,G));dc=np.zeros((8,G));case_count=np.zeros((8,G));arm_count=np.zeros((8,G))
            from src.revision.aeronet_fragment_scores import day_periods,PERIODS
            for day in p['dates']:
                folder=out/'days'/day;c=pd.read_parquet(folder/'coverage.parquet');c=c[c.pool.eq(pool)&c.minimum_native.eq(int(native))];require(c.group.tolist()==list(GROUPS),'Group order differs');all_cov.append(c)
                pairs_count=c.sample_pairs.to_numpy();present=pairs_count>0
                with np.load(folder/(name+'_statistics.npz'),allow_pickle=False) as z:
                    for per in day_periods(day):
                        b[per]+=np.nan_to_num(z['balanced'],nan=0.);s[per]+=z['pooled'];bh[per]+=np.nan_to_num(z['hist_balanced'],nan=0.);ph[per]+=z['hist_pooled'];nd[per]+=present;cnt[per]+=pairs_count;mass[per]+=c.estimated_pair_mass.to_numpy();dc[per]+=np.nan_to_num(c.mean_distance_km.to_numpy(),nan=0.);case_count[per]+=c.represented_cases;arm_count[per]+=c.represented_arms
            rows=[]
            for per,period in enumerate(PERIODS):
                empty+=int((nd[per]==0).sum())
                for weighting,arr,h,den in [('balanced_date',b[per],bh[per],nd[per]),('pooled_pair_ipw_ratio',s[per],ph[per],mass[per])]:
                    vals=np.divide(arr,den[None,:,None],out=np.full_like(arr,np.nan),where=den[None,:,None]>0);hist=np.divide(h,den[None,5:,None],out=np.full_like(h,np.nan),where=den[None,5:,None]>0)
                    for g,group in enumerate(GROUPS):
                        q=pd.DataFrame({'candidate_id':models,'period':period,'weighting':weighting,'group':group,'dates':nd[per,g],'sample_pairs':cnt[per,g],'estimated_pair_mass':mass[per,g],'mean_balanced_distance_km':dc[per,g]/nd[per,g] if nd[per,g] else np.nan,'represented_case_date_count':case_count[per,g],'represented_arm_date_count':arm_count[per,g],**{k:vals[:,g,i] for i,k in enumerate(MOMENTS)}})
                        q['increment_rmse_vs_raw']=np.sqrt(np.maximum(q.increment_mse_vs_raw,0.));raw=vals[-1,g];q['semivariance_ratio_to_raw']=vals[:,g,0]/raw[0] if raw[0]>0 else np.nan;q['gradient_ratio_to_raw']=vals[:,g,2]/raw[2] if raw[2]>0 else np.nan
                        for k in range(11):q['gradient_bin_'+str(k)]=hist[:,g-5,k] if g>=5 else np.nan
                        q['gradient_histogram_tv_to_raw']=.5*np.sum(abs(hist[:,g-5]-hist[-1,g-5]),axis=1) if g>=5 else np.nan;rows.append(q)
            q=pd.concat(rows,ignore_index=True);q=q.assign(pool=pool,minimum_native=int(native));q.to_parquet(root/(name+'_metrics.parquet'),index=False);total+=len(q);print('AGGREGATED',name,flush=True)
    pd.concat(all_cov,ignore_index=True).to_parquet(out/'coverage.parquet',index=False);return total,empty

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/spatial_structure_v1.json');a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16);a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Scope changed');check(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Integration required');ip=read(args.integration_dir/'plan.json');v=read(args.integration_dir/'independent_verification.json');require(ip['verification_subset'] and ip['dates']==p['integration_dates'] and ip['source_sha256']==p['source_sha256'] and v['state']=='passed' and all(v['checks'].values()) and v['signature']==ip['signature'],'Verified identical integration required')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Output changed')
            for day in p['dates']:check_folder(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        (out/'days').mkdir(exist_ok=True);status=dict(state='running',dates_completed=0,dates_total=len(p['dates']),workers=args.workers,started_utc=now());atomic_json(out/'status.json',status)
        try:
            records={}
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out))) as worker:
                jobs=[worker.submit(work,d) for d in p['dates']]
                for future in as_completed(jobs):
                    r=future.result();records[r['date']]=r;status.update(dates_completed=len(records),last_day=r['date'],updated_utc=now());atomic_json(out/'status.json',status)
                    if args.integration or len(records)%25==0:print('DAY',len(records),r['date'],round(r['seconds'],2),flush=True)
            for day in p['dates']:check_folder(out/'days'/day,p)
            status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status);report_rows,empty=aggregate(p,out);check(p)
            summary=dict(state='complete',signature=p['signature'],dates=len(records),pairs=sum(x['pair_memberships'] for x in records.values()),point_risks_checked=sum(x['point_risks_checked'] for x in records.values()),independent_moment_values=sum(x['independent_moment_values'] for x in records.values()),report_rows=report_rows,empty_period_groups=empty,groups=list(GROUPS),day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in p['dates']},production_model_selected=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',summary)
            outputs={str(x.relative_to(out)):sha256_file(x) for x in [out/'summary.json',out/'coverage.parquet',*(out/'reports').glob('*.parquet')]};atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],checks={k:True for k in ['all_point_risks_match','all_common_pairs','independent_three_date_pair_moments','empty_groups_explicit','output_hashes','no_selection']},output_sha256=outputs,completed_utc=now()));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps({k:v for k,v in summary.items() if k!='day_manifest_sha256'}),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise

if __name__=='__main__':main()
