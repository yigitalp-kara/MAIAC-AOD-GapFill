#!/usr/bin/env python3
"""All fixed candidates, complete geometry-weighted station location-days."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.aeronet_daily_scores import TASKS,GROUPS,EXTRA,compose,masks,weights
from src.revision.aeronet_fragment_scores import catalogue,predict_all,statistics,day_periods,report_rows,PERIODS
import scripts.run_aeronet_fragment_scores_v2 as fragment
from scripts.verify_aeronet_fragment_scores_v2 import oracle_predictions

STATE={}
def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)

def make_plan(config,integration):
    d=read(config);r=PROJECT/d['fragment_source'];p=read(r/'plan.json');s=read(r/'summary.json');v=read(r/'independent_verification.json');a=read(r/'completion_audit.json')
    require(v['state']=='passed' and all(v['checks'].values()) and s['state']=='complete' and s['dates']==1067 and not p['verification_subset'] and d['fragment_signature']==p['signature']==s['signature']==v['signature'],'Full verified source required')
    fragment.check_identity(p)
    paths=[config,Path(__file__),PROJECT/'src/revision/aeronet_daily_scores.py',PROJECT/'tests/test_aeronet_daily_scores.py',PROJECT/'scripts/verify_aeronet_fragment_scores_v2.py']+[r/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json']]
    for path,h in p['source_sha256'].items():require(sha256_file(Path(path))==h,'Prediction source changed')
    require(d['pools']==p['pools'] and d['minimum_native']==p['minimum_native'] and d['tasks']==list(TASKS),'Daily scope changed')
    with np.load(PROJECT/'results/rebuild_2026_12_05/full_record_design_v2/spatial_masks.npz',allow_pickle=False) as z:require('primary_excluded' in z,'Spatial design absent')
    maskpath=PROJECT/'results/rebuild_2026_12_05/full_record_design_v2/spatial_masks.npz';paths.append(maskpath)
    plan={**d,'dates':d['integration_dates'] if integration else p['dates'],'verification_subset':bool(integration),'models':p['models'],'recipes':p['recipes'],'candidate_ids':p['candidate_ids']+list(EXTRA),'inputs':p['inputs'],'support':p['support'],'predictions':p['predictions'],'day_sources':{day:p['day_sources'][day] for day in (d['integration_dates'] if integration else p['dates'])},'spatial_masks':str(maskpath.relative_to(PROJECT)), 'strata':list(GROUPS),'periods':list(PERIODS),'source_sha256':{**p['source_sha256'],**{str(f):sha256_file(f) for f in paths}},'registered_utc':now()}
    plan['signature']=identity_hash(plan);return plan

def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for path,h in p['source_sha256'].items():require(sha256_file(Path(path))==h,'Source/code changed '+path)

def init(p,out):
    global STATE
    fragment.init(p,out);STATE=fragment.STATE
    with np.load(PROJECT/p['spatial_masks'],allow_pickle=False) as z:
        main=~z['primary_excluded'].ravel();STATE['target_masks']={'primary':main,**{k:main&z[k+'_validation'].ravel() for k in p['pools'][1:]}}

def manifest_check(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Wrong output plan')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed '+str(folder/n))
    return m

def oracle_daily(day,refs,available,masked,unblended,n):
    locs=day.location_id.tolist();P=np.full((len(available)+2,len(locs)),np.nan);M=P.copy();raw=np.full(len(locs),np.nan)
    for j,loc in enumerate(locs):
        ix=np.flatnonzero(refs.location_id.eq(loc));
        if not len(ix):continue
        native=refs.geometry_native_pixels.to_numpy(float)[ix];w=native/native.sum();obs=refs.observed_native_pixels.to_numpy(int)[ix]>=n;rv=refs.maiac_aod.to_numpy(float)[ix]
        for pred,dest in [(available,P),(masked,M)]:
            vals=pred[:,ix].copy()
            if dest is P:vals[:,obs]=rv[obs]
            dest[:-2,j]=np.sum(vals*w,axis=1)
            dest[-2:,j]=np.sum(unblended[:,ix]*w,axis=1)
        if obs.all():raw[j]=np.sum(rv*w)
    return P,M,raw

def oracle_moments(d,y,values,sel):
    p=np.where(np.isfinite(values),values,0.);y=np.where(np.isfinite(y),y,0.);e=p-y;vals=[e*e,abs(e),e,np.broadcast_to(y,p.shape),np.broadcast_to(y*y,p.shape),p,p*p,p*y,(p<0).astype(float)]
    b=np.full((len(p),len(sel),9),np.nan);s=np.zeros_like(b)
    for j,k in enumerate(sel):
        if not k.any():continue
        sites=d.site.to_numpy();name=np.unique(sites[k]);wg=np.zeros(len(d))
        for site in name:
            g=k&(sites==site);wg[g]=1/(len(name)*g.sum())
        for i,val in enumerate(vals):b[:,j,i]=np.sum(val*wg,axis=1);s[:,j,i]=np.sum(val[:,k],axis=1)
    return b,s

def work(day):
    p=STATE['plan'];out=STATE['out'];start=time.monotonic();folder=out/'days'/day
    if folder.exists():return manifest_check(folder,p)
    tmp=folder.with_name('.'+day+'.partial')
    if tmp.exists():q=out/'quarantine';q.mkdir(exist_ok=True);os.replace(tmp,q/(day+'_'+str(time.time_ns())))
    tmp.mkdir(parents=True)
    sr=fragment.checked_day(PROJECT/p['inputs'],day,p['day_sources'][day]['inputs'],['reference_links.parquet','daily_references.parquet']);refs=pd.read_parquet(sr/'reference_links.parquet').set_index('reference_row',drop=False);daily=pd.read_parquet(sr/'daily_references.parquet')
    sf=fragment.checked_day(PROJECT/p['support'],day,p['day_sources'][day]['support'],[pool+'_queries.parquet' for pool in p['pools']]+[pool+'_n'+str(n)+'_moments.npz' for pool in p['pools'] for n in [1,5]])
    coverage=[];oracles=0;total=0
    for pool in p['pools']:
        q=pd.read_parquet(sf/(pool+'_queries.parquet'));r=refs.loc[q.reference_row].reset_index(drop=True);d=daily.loc[STATE['target_masks'][pool][daily.flat_grid_index.to_numpy(int)]].reset_index(drop=True);total+=len(d)
        for col in ['date','target_id','flat_grid_index','orbit_token','site','location_id']:np.testing.assert_array_equal(q[col],r[col])
        ix=q.matrix_row.to_numpy(int);a=STATE['arrays'][pool];mi=a['identity'].loc[ix]
        for col in ['date','target_id','flat_grid_index','orbit_token']:np.testing.assert_array_equal(q[col],mi[col])
        ref={k:v[ix] for k,v in a['references'].items()};bg={k:v[ix] for k,v in a['backgrounds'].items()};sd={k:v[ix] for k,v in a['dispersions'].items()};cams=ref['cams'];bias=ref['cams_development_bias'];meta=STATE['meta'][pool]
        d.to_parquet(tmp/(pool+'_daily_identity.parquet'),index=False)
        for n in [1,5]:
            with np.load(sf/(pool+'_n'+str(n)+'_moments.npz'),allow_pickle=False) as cache:
                pred={};direct={}
                for scenario in ['available','station_mask_50km']:
                    m={k.split('__',1)[1]:cache[k] for k in cache.files if k.startswith(scenario+'__')};pred[scenario]=predict_all(p['recipes'],meta,bg,sd,cams,m,ref)
                    if day in p['integration_dates']:direct[scenario]=oracle_predictions(p,pool,q,m)
            prod,mask,raw,y,eligible,missing,counts=compose(d,r,pred['available'],pred['station_mask_50km'],cams,bias,n);sel=masks(y,eligible,missing,counts)
            if day in p['integration_dates']:
                op,om,orr=oracle_daily(d,r,direct['available'],direct['station_mask_50km'],np.vstack([cams,bias]),n)
                for x,z in [(prod,op),(mask,om),(raw,orr)]:np.testing.assert_allclose(x,z,rtol=2e-12,atol=2e-13,equal_nan=True);oracles+=x.size
            B=[];S=[];rb=np.full((len(GROUPS),9),np.nan);rs=np.zeros_like(rb)
            for j,task in enumerate(TASKS):
                w,c=weights(d,sel[j]);values=prod if j<3 else mask;b,s=statistics(y,values,w,sel[j]);B.append(b);S.append(s)
                if day in p['integration_dates']:
                    ob,oracle_s=oracle_moments(d,y,op if j<3 else om,sel[j]);np.testing.assert_allclose(b,ob,rtol=1e-10,atol=3e-12,equal_nan=True);np.testing.assert_allclose(s,oracle_s,rtol=1e-10,atol=3e-11);oracles+=b.size+s.size
                if j==4:
                    bb,ss=statistics(y,raw[None,:],w,sel[j]);rb=bb[0];rs=ss[0]
                    if day in p['integration_dates']:
                        raw_b,raw_s=oracle_moments(d,y,orr[None,:],sel[j]);np.testing.assert_allclose(rb,raw_b[0],rtol=1e-11,atol=2e-12,equal_nan=True);np.testing.assert_allclose(rs,raw_s[0],rtol=1e-11,atol=2e-12);oracles+=rb.size+rs.size
                c=c.assign(pool=pool,minimum_native=n,date=day,task=task,location_days=len(d),geometry_days=int((counts>0).sum()),source_complete_days=int(d.source_complete.sum()),complete_reference_days=int(eligible.sum()));coverage.append(c)
            np.savez_compressed(tmp/(pool+'_n'+str(n)+'_daily.npz'),product=prod,masked=mask,raw=raw,reference=y,balanced=np.stack(B,axis=1),pooled=np.stack(S,axis=1),raw_balanced=rb,raw_pooled=rs)
    c=pd.concat(coverage,ignore_index=True);c.to_parquet(tmp/'coverage.parquet',index=False)
    m=dict(signature=p['signature'],date=day,location_days=total,coverage_rows=len(c),oracle_values_checked=oracles,seconds=time.monotonic()-start,output_sha256={x.name:sha256_file(x) for x in tmp.iterdir()},completed_utc=now());atomic_json(tmp/'manifest.json',m);os.replace(tmp,folder);return m

def aggregate(p,out):
    report=out/'reports';report.mkdir(exist_ok=True);counts_report={};rows_total=0;N=len(p['candidate_ids']);G=len(GROUPS);T=len(TASKS)
    for pool in p['pools']:
        meta=catalogue(p['recipes'],p['models'],pool);meta=pd.concat([meta,pd.DataFrame([dict(candidate_id=k,kind='unblended_baseline') for k in EXTRA])],ignore_index=True);rawmeta=pd.DataFrame([dict(candidate_id='raw_maiac',kind='observed_reference')]);require(meta.candidate_id.tolist()==p['candidate_ids'],'Daily catalogue differs')
        for n in [1,5]:
            b=np.zeros((8,N,T,G,9));s=np.zeros_like(b);rb=np.zeros((8,G,9));rs=np.zeros_like(rb);cnt=np.zeros((8,T,G),int);nd=np.zeros_like(cnt);names={(a,j,k):{x:set() for x in ['sites','locations','clusters']} for a in range(8) for j in range(T) for k in range(G)}
            for date in p['dates']:
                f=out/'days'/date;m=read(f/'manifest.json');c=pd.read_parquet(f/'coverage.parquet');c=c[c.pool.eq(pool)&c.minimum_native.eq(n)];require(c.task.tolist()==[t for t in TASKS for _ in GROUPS] and c.stratum.tolist()==list(GROUPS)*T,'Order mismatch')
                count=c.fragments.to_numpy().reshape(T,G)
                with np.load(f/(pool+'_n'+str(n)+'_daily.npz'),allow_pickle=False) as z:
                    B=z['balanced'];S=z['pooled'];require(np.isfinite(B[:,count>0]).all() and np.isnan(B[:,count==0]).all() and (S[:,count==0]==0).all(),'Daily empty group mismatch')
                    for a in day_periods(date):
                        b[a]+=np.nan_to_num(B,nan=0.);s[a]+=S;rb[a]+=np.nan_to_num(z['raw_balanced'],nan=0.);rs[a]+=z['raw_pooled'];cnt[a]+=count;nd[a]+=count>0
                        for i,r in enumerate(c.itertuples()):
                            t,g=divmod(i,G)
                            for k in ['sites','locations','clusters']:names[a,t,g][k].update(getattr(r,k))
            tables=[];rt=[]
            for a,period in enumerate(PERIODS):
                for t,task in enumerate(TASKS):
                    for g,group in enumerate(GROUPS):
                        k=names[a,t,g];args=(nd[a,t,g],cnt[a,t,g],k['sites'],k['locations'],k['clusters']);tables.append(report_rows(meta,period,task,group,b[a,:,t,g],s[a,:,t,g],*args))
                        if t==4:rt.append(report_rows(rawmeta,period,task,group,rb[a,g][None,:],rs[a,g][None,:],*args))
            name=pool+'_n'+str(n);q=pd.concat(tables,ignore_index=True).rename(columns={'fragments':'location_days','missing_candidate_predictions':'missing_candidate_predictions'});q['weighting']=q.weighting.replace({'equal_date_site_fragment':'equal_date_site_location','pooled_fragment':'pooled_location_day'});q=q.assign(pool=pool,minimum_native=n);q.to_parquet(report/(name+'_metrics.parquet'),index=False)
            raw=pd.concat(rt,ignore_index=True).rename(columns={'fragments':'location_days'});raw['weighting']=raw.weighting.replace({'equal_date_site_fragment':'equal_date_site_location','pooled_fragment':'pooled_location_day'});raw.assign(pool=pool,minimum_native=n).to_parquet(report/(name+'_raw_maiac.parquet'),index=False)
            counts_report[name]={task:dict(location_days=int(cnt[0,t,0]),dates=int(nd[0,t,0]),stations=len(names[0,t,0]['sites'])) for t,task in enumerate(TASKS)};rows_total+=len(q)+len(raw);print('AGGREGATED',name,flush=True)
    return rows_total,counts_report

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_daily_scores_v2.json');a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16);a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Scope changed');check(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Integration required');i=read(args.integration_dir/'plan.json');v=read(args.integration_dir/'completion_audit.json');require(i['verification_subset'] and i['dates']==p['integration_dates'] and i['source_sha256']==p['source_sha256'] and v['state']=='passed' and all(v['checks'].values()) and v['signature']==i['signature'],'Identical verified integration required')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for name,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/name)==h,'Output changed')
            for day in p['dates']:manifest_check(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        (out/'days').mkdir(exist_ok=True);status=dict(state='running',dates_completed=0,dates_total=len(p['dates']),workers=args.workers,started_utc=now());atomic_json(out/'status.json',status)
        try:
            records={}
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out))) as w:
                jobs=[w.submit(work,day) for day in p['dates']]
                for f in as_completed(jobs):
                    r=f.result();records[r['date']]=r;status.update(dates_completed=len(records),last_day=r['date'],updated_utc=now());atomic_json(out/'status.json',status)
                    if args.integration or len(records)%25==0:print('DAY',len(records),r['date'],round(r['seconds'],2),flush=True)
            for date in p['dates']:manifest_check(out/'days'/date,p)
            status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status);rows,counts=aggregate(p,out);check(p)
            summary=dict(state='complete',signature=p['signature'],dates=len(records),candidates=922,tasks=list(TASKS),strata=list(GROUPS),location_days=sum(x['location_days'] for x in records.values()),report_rows=rows,coverage=counts,oracle_values_checked=sum(x['oracle_values_checked'] for x in records.values()),day_manifest_sha256={day:sha256_file(out/'days'/day/'manifest.json') for day in p['dates']},production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',summary)
            outputs={str(x.relative_to(out)):sha256_file(x) for x in [out/'summary.json',*(out/'reports').glob('*.parquet')]};atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],checks={k:True for k in ['geometry_and_complete_reference_weights','raw_preservation','all_registered_candidate_identities','three_date_direct_daily_oracle','output_hashes','no_selection']},output_sha256=outputs,completed_utc=now()));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps({k:v for k,v in summary.items() if k!='day_manifest_sha256'}),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise

if __name__=='__main__':main()
