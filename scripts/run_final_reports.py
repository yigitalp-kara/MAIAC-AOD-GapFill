#!/usr/bin/env python3
"""Post-freeze final report; all candidates on common references; no fitting or selection."""
import argparse, hashlib, json, os, sys, time, fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from revision.aeronet_fragment_uncertainty import counts_for_draws
BASE=PROJECT/'results/rebuild_2026_12_08'
CAND=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only','raw_maiac','cams_unblended']
KEY=['kind','pool','minimum_native','task','stratum','level','weighting']
MOMS=['den','sse','abs','err','y','y2','p','p2','yp']
PI=['pi90','pi95']
PIFIELDS=['den','coverage','width','joint','prediction_only','global']
def read(f):return json.loads(f.read_text())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as x:
        for b in iter(lambda:x.read(2**20),b''):h.update(b)
    return h.hexdigest()
def atomic(f,obj):
    t=f.with_name(f.name+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(t,f)
def write(f,df):
    t=f.with_name(f.name+'.tmp');df.to_parquet(t,index=False);os.replace(t,f)
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def now():return pd.Timestamp.now(tz='UTC').isoformat()
def bins(a,edges,labels):
    a=np.asarray(a,float)
    return [(str(l),np.isfinite(a)&(np.searchsorted(edges,a,side='left')==i)) for i,l in enumerate(labels)]
def strata(f,y,full):
    n=len(f);yield 'all','all',np.ones(n,bool)
    if full:
        for s,q in bins(y,[.2,.5,.8,1.,1.5],['<=0.2','0.2–0.5','0.5–0.8','0.8–1','1–1.5','>1.5']):yield 'reference_aod',s,q
        yield 'reference_tail','>0.8',y>.8
        yield 'reference_tail','>1.5',y>1.5
        for field,edges,labels in [('era5_tcc',[.25,.5,.75],['<=0.25','0.25–0.5','0.5–0.75','>0.75']),('cams_duaod550',[.1,.3,.8],['<=0.1','0.1–0.3','0.3–0.8','>0.8']),('missing_geometry_fraction',[.25,.5,.75],['<=0.25','0.25–0.5','0.5–0.75','>0.75'])]:
            if field in f:
                for l,q in bins(f[field],edges,labels):yield field,l,q
        if 'geometry_native_pixels' in f:
            for field in ['cloudy_native_pixels','possible_cloud_native_pixels']:
                x=f[field].to_numpy(float)/f.geometry_native_pixels.to_numpy(float)
                for l,q in bins(x,[0.,.25,.5,.75],['0','0–0.25','0.25–0.5','0.5–0.75','>0.75']):yield field+'_fraction',l,q
        if 'platform' in f:
            for x in ['Terra','Aqua']:yield 'platform',x,f.platform.eq(x).to_numpy()
        elif 'platform_terra' in f:
            for x,b in [('Terra',True),('Aqua',False)]:yield 'platform',x,f.platform_terra.eq(b).to_numpy()
        if 'source_complete' in f:
            for x,b in [('complete',True),('incomplete',False)]:yield 'source',x,f.source_complete.eq(b).to_numpy()
        for field in ['event_core','event_expanded']:
            a=f[field].fillna('').to_numpy(str);yield field,'any',a!=''
            for e in sorted(set(a)-{''}):yield field,e,a==e
    if 'nearest_km' in f:
        a=f.nearest_km.to_numpy(float);req(not np.isnan(a).any(),'Invalid nearest distance')
        for l,q in bins(a,[10,25,50,100,200,400],['<=10','10–25','25–50','50–100','100–200','200–400','>400']):yield 'distance_km',l,q
        yield 'distance_km','no_support',np.isposinf(a)
        yield 'distance_tail','>100_finite',np.isfinite(a)&(a>100)
        yield 'distance_tail','>100_or_no_support',a>100
def cohorts(mask,frag,daily):
    if len(mask):
        req(mask.pool.isin(['primary','outer_core']).all(),'Unknown masked pool')
        for (pool,n),f in mask.groupby(['pool','minimum_native'],sort=False):
            real=f.arm.isin(['calendar','weather']);cir=f.arm.eq('circle')
            yield 'masked',pool,int(n),'real',f.loc[real],True,False
            for arm in ['calendar','weather']:yield 'masked',pool,int(n),arm,f[f.arm.eq(arm)],False,False
            yield 'masked',pool,int(n),'circle_all',f.loc[cir],True,False
            for r in [10,50,100,200,400]:yield 'masked',pool,int(n),'circle_'+str(r),f.loc[cir&f.radius_km.eq(r)],False,False
    for kind,table in [('fragment',frag),('daily',daily)]:
        if not len(table):continue
        for pool in ['primary','outer_core','held_station']:
            for n in [1,5]:
                f=table.loc[table[pool]&table.minimum_native.eq(n)]
                if kind=='fragment':
                    a=f.task.eq('actual_gap');m=f.task.eq('station_mask')
                    for key,cond,raw in [('actual_gap',a,False),('station_mask_all',m,False),('station_mask_observed',m&f.observed_native_pixels.ge(n),True)]:
                        yield kind,pool,n,key,f.loc[cond],True,raw
                else:
                    a=f.missing_geometry_fraction;req(((a>=0)&(a<=1+1e-10)).all(),'Invalid daily gap fraction')
                    for key,cond,raw in [('all',a>=0,False),('any_gap',a>0,False),('all_gap',a>=1-1e-10,False),('no_gap',a==0,True)]:
                        yield kind,pool,n,key,f.loc[cond],True,raw
def hier_weights(f,masked):
    if masked:
        # Equal arm, equal nonempty case within arm, equal sampled target membership per case;
        # conditional strata re-normalize within the same hierarchy.
        case,ci,count=np.unique(f.case_id.to_numpy(str),return_inverse=True,return_counts=True)
        idx=np.unique(ci,return_index=True)[1];arms=f.arm.to_numpy(str)[idx]
        _,ai,acount=np.unique(arms,return_inverse=True,return_counts=True)
        w=1./(len(acount)*acount[ai[ci]]*count[ci])
    else:
        _,ci,count=np.unique(f.site.to_numpy(str),return_inverse=True,return_counts=True)
        w=1./(len(count)*count[ci])
    req(np.isclose(w.sum(),1.),'Hierarchy risk weights do not sum to one');return w
def records(day,kind,pool,n,task,f,full,raw):
    if not len(f):return
    y=f['maiac_aod' if kind=='masked' else 'aeronet_aod550'].to_numpy(float)
    ids=CAND[:6]+(['raw_maiac'] if raw else [])+(['cams_unblended'] if kind=='daily' else [])
    pp=[f['p_'+k].to_numpy(float) if k!='raw_maiac' else f['raw_maiac_daily' if kind=='daily' else 'maiac_aod'].to_numpy(float) for k in ids]
    p=np.stack(pp,1);req(np.isfinite(y).all() and np.isfinite(p).all(),'Common candidate population has missing data')
    dy=p-y[:,None]
    mat=np.stack([np.ones_like(dy),dy**2,np.abs(dy),dy,np.broadcast_to(y[:,None],p.shape),np.broadcast_to(y[:,None]**2,p.shape),p,p**2,y[:,None]*p],axis=2)
    pi={}
    for k in PI:
        q=f[k+'_half_width'].to_numpy(float);good=np.isfinite(q);err=np.abs(dy[:,0])
        fb=f[k+'_fallback'].to_numpy(str);req((q[good]>=0).all(),'Negative half width')
        pi[k]=np.stack([good,good&(err<=q),np.where(good,2*q,0),good&(fb=='joint'),good&(fb=='prediction_only'),good&(fb=='global')],axis=1).astype(float)
    for dim,l,sel in strata(f,y,full):
        ii=np.flatnonzero(sel)
        if not len(ii):continue
        g=f.iloc[ii];stats=mat[ii];pi_data={k:v[ii] for k,v in pi.items()}
        for wt,w in [('equal_date',hier_weights(g,kind=='masked')),('pooled',np.ones(len(ii)))]:
            rec=dict(date=day,kind=kind,pool=pool,minimum_native=n,task=task,stratum=dim,level=l,weighting=wt,rows=len(ii))
            a=np.einsum('i,ijk->jk',w,stats)
            for j,k in enumerate(ids):
                for h,v in zip(MOMS,a[j]):rec[k+'_'+h]=float(v)
            for k,v in pi_data.items():
                for h,value in zip(PIFIELDS,w@v):rec[k+'_'+h]=float(value)
                rec[k+'_rows']=int(v[:,0].sum())
            if 'fusion_weight' in g:
                ww=g.fusion_weight.to_numpy(float);rec['fusion_mean_num']=float(w@ww);rec['fusion_below_005_num']=float(w@(ww<.05));rec['fusion_nonzero_num']=float(w@(ww>0))
            if kind!='masked':
                rec['sites_json']=json.dumps(sorted(set(g.site.astype(str))));rec['components_json']=json.dumps(sorted(set(g.component.astype(str))))
            yield rec
def day_worker(day,src,out,manifest_hash):
    src=Path(src)/'days'/day;out=Path(out)/'days';d=out/day;d.mkdir(parents=True,exist_ok=True)
    req(sha(src/'manifest.json')==manifest_hash,'Source manifest altered '+day)
    m=read(src/'manifest.json')
    for name,h in m['output_sha256'].items():req(sha(src/name)==h,'Source output altered '+day+'/'+name)
    f=d/'stats.parquet';c=d/'coverage.json';cf=d/'station_components.parquet'
    if f.exists() and c.exists():
        old=read(c);req(old['source_sha256']==manifest_hash and sha(f)==old['stats_sha256'] and sha(cf)==old['component_sha256'],'Resume mismatch');return old
    mask,frag,daily,pop,cov=[pd.read_parquet(src/(n+'.parquet')) for n in ['masked','ground_fragments','ground_daily','mask_populations','station_coverage']]
    req(len(mask)==m['masked_rows']==int(pop.n.sum()) and len(frag)==m['ground_fragment_rows'] and len(daily)==m['ground_daily_rows'],'Population totals mismatch')
    if len(mask):
        a=mask.groupby(['pool','minimum_native','case_id']).size().rename('count').reset_index()
        b=pop.merge(a,on=['pool','minimum_native','case_id'],how='left',validate='one_to_one');req((b.n==b['count'].fillna(0)).all() and len(a)==(pop.n>0).sum(),'Case memberships mismatch')
        req(not mask.duplicated(['pool','minimum_native','case_id','target_id']).any(),'Duplicate membership')
        q=mask[mask.pool.eq('outer_core')];req((q.fusion_weight==0).all() and (q.spatial_weight==0).all(),'Reserved support leak')
    if len(frag):
        z=frag[frag.task.eq('station_mask')];req((z.fusion_weight==0).all() and (z.spatial_weight==0).all(),'Station mask support leak')
    if len(daily):
        z=daily[daily.missing_geometry_fraction.eq(0)]
        for k in CAND[:6]:np.testing.assert_array_equal(z['p_'+k],z.raw_maiac_daily)
    rows=[]
    for kind,pool,n,task,g,full,raw in cohorts(mask,frag,daily):rows.extend(records(day,kind,pool,n,task,g,full,raw) or [])
    df=pd.DataFrame(rows);req(not len(df) or not df.duplicated(KEY).any(),'Duplicate date risk key')
    write(f,df);write(cf,component_stats(day,frag,daily));s=dict(date=day,source_sha256=manifest_hash,stats_sha256=sha(f),component_sha256=sha(cf),stats_rows=len(df),mask_rows=len(mask),ground_fragment_rows=len(frag),ground_daily_rows=len(daily),mask_cases=len(pop),empty_mask_cases=int(pop.n.eq(0).sum()),station_coverage_rows=len(cov));atomic(c,s);return s
def moments(a):
    den=a[0]
    if not den:return dict(rmse=np.nan,mae=np.nan,bias=np.nan,r=np.nan,r2=np.nan)
    _,sse,ab,err,y,y2,p,p2,yp=a/den
    vy=max(0,y2-y*y);vp=max(0,p2-p*p)
    return dict(rmse=np.sqrt(max(sse,0)),mae=ab,bias=err,r=(yp-y*p)/np.sqrt(vy*vp) if vy>1e-15 and vp>1e-15 else np.nan,r2=1-sse/vy if vy>1e-15 else np.nan)
def summary_stats(g,key,period):
    d=dict(zip(KEY,key),period=period,represented_dates=len(g),sample_rows=int(g.rows.sum()))
    for field,name in [('sites_json','stations'),('components_json','station_components')]:
        if field in g:d[name]=len(set().union(*(set(json.loads(s)) for s in g[field].dropna().unique())))
    c=g.select_dtypes(include='number').sum()
    for k in CAND:
        if k+'_den' in c and c[k+'_den']>0:
            m=dict(d,candidate=k,**moments(c[[k+'_'+v for v in MOMS]].to_numpy(float)),denominator=c[k+'_den'])
            if k=='selected':
                for r in PI:
                    pdn=c.get(r+'_den',0.)
                    m[r+'_rows']=int(c.get(r+'_rows',0));m[r+'_denominator']=pdn
                    for f in PIFIELDS[1:]:m[r+'_'+f]=c.get(r+'_'+f,0.)/pdn if pdn else np.nan
                for f in ['fusion_mean','fusion_below_005','fusion_nonzero']:
                    m[f]=c[f+'_num']/c[k+'_den'] if f+'_num' in c and d['kind']!='daily' else np.nan
            yield m
def bootstrap(g,key,draws,dates):
    # Common resampling dates include zero-support dates, with each draw's denominator recomputed.
    # Main tasks and conditional strata, separately for both weights. Specific radius/arm all or distance only.
    d=dict(zip(KEY,key));ii=dates.get_indexer(pd.Index(g.date));req((ii>=0).all(),'Unknown final date')
    ids=[k for k in CAND if k+'_den' in g and g[k+'_den'].fillna(0).sum()>0]
    den=g.selected_den.to_numpy(float);req((den>0).all(),'Nonpositive risk weight')
    for k in ids:req(np.allclose(g[k+'_den'],den),'Noncommon bootstrap denominator')
    x=g[[k+'_sse' for k in ids]].to_numpy(float)
    p=np.sqrt(x.sum(0)/den.sum())
    for method,c in draws.items():
        n=len(c);adequate=len(g)>=30
        base=dict(d,method=method,represented_dates=len(g),sample_rows=int(g.rows.sum()),draws=n)
        if adequate:
            cc=c[:,ii];dd=cc@den;valid=dd>0;nv=int(valid.sum());adequate=nv>=.95*n
            if adequate:
                samp=np.sqrt(np.maximum(cc[valid]@x,0)/dd[valid,None])
                dif=samp[:,[0]]-samp;qs=np.quantile(dif,[.025,.975,.95],axis=0);qi=np.quantile(samp,[.025,.975],axis=0)
        else:nv=0
        for j,k in enumerate(ids):
            yield dict(base,reference=k,selected_rmse=p[0],reference_rmse=p[j],difference=p[0]-p[j],interval_available=adequate,valid_draws=nv if len(g)>=30 else None,selected_ci_lower=qi[0,0] if adequate else np.nan,selected_ci_upper=qi[1,0] if adequate else np.nan,reference_ci_lower=qi[0,j] if adequate else np.nan,reference_ci_upper=qi[1,j] if adequate else np.nan,difference_ci_lower=qs[0,j] if adequate else np.nan,difference_ci_upper=qs[1,j] if adequate else np.nan,one_sided_95_upper=qs[2,j] if adequate else np.nan)
def pi_bootstrap(g,key,draws,dates):
    d=dict(zip(KEY,key));ii=dates.get_indexer(pd.Index(g.date))
    for k in PI:
        den=g[k+'_den'].to_numpy(float)
        if den.sum()==0:continue
        cov=g[k+'_coverage'].to_numpy(float);width=g[k+'_width'].to_numpy(float)
        nday=int((den>0).sum())
        for method,c in draws.items():
            adequate=nday>=30;nv=None;lo=hi=wlo=whi=np.nan
            if adequate:
                cc=c[:,ii];dd=cc@den;valid=dd>0;nv=int(valid.sum());adequate=nv>=.95*len(cc)
                if adequate:
                    v=cc[valid]@np.stack([cov,width],1)/dd[valid,None]
                    (lo,wlo),(hi,whi)=np.quantile(v,[.025,.975],axis=0)
            yield dict(d,nominal=int(k[2:])/100,method=method,represented_dates=nday,interval_rows=int(g[k+'_rows'].sum()),coverage=cov.sum()/den.sum(),mean_total_width=width.sum()/den.sum(),valid_draws=nv,interval_available=adequate,coverage_ci_lower=lo,coverage_ci_upper=hi,width_ci_lower=wlo,width_ci_upper=whi)
def component_stats(day,frag,daily):
    rows=[]
    for kind,pool,n,task,f,_,raw in cohorts(pd.DataFrame(),frag,daily):
        if not len(f):continue
        y=f.aeronet_aod550.to_numpy(float);ids=CAND[:6]+(['raw_maiac'] if raw else [])+(['cams_unblended'] if kind=='daily' else [])
        for dim,l,sel in strata(f,y,True):
            if dim not in ['all','reference_aod','reference_tail','distance_tail','event_core','event_expanded']:continue
            g=f.loc[sel]
            if not len(g):continue
            for cmp,h in g.groupby('component',sort=False):
                q=h.aeronet_aod550.to_numpy(float)
                rec=dict(date=day,kind=kind,pool=pool,minimum_native=n,task=task,stratum=dim,level=l,component=str(cmp),rows=len(h))
                for k in ids:
                    p=h['p_'+k if k!='raw_maiac' else ('raw_maiac_daily' if kind=='daily' else 'maiac_aod')].to_numpy(float)
                    rec[k+'_sse']=float(np.sum((p-q)**2))
                rows.append(rec)
    return pd.DataFrame(rows)
def station_summary(out,days):
    a=pd.concat([pd.read_parquet(out/'days'/d/'station_components.parquet') for d in days],ignore_index=True)
    if not len(a):write(out/'station_cluster_intervals.parquet',a);return
    basekeys=KEY[:-1];rows=[]
    # Common group-specific component draw shared among all candidate comparisons. This is a
    # spatial-cluster-only sensitivity, separate from uncertainty across dates.
    for key,g in a.groupby(basekeys,sort=True):
        h=g.groupby('component',sort=True).sum(numeric_only=True);components=len(h)
        ids=[k for k in CAND if k+'_sse' in g and g[k+'_sse'].notna().all()]
        counts=h.rows.to_numpy(float);sse=h[[k+'_sse' for k in ids]].to_numpy(float)
        seed=20261206;adequate=components>=30
        if adequate:
            rng=np.random.default_rng(seed);ix=rng.integers(components,size=(5000,components));draws=np.stack([np.bincount(j,minlength=components) for j in ix]).astype(float)
        for mode in ['pooled_cluster','equal_cluster']:
            x=sse if mode=='pooled_cluster' else sse/counts[:,None];d=counts if mode=='pooled_cluster' else np.ones(components)
            p=np.sqrt(x.sum(0)/d.sum())
            if adequate:
                sam=np.sqrt((draws@x)/(draws@d)[:,None]);q=np.quantile(sam[:,[0]]-sam,[.025,.975],axis=0)
            for i,k in enumerate(ids):
                rows.append(dict(zip(basekeys,key),weighting=mode,reference=k,represented_components=components,sample_rows=int(counts.sum()),selected_rmse=p[0],reference_rmse=p[i],difference=p[0]-p[i],interval_available=adequate,difference_ci_lower=q[0,i] if adequate else np.nan,difference_ci_upper=q[1,i] if adequate else np.nan,method='station_component_only',seed=seed))
    write(out/'station_cluster_intervals.parquet',pd.DataFrame(rows))
def event_summary(m,out):
    z=m[(m.period=='all')&(m.weighting=='equal_date')&m.stratum.isin(['event_core','event_expanded'])&m.level.ne('any')]
    rows=[]
    for key,g in z.groupby(['kind','pool','minimum_native','task','stratum','candidate']):
        rows.append(dict(zip(['kind','pool','minimum_native','task','stratum','candidate'],key),represented_events=len(g),sample_rows=int(g.sample_rows.sum()),equal_event_rmse=float(np.sqrt(np.mean(g.rmse**2))),equal_event_mae=float(g.mae.mean()),equal_event_bias=float(g.bias.mean()),interval_available=False,reason='fewer_than_30_independent_registered_event_windows'))
    write(out/'equal_event_metrics.parquet',pd.DataFrame(rows))
def aggregate(src,out,days,workers):
    # Independent day tables saved before aggregation, permitting audit and reproducibility.
    frames=[pd.read_parquet(out/'days'/d/'stats.parquet') for d in days];a=pd.concat(frames,ignore_index=True);del frames
    req(not a.duplicated(['date']+KEY).any(),'Duplicate date statistics')
    date=pd.to_datetime(a.date);a['year']=date.dt.year.astype(str);a['season']=np.array(['DJF','MAM','JJA','SON'])[(date.dt.month.to_numpy()%12)//3]
    report=[];boot=[];piboot=[];dateix=pd.Index(days)
    draws={}
    for method in ['utc_date','moving_block_28_days']:
        ii,starts,c=counts_for_draws(days,method,5000,20261206,28);draws[method]=c
        np.savez_compressed(out/(method+'_draws.npz'),indices=ii,starts=starts)
    for key,g in a.groupby(KEY,sort=True,dropna=False):
        g=g.sort_values('date');report.extend(summary_stats(g,key,'all'))
        if key[4]=='all':
            for period,h in g.groupby('year'):report.extend(summary_stats(h,key,'year_'+period))
            for period,h in g.groupby('season'):report.extend(summary_stats(h,key,'season_'+period))
        # Predeclared primary analyses and distance, aerosol, source, cloud, platform and events.
        # Event-specific groups frequently have <30 dates and are explicitly sparse.
        boot.extend(bootstrap(g,key,draws,dateix));piboot.extend(pi_bootstrap(g,key,draws,dateix))
    m=pd.DataFrame(report);write(out/'metrics.parquet',m);write(out/'paired_date_intervals.parquet',pd.DataFrame(boot));write(out/'prediction_interval_coverage.parquet',pd.DataFrame(piboot))
    event_summary(m,out);station_summary(out,days)
    pop=pd.concat([pd.read_parquet(src/'days'/d/'mask_populations.parquet') for d in days],ignore_index=True)
    pop['empty_case']=pop.n.eq(0).astype(int);pop['cases']=1
    totals=pop.groupby(['pool','minimum_native','arm','radius_km'],dropna=False)[['N','n','empty_case','cases']].sum().reset_index()
    write(out/'mask_population_totals.parquet',totals)
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=BASE/'final_evaluation_v1');p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=16);p.add_argument('--wait',action='store_true');args=p.parse_args();src=args.source.resolve();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(state='waiting_for_final_evaluation',dates_completed=0,dates_total=1447);atomic(out/'status.json',status)
        try:
            while True:
                s=read(src/'status.json') if (src/'status.json').exists() else {'state':'waiting'}
                req(s['state']!='failed','Scoring failure: '+str(s.get('error')))
                if s['state']=='complete_and_audited':break
                req(args.wait,'Final scoring incomplete');time.sleep(30)
            summary=read(src/'summary.json');plan=read(src/'plan.json');req(summary['signature']==plan['signature'] and not summary['model_changed'] and not summary['model_fit_performed'],'Final score freeze violated')
            days=plan['dates'];req(len(days)==1447 and sorted(days)==days and len(set(days))==len(days),'Invalid final calendar')
            sources=summary['day_manifest_sha256'];req(set(sources)==set(days),'Missing final manifest')
            p=dict(source=str(src),source_summary_sha256=sha(src/'summary.json'),source_plan_sha256=sha(src/'plan.json'),report_code_sha256=sha(Path(__file__)),dates=days,bootstrap=dict(repetitions=5000,seed=20261206,block_days=28,min_dates=30,min_valid=.95),model_selection_performed=False)
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Report plan changed')
            else:atomic(out/'plan.json',p)
            status.update(state='daily_statistics',updated_utc=now());atomic(out/'status.json',status);recs={}
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs={pool.submit(day_worker,d,str(src),str(out),sources[d]):d for d in days}
                for f in as_completed(jobs):
                    d=jobs[f];recs[d]=f.result();status.update(dates_completed=len(recs),updated_utc=now());atomic(out/'status.json',status)
                    if len(recs)%25==0 or len(recs)==len(days):print('REPORT DAYS',len(recs),len(days),flush=True)
            status.update(state='aggregate_and_bootstrap',updated_utc=now());atomic(out/'status.json',status)
            write(out/'daily_coverage.parquet',pd.DataFrame(recs.values()).sort_values('date'))
            aggregate(src,out,days,args.workers)
            req(sha(src/'summary.json')==p['source_summary_sha256'] and sha(src/'plan.json')==p['source_plan_sha256'],'Source final results changed')
            final=dict(state='complete_and_audited',source_signature=summary['signature'],dates=len(days),stats_rows=sum(x['stats_rows'] for x in recs.values()),output_sha256={f.name:sha(f) for f in out.iterdir() if f.suffix in ['.parquet','.npz']},model_changed=False,completed_utc=now(),scientific_closure=False);atomic(out/'summary.json',final)
            status.update(state='complete_and_audited',updated_utc=now());atomic(out/'status.json',status);print(json.dumps(final),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic(out/'status.json',status);raise
if __name__=='__main__':main()
