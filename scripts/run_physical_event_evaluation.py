#!/usr/bin/env python3
"""Candidate-independent literature case windows and station-component sensitivity.
Consumes only audited tuning inputs/predictions. Does not fit or select models."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta, date
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(PROJECT/'scripts'))
import run_aeronet_fragment_scores_v2 as scorer
from src.revision.aeronet_fragment_scores import predict_all, selections
from src.revision.aeronet_fragment_scores import STRATA as ORIGINAL_STRATA

GROUPS=['all','low_le_0.2','high_gt_0.8','extreme_gt_1.5']
ORIGINAL=['all','aod_le_0.2','tail_gt_0.8','tail_gt_1.5']
TASKS=['actual_gap','station_mask_observed']
def read(p): return json.loads(Path(p).read_text())
def hashfile(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def dump(p,x):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.partial'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n'); os.replace(tmp,p)
def require(v,msg):
    if not v: raise ValueError(msg)
def days(a,b):
    return [str(a+timedelta(days=i)) for i in range((b-a).days+1)]
def make_windows(conf, calendar):
    cases=[]; halo=timedelta(days=conf['context_days_each_side'])
    for src in conf['source_groups']:
        for i,(start,stop) in enumerate(src['intervals']):
            a,b=date.fromisoformat(start),date.fromisoformat(stop)
            require(a<=b and 2017<=a.year<=b.year<=2019,'Invalid tuning interval')
            for lo,hi,l,r in src['regions']: require(10<=lo<hi<=50 and -30<=l<r<=70,'Invalid geographic window')
            cases.append(dict(case_id=src['source_id']+'_'+str(i+1).zfill(2),source_id=src['source_id'],source_url=src['url'],type=src['type'],core_start=str(a),core_end=str(b),start=str(a-halo),end=str(b+halo),regions=src['regions']))
    cases.sort(key=lambda x:(x['start'],x['end'],x['case_id']))
    clusters=[]
    for row in cases:
        if not clusters or date.fromisoformat(row['start'])>date.fromisoformat(clusters[-1]['end'])+timedelta(days=1):
            clusters.append(dict(event_id=f'E{len(clusters)+1:03d}',start=row['start'],end=row['end'],cases=[]))
        e=clusters[-1];e['end']=max(e['end'],row['end']);row['event_id']=e['event_id'];e['cases'].append(row['case_id'])
    calendar=set(calendar); by_day={}
    for e in clusters:
        ds=days(date.fromisoformat(e['start']),date.fromisoformat(e['end']))
        e['calendar_days']=len(ds);e['eligible_days']=sum(d in calendar for d in ds);e['excluded_days']=[d for d in ds if d not in calendar]
        for d in ds:
            active=[r for r in cases if r['event_id']==e['event_id'] and r['start']<=d<=r['end']]
            require(active,'Unexpected empty day in event cluster')
            if d not in calendar: continue
            by_day[d]={'event_id':e['event_id'],'expanded':[x for r in active for x in r['regions']],
                      'core':[x for r in active if r['core_start']<=d<=r['core_end'] for x in r['regions']]}
    return cases,clusters,by_day
def region_mask(refs,boxes):
    lat=refs.station_lat.to_numpy();lon=refs.station_lon.to_numpy()
    keep=np.zeros(len(refs),bool)
    for a,b,c,d in boxes: keep|=(lat>=a)&(lat<=b)&(lon>=c)&(lon<=d)
    return keep
def group_masks(y):
    return np.array([np.ones(len(y),bool),y<=.2,y>.8,y>1.5])
def component_counts_and_sums(refs,pred,y,selected):
    # For any candidate every selected row has finite prediction.
    comps=sorted(set(refs.component.to_numpy()[selected[0]]))
    count=np.zeros((len(comps),len(GROUPS)),dtype='i8')
    v=np.zeros((len(comps),len(GROUPS),pred.shape[0],3))
    err=pred-np.nan_to_num(y,nan=0.)[None,:]
    for i,c in enumerate(comps):
        keep=selected&(refs.component.to_numpy()==c)[None,:]
        count[i]=keep.sum(axis=1)
        for k,values in enumerate((err**2,np.abs(err),err)):
            v[i,:,:,k]=(values@keep.T).T
    return np.asarray(comps,dtype='U64'),count,v
def event_day(refs,pred,y,selected):
    # Equal site weights within the date, separately per stratum and event region.
    count=selected.sum(axis=1)
    w=np.zeros(selected.shape,float)
    for i,sel in enumerate(selected):
        if sel.any():
            _,inv,counts=np.unique(refs.site.to_numpy()[sel],return_inverse=True,return_counts=True)
            w[i,sel]=1/(len(counts)*counts[inv])
    e=pred-np.nan_to_num(y,nan=0.)[None,:]
    bal=np.stack([(x@w.T).T for x in (e**2,np.abs(e),e)],axis=-1)
    pool=np.stack([(x@selected.T).T for x in (e**2,np.abs(e),e)],axis=-1)
    # Also store count of unique sites and enough keys for union over days.
    ids=[sorted(set(refs.site.to_numpy()[sel])) for sel in selected]
    return count,bal,pool,ids
STATE={}
def init(plan,event_days,out):
    global STATE
    p=read(PROJECT/plan['score_plan'])
    p['pools']=['primary'] # read only the declared primary prediction context
    scorer.init(p,out)
    STATE=dict(p=p,days=event_days,out=Path(out),meta=scorer.STATE['meta']['primary'],arrays=scorer.STATE['arrays']['primary'])
def worker(day):
    st=STATE;p=st['p'];out=st['out'];dest=out/'days'/day
    if dest.exists():
        m=read(dest/'manifest.json')
        require(m['date']==day and all(hashfile(dest/k)==v for k,v in m['hashes'].items()),'Changed completed day '+day);return m
    tmp=dest.with_name('.'+day+'.partial')
    if tmp.exists():
        os.replace(tmp,out/'quarantine'/f'{tmp.name}_{time.time_ns()}')
    tmp.mkdir()
    src=scorer.checked_day(PROJECT/p['inputs'],day,p['day_sources'][day]['inputs'],['reference_links.parquet'])
    support=scorer.checked_day(PROJECT/p['support'],day,p['day_sources'][day]['support'],['primary_queries.parquet','primary_n1_moments.npz','primary_n5_moments.npz'])
    q=pd.read_parquet(support/'primary_queries.parquet');ref=pd.read_parquet(src/'reference_links.parquet').set_index('reference_row',drop=False).loc[q.reference_row].reset_index(drop=True)
    for n in ['date','target_id','flat_grid_index','orbit_token','site','location_id','source_complete','observed_native_pixels']:
        np.testing.assert_array_equal(q[n],ref[n])
    a=st['arrays'];ix=q.matrix_row.to_numpy(int);mi=a['identity'].loc[ix]
    for n in ['date','target_id','flat_grid_index','orbit_token']:
        np.testing.assert_array_equal(q[n],mi[n])
    reference={k:v[ix] for k,v in a['references'].items()};bg={k:v[ix] for k,v in a['backgrounds'].items()};sd={k:v[ix] for k,v in a['dispersions'].items()}
    y=ref.aeronet_aod550.to_numpy(float);eligible=ref.primary_reference_eligible.to_numpy(bool)
    masks=group_masks(y)
    event=st['days'].get(day)
    ev_meta=[]
    for minimum in (1,5):
        with np.load(support/f'primary_n{minimum}_moments.npz',allow_pickle=False) as cache:
            for task,scenario in [('actual_gap','available'),('station_mask_observed','station_mask_50km')]:
                if task!='actual_gap' and not event:continue
                m={k.split('__',1)[1]:cache[k] for k in cache.files if k.startswith(scenario+'__')}
                pred=predict_all(p['recipes'],st['meta'],bg,sd,reference['cams'],m,reference)
                sel=selections(ref,minimum,task,m['nearest_km'][0])[[ORIGINAL_STRATA.index(x) for x in ORIGINAL]]
                np.testing.assert_array_equal(sel, masks & eligible[None,:] & ((ref.observed_native_pixels.to_numpy()<minimum) if task=='actual_gap' else (ref.observed_native_pixels.to_numpy()>=minimum))[None,:])
                # One independent numerical cross-check: existing complete score statistics for all candidates and all conditions.
                base=PROJECT/'results/rebuild_2026_12_08/aeronet_fragment_scores_v2'/'days'/day/f'primary_n{minimum}_statistics.npz'
                ti=p['tasks'].index(task)
                with np.load(base,allow_pickle=False) as orig:
                    prev=orig['pooled'][:,ti,[ORIGINAL_STRATA.index(x) for x in ORIGINAL],:3].transpose(1,0,2)
                if task=='actual_gap':
                    comp,cnt,sums=component_counts_and_sums(ref,pred,y,sel)
                    np.testing.assert_allclose(sums.sum(axis=0),prev,atol=1e-10,rtol=1e-11)
                    np.savez_compressed(tmp/f'station_n{minimum}.npz',component=comp,count=cnt,sums=sums)
                if event:
                    for win in ['core','expanded']:
                        selected=sel&region_mask(ref,event[win])[None,:]
                        cnt,b,ps,sites=event_day(ref,pred,y,selected)
                        # verify no event cohort extends outside the original eligibility.
                        require((cnt<=sel.sum(axis=1)).all(),'Event eligibility mismatch')
                        np.savez_compressed(tmp/f'event_n{minimum}_{task}_{win}.npz',count=cnt,balanced=b,pooled=ps)
                        ev_meta.append(dict(event_id=event['event_id'],minimum_native=minimum,task=task,window=win,date=day,counts=cnt.tolist(),sites=sites,reference_rows=len(ref),region_rows=int(region_mask(ref,event[win]).sum())))
    dump(tmp/'event_coverage.json',ev_meta)
    manifest=dict(date=day,event_cluster=event['event_id'] if event else None,hashes={x.name:hashfile(x) for x in tmp.iterdir()})
    dump(tmp/'manifest.json',manifest);os.replace(tmp,dest);return manifest
def summary_rows(ids,ss,count,label,weighting,minimum,task,window=None):
    # ss group x candidate x moments, count per group
    out=[]
    for j,g in enumerate(GROUPS):
        n=count[j];v=ss[j]/n if n else np.full_like(ss[j],np.nan)
        for i,k in enumerate(ids):
            out.append(dict(candidate_id=k,label=label,minimum_native=minimum,task=task,window=window,stratum=g,weighting=weighting,
                            weighting_denominator=int(n),rmse=float(np.sqrt(max(0,v[i,0]))) if n else np.nan,mae=v[i,1],bias=v[i,2]))
    return out
def paired_bootstrap(vals,den,ids,seed,method,minimum,stratum):
    # vals = cluster x candidate SSE/mse contribution; den = positive count or ones
    good=den>0;vals=vals[good];den=den[good];N=len(den)
    if not N:return []
    baseline=ids.index('cams');risk=np.sqrt(vals.sum(axis=0)/den.sum());delta=risk-risk[baseline]
    low=np.full(len(ids),np.nan);high=low.copy();upper=low.copy()
    if N>=30:
        rng=np.random.default_rng(seed);draw=rng.multinomial(N,np.repeat(1/N,N),size=5000)
        den_draw=draw@den
        scores=np.sqrt((draw@vals)/den_draw[:,None])
        diff=scores-scores[:,baseline,None]
        low,high,upper=np.quantile(diff,[.025,.975,.95],axis=0)
    return [dict(candidate_id=k,reference='cams',minimum_native=minimum,stratum=stratum,method=method,represented_clusters=N,interval_available=N>=30,delta_rmse=delta[i],ci95_lower=low[i],ci95_upper=high[i],one_sided95_upper=upper[i]) for i,k in enumerate(ids)]
def aggregate(plan,out,windows):
    ids=plan['candidate_ids'];C=len(ids);events=plan['events'];ev_ids=[e['event_id'] for e in events]
    by_day=windows
    # One row per cluster, stratum, candidate. All missing groups retained.
    station={n:{} for n in (1,5)}
    acc={ (n,t,w,e):dict(b=np.zeros((4,C,3)),p=np.zeros((4,C,3)),cnt=np.zeros(4,dtype='i8'),dates=np.zeros(4,dtype='i8'),sites=[set() for _ in GROUPS]) for n in (1,5) for t in TASKS for w in ['core','expanded'] for e in ev_ids}
    cov=[]
    for day in plan['dates']:
        d=out/'days'/day
        for n in (1,5):
            with np.load(d/f'station_n{n}.npz',allow_pickle=False) as z:
                for c,cnt,s in zip(z['component'],z['count'],z['sums']):
                    if c not in station[n]:station[n][c]=[np.zeros(4,dtype='i8'),np.zeros((4,C,3))]
                    station[n][c][0]+=cnt;station[n][c][1]+=s
        for r in read(d/'event_coverage.json'):
            n,t,w,e=r['minimum_native'],r['task'],r['window'],r['event_id'];a=acc[n,t,w,e]
            with np.load(d/f'event_n{n}_{t}_{w}.npz',allow_pickle=False) as z:
                a['b']+=z['balanced'];a['p']+=z['pooled'];a['cnt']+=z['count'];a['dates']+=z['count']>0
            for j,s in enumerate(r['sites']):a['sites'][j].update(s)
            cov.append(r)
    rows=[];boots=[];coverage=[];station_rows=[]
    for n in (1,5):
        # Completely independent aggregate-check on every actual-gap candidate and stratum.
        comp=list(sorted(station[n]));cnt=np.stack([station[n][c][0] for c in comp]);s=np.stack([station[n][c][1] for c in comp]);present=cnt>0
        old=pd.read_parquet(PROJECT/plan['score_source']/'reports'/f'primary_n{n}_metrics.parquet')
        old=old[(old.task=='actual_gap')&(old.weighting=='pooled_fragment')&(old.period=='all')].set_index(['stratum','candidate_id'])
        pool=s.sum(axis=0);total=cnt.sum(axis=0)
        for j,g in enumerate(ORIGINAL):
            x=old.loc[(g,ids),:].reset_index() # preserves candidate ordering
            np.testing.assert_array_equal(x.candidate_id,ids)
            np.testing.assert_array_equal(x.fragments,np.repeat(total[j],C))
            if total[j]:
                np.testing.assert_allclose(np.sqrt(pool[j,:,0]/total[j]),x.rmse,atol=1e-12,rtol=1e-11)
        means=np.divide(s,cnt[:,:,None,None],out=np.zeros_like(s),where=present[:,:,None,None])
        station_rows+=summary_rows(ids,pool,total,'all_station_components','pooled_fragment',n,'actual_gap')
        station_rows+=summary_rows(ids,means.sum(axis=0),present.sum(axis=0),'all_station_components','equal_station_component',n,'actual_gap')
        for j,g in enumerate(GROUPS):
            coverage.append(dict(minimum_native=n,task='actual_gap',window='all_dates',event_id='station_components',stratum=g,fragments=int(total[j]),clusters=int(present[:,j].sum()),dates=None,stations=None))
            boots+=paired_bootstrap(s[:,j,:,0],cnt[:,j],ids,20261206,'station_component_pooled',n,g)
            boots+=paired_bootstrap(means[:,j,:,0],present[:,j].astype(int),ids,20261206,'station_component_equal',n,g)
        np.savez_compressed(out/f'station_component_n{n}.npz',component=np.array(comp),count=cnt,sums=s)
        for t in TASKS:
            for w in ['core','expanded']:
                ls=[acc[n,t,w,e] for e in ev_ids]
                ec=np.stack([a['cnt'] for a in ls]);ed=np.stack([a['dates'] for a in ls]);eb=np.stack([a['b'] for a in ls]);ep=np.stack([a['p'] for a in ls])
                means=np.divide(eb,ed[:,:,None,None],out=np.zeros_like(eb),where=ed[:,:,None,None]>0)
                for i,e in enumerate(ev_ids):
                    rows+=summary_rows(ids,eb[i],ed[i],e,'equal_date_site_fragment',n,t,w)
                    rows+=summary_rows(ids,ep[i],ec[i],e,'pooled_fragment',n,t,w)
                    for j,g in enumerate(GROUPS):
                        coverage.append(dict(minimum_native=n,task=t,window=w,event_id=e,stratum=g,fragments=int(ec[i,j]),clusters=int(ec[i,j]>0),dates=int(ed[i,j]),stations=len(ls[i]['sites'][j])))
                rows+=summary_rows(ids,means.sum(axis=0),(ed>0).sum(axis=0),'all_events','equal_event_date_site_fragment',n,t,w)
                rows+=summary_rows(ids,ep.sum(axis=0),ec.sum(axis=0),'all_events','pooled_fragment',n,t,w)
                for j,g in enumerate(GROUPS):
                    coverage.append(dict(minimum_native=n,task=t,window=w,event_id='all_events',stratum=g,fragments=int(ec[:,j].sum()),clusters=int((ed[:,j]>0).sum()),dates=int(ed[:,j].sum()),stations=len(set().union(*(a['sites'][j] for a in ls)))))
                    for method,v,d in [('event_equal',means[:,j,:,0],(ed[:,j]>0).astype(int)),('event_pooled',ep[:,j,:,0],ec[:,j])]:
                        z=paired_bootstrap(v,d,ids,20261206,method,n,g)
                        for r in z:r.update(task=t,window=w)
                        boots+=z
    pd.DataFrame(rows).to_parquet(out/'event_metrics.parquet',index=False)
    pd.DataFrame(station_rows).to_parquet(out/'station_component_metrics.parquet',index=False)
    pd.DataFrame(boots).to_parquet(out/'paired_cluster_intervals.parquet',index=False)
    pd.DataFrame(coverage).to_parquet(out/'coverage.parquet',index=False)
    pd.DataFrame(cov).to_json(out/'daily_event_coverage.jsonl',orient='records',lines=True)
    return dict(event_metric_rows=len(rows),station_metric_rows=len(station_rows),contrast_rows=len(boots),event_catalogue_clusters=len(events),event_calendar_days=len(by_day),station_components={str(n):len(station[n]) for n in (1,5)},all_actual_gap_pooled_metrics_reproduced=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--workers',type=int,default=16);args=ap.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True);confpath=PROJECT/'config/physical_event_catalogue_v1.json';conf=read(confpath);source=PROJECT/conf['prediction_source']
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(read(source/'status.json')['state']=='complete_and_independently_verified','Unverified source scores')
        p=read(source/'plan.json');scorer.check_identity(p)
        cases,events,windows=make_windows(conf,p['dates'])
        plan=dict(config_sha256=hashfile(confpath),code_sha256=hashfile(__file__),score_source=conf['prediction_source'],score_plan=str((source/'plan.json').relative_to(PROJECT)),score_plan_sha256=hashfile(source/'plan.json'),score_source_signature=p['signature'],dates=p['dates'],candidate_ids=p['candidate_ids'],cases=cases,events=events,windows=windows,production_model_selected=False,calibration_or_final_values_opened=False)
        if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Frozen plan changed')
        else:dump(out/'plan.json',plan)
        if (out/'summary.json').exists():
            result=read(out/'summary.json');require(all(hashfile(out/k)==v for k,v in result['hashes'].items()),'Completed result changed');return
        for name in ['days','quarantine']:(out/name).mkdir(exist_ok=True)
        status=dict(state='running',dates_total=len(plan['dates']),dates_completed=0,documented_cases=len(cases),merged_event_clusters=len(events),event_days=len(windows),workers=args.workers,started_utc=now());dump(out/'status.json',status)
        try:
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(plan,windows,str(out))) as pool:
                work={pool.submit(worker,d):d for d in plan['dates']}
                for k,f in enumerate(as_completed(work),1):
                    r=f.result()
                    if k%25==0 or k==len(work):
                        status.update(dates_completed=k,last_date=r['date'],updated_utc=now());dump(out/'status.json',status);print('PROGRESS',k,len(work),flush=True)
            status.update(state='aggregating',updated_utc=now());dump(out/'status.json',status)
            result=aggregate(plan,out,windows);result.update(state='complete_and_audited',production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,completed_utc=now(),hashes={x.name:hashfile(x) for x in out.iterdir() if x.is_file() and x.name not in ['.lock','status.json','summary.json']})
            dump(out/'summary.json',result);status.update(state='complete_and_audited',updated_utc=now());dump(out/'status.json',status);print(json.dumps(result),flush=True)
        except Exception as e:
            status.update(state='failed',error=repr(e),updated_utc=now());dump(out/'status.json',status);raise
if __name__=='__main__':main()
