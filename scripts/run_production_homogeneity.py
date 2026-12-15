#!/usr/bin/env python3
"""Long-record, fixed-location descriptive validation and coverage of the frozen archive."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.stats import theilslopes
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from src.revision.build_daily_features import atomic_json,sha256_file,SHAPE
from src.revision.tuning_masks import now
C=['p_selected','p_cams','p_cams_unblended']
def read(f):return json.loads(f.read_text())
def req(v,m):
    if not v:raise RuntimeError(m)
def load_day(arg):
    src,day,h=arg;d=src/'days'/day;req(sha256_file(d/'manifest.json')==h,'Day manifest changed');m=read(d/'manifest.json')
    frames=[]
    for f in ['station_daily','station_fragments','station_coverage']:
        n=f+'.parquet';req(sha256_file(d/n)==m['output_sha256'][n],'Station file changed');frames.append(pd.read_parquet(d/n))
    return m,frames
def risk(frame,kind,cohort,task,period,stratum='all'):
    if not len(frame):return []
    g=frame.copy();y=g.aeronet_aod550.to_numpy(float);req(np.isfinite(y).all(),'Nonfinite ground reference')
    rows=[]
    pred=C+(['raw_maiac'] if task=='no_gap' and kind=='fragment' else [])
    for k in pred:
        p=(g.maiac_aod if k=='raw_maiac' else g[k]).to_numpy(float);req(np.isfinite(p).all(),'Noncommon predictions')
        x=pd.DataFrame(dict(sq=(p-y)**2,ae=abs(p-y),e=p-y,y=y,p=p,y2=y*y,p2=p*p,yp=y*p))
        for weight in ['pooled','equal_date_site']:
            if weight=='pooled':v=x.mean()
            else:v=x.groupby([g.date.to_numpy(),g.site.to_numpy()]).mean().groupby(level=0).mean().mean()
            vy=max(0,v.y2-v.y**2);vp=max(0,v.p2-v.p**2)
            rows.append(dict(kind=kind,cohort=cohort,task=task,period=period,stratum=stratum,weighting=weight,candidate=k,rows=len(g),dates=g.date.nunique(),locations=g.location_id.nunique(),sites=g.site.nunique(),components=g.component.nunique(),rmse=np.sqrt(v.sq),mae=v.ae,bias=v.e,r=(v.yp-v.y*v.p)/np.sqrt(vy*vp) if vy*vp>1e-15 else np.nan,r2=1-v.sq/vy if vy>1e-15 else np.nan))
    return rows
def metrics(daily,frag,long):
    rows=[]
    for kind,data in [('daily',daily),('fragment',frag)]:
        for cohort,z in [('all_locations',data),('long_locations',data[data.location_id.isin(long)])]:
            for period,g in [('all',z),*((str(year),f) for year,f in z.groupby('year')), *((phase,f) for phase,f in z.groupby('phase'))]:
                miss=g.missing_geometry_fraction.gt(0) if kind=='daily' else g.actual_gap_n1
                tasks={'all':g,'any_gap' if kind=='daily' else 'actual_gap':g.loc[miss],'no_gap':g.loc[~miss]}
                if kind=='daily':tasks['all_gap']=g.loc[g.missing_geometry_fraction.ge(1-1e-10)]
                for task,f in tasks.items():
                    rows.extend(risk(f,kind,cohort,task,period))
                    if kind=='fragment':
                        for platform,h in f.groupby('platform'):rows.extend(risk(h,kind,cohort,task,period,platform))
    return pd.DataFrame(rows)
def panels(daily,long):
    z=daily.copy();rows=[]
    for (loc,year),g in z.groupby(['location_id','year']):
        for task,f in [('all',g),('any_gap',g[g.missing_geometry_fraction.gt(0)])]:
            if not len(f):continue
            for k in C:
                e=f[k]-f.aeronet_aod550;rows.append(dict(location_id=loc,site=f.site.iloc[0],station_lat=f.station_lat.iloc[0],station_lon=f.station_lon.iloc[0],component=f.component.iloc[0],year=year,task=task,candidate=k,n=len(f),bias=e.mean(),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),long_location=loc in long))
    return pd.DataFrame(rows)
def trends(panel):
    slopes=[];contrasts=[];rows=[]
    # Only fixed coordinates with >=15 independently observed annual counts (reference eligibility;
    # not determined by error); date density and gap counts still reported.
    q=panel[panel.long_location & panel.n.ge(30)]
    for (loc,task,k),g in q.groupby(['location_id','task','candidate']):
        if len(g)>=15:
            for metric in ['bias','rmse']:
                # Descriptive Theil-Sen slope, not a test of climate trend.
                r=theilslopes(g[metric],g.year)
                slopes.append(dict(location_id=loc,site=g.site.iloc[0],component=g.component.iloc[0],task=task,candidate=k,metric=metric,years=len(g),slope_per_year=r.slope,first=int(g.year.min()),last=int(g.year.max()),inferential_claim=False))
        a=g[g.year.between(2014,2019)];b=g[g.year.between(2020,2025)]
        if len(a)>=3 and len(b)>=3:
            for metric in ['bias','rmse']:
                rows.append(dict(location_id=loc,site=g.site.iloc[0],component=g.component.iloc[0],task=task,candidate=k,metric=metric,pre_years=len(a),post_years=len(b),pre=float(a[metric].mean()),post=float(b[metric].mean()),post_minus_pre=float(b[metric].mean()-a[metric].mean())))
    r=pd.DataFrame(rows)
    if len(r):
        for key,g in r.groupby(['task','candidate','metric']):
            # Cluster-only sensitivity, equal location, fixed pre/post year averages.
            h=g.groupby('component').post_minus_pre.agg(['sum','count']);n=len(h);ok=n>=30;lo=hi=np.nan
            if ok:
                rng=np.random.default_rng(20261209);ix=rng.integers(n,size=(5000,n));v=h['sum'].to_numpy()[ix].sum(axis=1)/h['count'].to_numpy()[ix].sum(axis=1);lo,hi=np.quantile(v,[.025,.975])
            contrasts.append(dict(zip(['task','candidate','metric'],key),n_locations=len(g),n_components=n,mean_post_minus_pre=g.post_minus_pre.mean(),ci_lower=lo,ci_upper=hi,interval_available=ok,method='station_component_bootstrap_only',interpretation='Descriptive sensitivity; temporal dependence, changing aerosol and sampling prevent causal attribution'))
    return pd.DataFrame(slopes),r,pd.DataFrame(contrasts)
def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--wait',action='store_true');args=a.parse_args();src=args.source.resolve();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);st=dict(state='waiting_for_production');atomic_json(out/'status.json',st)
        try:
            while True:
                q=read(src/'status.json') if (src/'status.json').exists() else {'state':'waiting'}
                req(q['state']!='failed','Production failed: '+str(q.get('error')))
                if q['state']=='complete_and_audited':break
                req(args.wait,'Production incomplete');time.sleep(60)
            p=read(src/'plan.json');s=read(src/'summary.json');req(s['signature']==p['signature'] and not p['integration'] and not s['model_changed'] and len(p['dates'])==8401,'Wrong archive')
            st.update(state='reading_verified_archive',updated_utc=now());atomic_json(out/'status.json',st)
            with ThreadPoolExecutor(max_workers=12) as e:a=list(e.map(load_day,[(src,d,h) for d,h in s['output_day_manifest_sha256'].items()]))
            rows=[];f=[[],[],[]]
            for m,frames in a:
                z={k:v for k,v in m.items() if k in ['date','source_complete','phase','phase_eligible','geometry_cells','geometry_rows','geometry_native_total','observed_native_total','terra_geometry_native_total','utc_geometry_native_sum','station_daily_rows','station_fragment_rows','bytes']}
                z.update({'status_'+k:v for k,v in m['status_counts'].items()});rows.append(z)
                for idx,v in enumerate(frames):
                    if len(v):f[idx].append(v)
            days=pd.DataFrame(rows);daily,frag,cov=[pd.concat(v,ignore_index=True) for v in f];del a,f
            req(len(days)==8401 and days['date'].nunique()==8401 and len(daily)==s['station_daily_rows'] and len(frag)==s['station_fragment_rows'],'Daily population mismatch')
            for g in [days,daily,frag,cov]:g['year']=pd.to_datetime(g.date).dt.year
            for g in [daily,frag,cov]:g['phase']=g.date.map(days.set_index('date').phase)
            for g in [daily,frag]:g['phase_eligible']=g.date.map(days.set_index('date').phase_eligible)
            counts=daily.groupby(['location_id','year']).size();years=counts[counts>=30].groupby(level=0).size();long=set(years[years>=15].index)
            loc=daily[['location_id','site','station_lat','station_lon','component']].drop_duplicates('location_id');loc['eligible_years']=loc.location_id.map(years).fillna(0).astype(int);loc['long_location']=loc.location_id.isin(long)
            # Independent final phase scores remain separately reported; production phase includes full support.
            m=metrics(daily,frag,long);panel=panels(daily,long);slopes,prepost,breaks=trends(panel)
            annual=days.groupby('year').sum(numeric_only=True).reset_index();annual['calendar_days']=days.groupby('year').size().to_numpy();annual['source_complete_days']=annual.source_complete.astype(int);annual['mean_terra_geometry_fraction']=annual.terra_geometry_native_total/annual.geometry_native_total;annual['mean_utc_geometry_hour']=annual.utc_geometry_native_sum/annual.geometry_native_total
            for k in range(5):annual['status_'+str(k)+'_fraction']=annual['status_'+str(k)]/(annual.calendar_days*np.prod(SHAPE))
            ts=pd.to_datetime(frag.overpass_utc_ns,unit='ns',utc=True);frag['local_solar_hour']=ts.dt.hour+ts.dt.minute/60+frag.station_lon/15
            timing=[]
            for (year,platform),g in frag.groupby(['year','platform']):
                w=g.geometry_native_pixels.to_numpy(float);t=g.local_solar_hour.to_numpy(float);timing.append(dict(year=year,platform=platform,matched_fragments=len(g),sites=g.site.nunique(),mean_local_solar_hour=np.average(t,weights=w),median_local_solar_hour=float(np.median(t)),q10=float(np.quantile(t,.1)),q90=float(np.quantile(t,.9)),native_geometry_weight=int(w.sum())))
            for n,g in [('daily_coverage',days),('annual_coverage',annual),('station_daily',daily),('station_fragments',frag),('station_coverage',cov),('fixed_location_universe',loc),('annual_metrics',m),('location_year_metrics',panel),('theil_sen_descriptive',slopes),('pre_post_2020_location',prepost),('pre_post_2020_cluster',breaks),('platform_timing',pd.DataFrame(timing))]:g.to_parquet(out/(n+'.parquet'),index=False)
            final=dict(state='complete_and_audited',source_signature=s['signature'],source_summary_sha256=sha256_file(src/'summary.json'),dates=len(days),station_daily_rows=len(daily),station_fragment_rows=len(frag),station_locations=len(loc),long_locations=len(long),long_rule='>=30 complete location-days in >=15 distinct years; stable location IDs',scientific_closure=False,trend_claim=False,output_sha256={f.name:sha256_file(f) for f in out.glob('*.parquet')},completed_utc=now());atomic_json(out/'summary.json',final);st.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',st);print(json.dumps(final),flush=True)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
