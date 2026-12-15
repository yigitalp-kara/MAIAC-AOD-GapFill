"""Post-study sensitivity using the unchanged calibration-only and independent test populations.
No fitting or adjustment of the model/90-95% intervals; 80% widths are computed from calibration residuals only."""
from pathlib import Path
import json,os
import pandas as pd,numpy as np
from run_final_reports import hier_weights,strata
from run_calibration_evaluation import interval_tables
from concurrent.futures import ProcessPoolExecutor
R=Path('results/rebuild_2026_12_08')
C=R/'calibration_evaluation_v1'; E=R/'final_evaluation_v1'; P=Path('results/rebuild_2026_12_09/reviewer_completion_v1');P.mkdir(exist_ok=True)
TASKS={'masked_maiac':'masked','fragment_ground':'aeronet_actual_gap','daily_ground':'aeronet_daily_any_gap'}
def calibrate():
 old=pd.read_parquet(C/'calibrated_interval_table.parquet')
 protocol=json.load(open('config/postfreeze_validation_protocol_v1.json'));protocol['intervals']['levels']=[.8,.9,.95]
 out=[]
 for kind,name in TASKS.items():
  cols=['date','prediction','maiac_aod','nearest_km','case_id','arm','minimum_native'] if kind=='masked_maiac' else ['date','site','prediction','aeronet_aod550','nearest_km' if kind=='fragment_ground' else 'missing_geometry_fraction']
  fs=sorted((C/'days').glob('*/'+name+'.parquet'));assert len(fs)==703
  parts=[]
  for f in fs:
   z=pd.read_parquet(f,columns=cols)
   if kind=='masked_maiac':z=z[z.minimum_native.eq(1)&z.arm.isin(['calendar','weather'])]
   parts.append(z)
  z=pd.concat(parts,ignore_index=True);print('Calibration',kind,len(z),flush=True)
  out.append(interval_tables(z,kind,protocol))
 t=pd.concat(out,ignore_index=True);k=['target_kind','aod_bin','support_bin','nominal_coverage'];a=t[t.nominal_coverage.ne(.8)].merge(old,on=k,suffixes=('_new','_old'),validate='one_to_one')
 assert len(a)==len(old)==140
 np.testing.assert_allclose(a.half_width_new,a.half_width_old,rtol=0,atol=1e-12)
 assert (a.fallback_new==a.fallback_old).all()
 assert t.groupby(k[:-1]).half_width.apply(lambda v:np.all(np.diff(v)>=0)).all()
 t.to_csv(P/'empirical_interval_calibration_80_90_95.csv',index=False)
 return t
TABLE={}
def init(t):
 global TABLE
 TABLE={k:g.pivot(index='aod_bin',columns='support_bin',values='half_width').to_numpy() for k,g in t[t.nominal_coverage.eq(.8)].groupby('target_kind')}
def q80(g,kind):
 a=np.searchsorted([.2,.5,.8,1.5],g.p_selected,side='left')
 if kind=='daily_ground':b=np.searchsorted([.25,.5,.75],g.missing_geometry_fraction,side='left')
 else:b=np.where(np.isposinf(g.nearest_km),4,np.searchsorted([10,25,100],g.nearest_km,side='left'))
 return TABLE[kind][a,b]
def one(day):
 r=E/'days'/day;out=[];tail=[];scenario=[]
 m=pd.read_parquet(r/'masked.parquet');m=m[m.minimum_native.eq(1)&m.arm.isin(['calendar','weather'])]
 f=pd.read_parquet(r/'ground_fragments.parquet');f=f[f.minimum_native.eq(1)&f.task.eq('actual_gap')]
 d=pd.read_parquet(r/'ground_daily.parquet');d=d[d.minimum_native.eq(1)&d.missing_geometry_fraction.gt(0)]
 groups=[(kind,'primary' if kind=='masked_maiac' else pool, z.loc[z.pool.eq('primary')] if kind=='masked_maiac' else z.loc[z[pool]]) for kind,z in [('masked_maiac',m),('fragment_ground',f),('daily_ground',d)] for pool in (['primary'] if kind=='masked_maiac' else ['primary','outer_core','held_station'])]
 groups.append(('masked_maiac','outer_core',m[m.pool.eq('outer_core')]))
 for kind,pool,g in groups:
  if not len(g):continue
  y=g['maiac_aod' if kind=='masked_maiac' else 'aeronet_aod550'].to_numpy(float); pp=g.p_selected.to_numpy(float);err=np.abs(pp-y);qs=np.c_[q80(g,kind),g.pi90_half_width,g.pi95_half_width]
  # Restrict conditional interval comparisons to common finite values at all three levels.
  ok=np.isfinite(qs).all(axis=1)
  if not np.all(ok):
   g=g.iloc[np.flatnonzero(ok)];y=y[ok];pp=pp[ok];err=err[ok];qs=qs[ok]
  if not len(g):continue
  assert (np.diff(qs,axis=1)>=-1e-8).all()
  levels=np.array([.8,.9,.95])
  cover=(err[:,None]<=qs);wid=2*qs;score=wid+2/(1-levels)*np.maximum(err[:,None]-qs,0)
  for dim,lev,sel in strata(g,y,True):
   if dim not in ['all','reference_aod','reference_tail','distance_km','distance_tail','event_core','era5_tcc','cams_duaod550','missing_geometry_fraction','platform']:continue
   ix=np.flatnonzero(sel)
   if not len(ix):continue
   z=g.iloc[ix];wt=hier_weights(z,kind=='masked_maiac')
   c=wt@cover[ix];w=wt@wid[ix];s=wt@score[ix];mae=wt@err[ix];rmse2=wt@(err[ix]**2)
   for j,n in enumerate([80,90,95]):out.append([day,kind,pool,dim,lev,n,len(ix),c[j],w[j],s[j],mae,rmse2])
  if pool=='primary':
   for lim in [.8,1.5]:
    z=g.iloc[np.flatnonzero(y>lim)]
    if not len(z):continue
    keys=['orbit_token','flat_grid_index'] if kind=='masked_maiac' else ['location_id','orbit_token'] if kind=='fragment_ground' else ['location_id']
    events=sorted(set(z.event_core.fillna('').astype(str))-{''})
    sites=sorted(set(z.site)) if 'site' in z else []
    tail.append([day,kind,lim,len(z),len(z[keys].drop_duplicates()),json.dumps(sites),json.dumps(events),int(z.event_core.fillna('').ne('').sum())])
  # Stress test for informative selection using observed-reference and meteorological proxy information.
  if kind=='masked_maiac' and pool=='primary':
   # Reweight existing transferred-mask targets; these are sensitivity populations, not direct observation of MNAR gaps.
   # Fixed factor 3 for high AOD (reference-derived, diagnostic only), dust/cloud co-occurrence, or both.
   base=hier_weights(g,True)
   aod=np.where(y>.8,3.,1.);met=np.where((g.era5_tcc.to_numpy()>.75)&(g.cams_duaod550.to_numpy()>.3),3.,1.)
   for name,fac in [('unweighted',np.ones(len(g))),('high_aod_enriched',aod),('cloud_dust_enriched',met),('joint_enriched',aod*met)]:
    ww=base*fac;ww/=ww.sum()
    for k in ['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']:
     e=g['p_'+k].to_numpy(float)-y
     scenario.append([day,name,k,len(g),float(ww@(e*e)),float(ww@e),float(ww@(y>.8)),float(ww@((g.era5_tcc.to_numpy()>.75)&(g.cams_duaod550.to_numpy()>.3)))])
 return out,tail,scenario
def aggregate(tail,sc,st,dates):
 sc=pd.DataFrame(sc,columns=['date','scenario','candidate','rows','mse','bias','high_aod_weight','cloud_dust_weight']);sc.to_parquet(P/'informative_selection_daily.parquet',index=False)
 a=sc.groupby(['scenario','candidate']).agg(dates=('date','nunique'),memberships=('rows','sum'),mse=('mse','mean'),bias=('bias','mean'),high_aod_weight=('high_aod_weight','mean'),cloud_dust_weight=('cloud_dust_weight','mean')).reset_index();a['rmse']=np.sqrt(a.mse);a.to_csv(P/'informative_selection_sensitivity.csv',index=False)
 tail=pd.DataFrame(tail,columns=['date','kind','threshold','memberships','distinct_day_target','sites_json','events_json','event_memberships']);tail.to_parquet(P/'extreme_tail_daily_counts.parquet',index=False)
 rows=[]
 for (kind,th),g in tail.groupby(['kind','threshold']):
  sites=set().union(*(set(json.loads(v)) for v in g.sites_json));events=set().union(*(set(json.loads(v)) for v in g.events_json))
  rows.append([kind,th,int(g.memberships.sum()),int(g.distinct_day_target.sum()),g.date.nunique(),len(sites),len(events),int(g.event_memberships.sum()),';'.join(sorted(events))])
 pd.DataFrame(rows,columns=['kind','threshold','memberships','distinct_date_targets','dates','sites','event_windows','event_memberships','events']).to_csv(P/'extreme_tail_counts.csv',index=False)
 st=pd.DataFrame(st,columns=['date','kind','pool','stratum','level','nominal','memberships','coverage','width','interval_score','mae','mse']);st.to_parquet(P/'interval_diagnostics_daily.parquet',index=False)
 # Use the full pre-existing date draws: omitted days contribute zero, denominator is represented dates.
 idx=pd.Index(dates);z=np.load(R/'final_reports_v1/moving_block_28_days_draws.npz')
 draws=z['indices'];print('draws shape',draws.shape,flush=True)
 if draws.ndim!=2 or draws.shape[1]!=len(dates):raise ValueError(draws.shape)
 counts=np.zeros((draws.shape[0],len(dates)),dtype=np.float32)
 for i,h in enumerate(draws):counts[i]=np.bincount(h.astype(int),minlength=len(dates))
 results=[]
 for period,t in [('all',st)]+[(str(y),g) for y,g in st.groupby(st.date.str[:4])]:
  for key,g in t.groupby(['kind','pool','stratum','level','nominal'],sort=False):
   x=g[['coverage','width','interval_score','mae','mse']].to_numpy(float);means=x.mean(axis=0);ci=[np.nan,np.nan]
   if len(g)>=30:
    c=counts[:,idx.get_indexer(g.date)];den=c.sum(axis=1);valid=den>0
    if valid.mean()>=.95:
     b=(c[valid]@x[:,0])/den[valid];ci=list(np.quantile(b,[.025,.975]))
   results.append([period,*key,len(g),g.memberships.sum(),*means,*ci])
 q=pd.DataFrame(results,columns=['period','kind','pool','stratum','level','nominal','dates','memberships','coverage','width','interval_score','mae','mse','coverage_ci_low','coverage_ci_high']);q['rmse']=np.sqrt(q.mse);q.to_csv(P/'interval_diagnostics.csv',index=False)
 print(q.query("period=='all' and pool=='primary' and stratum=='all'")[['kind','nominal','coverage','width','interval_score','coverage_ci_low','coverage_ci_high']].to_string(index=False),flush=True)
def events():
 m=pd.read_parquet(R/'final_reports_v1/metrics.parquet')
 z=m.query("pool=='primary' and minimum_native==1 and period=='all' and weighting=='equal_date' and stratum=='event_core' and level!='any' and candidate in ['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']")
 rows=[];rng=np.random.default_rng(20261209)
 for (kind,task),g in z.groupby(['kind','task']):
  if (kind,task) not in [('masked','real'),('fragment','actual_gap'),('daily','any_gap')]:continue
  p=g.pivot(index='level',columns='candidate',values='rmse').dropna()
  if len(p)<2:continue
  ms=p.to_numpy()**2;draws=rng.integers(0,len(p),size=(5000,len(p)));s=np.sqrt(ms.mean(axis=0));loo=np.sqrt((ms.sum(axis=0)-ms)/(len(ms)-1));b=np.sqrt(ms[draws].mean(axis=1))
  target=list(p.columns).index('selected')
  for i,k in enumerate(p.columns):
   v=s[target]-s[i];l=loo[:,target]-loo[:,i];bb=b[:,target]-b[:,i]
   rows.append([kind,task,k,len(p),s[target],s[i],v,min(l),max(l),*np.quantile(bb,[.025,.975])])
 pd.DataFrame(rows,columns=['kind','task','comparator','events','selected_equal_event_rmse','comparator_equal_event_rmse','difference','loo_min','loo_max','exploratory_event_resample_low','exploratory_event_resample_high']).to_csv(P/'event_leave_one_out.csv',index=False)
if __name__=='__main__':
 t=calibrate();events();dates=sorted(p.name for p in (E/'days').iterdir() if (p/'manifest.json').exists());assert len(dates)==1447
 st=[];tail=[];sc=[]
 with ProcessPoolExecutor(max_workers=int(os.environ.get('AUDIT_WORKERS','8')),initializer=init,initargs=(t,)) as ex:
  for i,(x,y,z) in enumerate(ex.map(one,dates,chunksize=8),1):
   st.extend(x);tail.extend(y);sc.extend(z)
   if i%100==0: print('test dates',i,flush=True)
 aggregate(tail,sc,st,dates)
 print('COMPLETE',flush=True)
