"""Geographic persistence and independent genuine-gap evaluation at persistent locations.
Missingness rates use geometry-present, source-complete days only; geometry absence is excluded."""
from pathlib import Path
import json,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from run_final_reports import hier_weights
R=Path('results/rebuild_2026_12_08');P=Path('results/rebuild_2026_12_09/reviewer_completion_v1')
PRE=R/'final_preparation_v1/days';E=R/'final_evaluation_v1/days'
dates=sorted(x.name for x in E.iterdir() if (x/'manifest.json').exists());assert len(dates)==1447
def block(ds):
 n=np.zeros((800,2000),np.uint16);g=n.copy();r=n.copy();run=np.zeros_like(n,np.uint8)
 for day in ds:
  if not json.load(open(PRE/day/'manifest.json'))['source_complete']:run.fill(0);continue
  with np.load(PRE/day/'daily_support.npz') as z:
   geo=z['geometry_present']&~z['spatial_exclusion'];obs=z['retrieval_present']&geo
  g+=geo;gap=geo&~obs;n+=gap
  run=np.minimum(run+1,4)*gap;r+=run>=4
 return n,g,r
if __name__=='__main__':
 # Preserve continuity across calendar in sequential 28-day blocks; >=4-day count is block-conservative.
 batches=[dates[i:i+28] for i in range(0,len(dates),28)]
 totals=np.zeros((3,800,2000),np.uint16)
 with ProcessPoolExecutor(max_workers=3) as ex:
  for i,z in enumerate(ex.map(block,batches),1):
   totals+=np.stack(z)
   if i%4==0:print('geography',i,'/',len(batches),flush=True)
 n,g,r=totals;mask=g>=.9*len(dates);rate=np.divide(n,g,out=np.full(g.shape,np.nan),where=g>0);persist=np.divide(r,g,out=np.full(g.shape,np.nan),where=g>0)
 hot=mask&(rate>=.75);np.savez_compressed(P/'geographic_gap_persistence.npz',natural_gap_days=n,geometry_days=g,run_ge4_days=r,rate=rate,run_ge4_rate=persist,hotspot=hot)
 count=pd.DataFrame([dict(total_cells=rate.size,geometry_90pct_cells=int(mask.sum()),hotspot_cells=int(hot.sum()),hotspot_fraction_geometry_90pct=float(hot.sum()/mask.sum()),hotspot_mean_missing_rate=float(np.nanmean(rate[hot])) if hot.any() else np.nan)])
 count.to_csv(P/'geographic_gap_persistence_summary.csv',index=False)
 # True-gap ground matches on independently withheld dates stratified by empirical location frequency.
 rows=[]
 for i,day in enumerate(dates,1):
  a=pd.read_parquet(E/day/'ground_fragments.parquet',columns=['minimum_native','task','primary','flat_grid_index','site','aeronet_aod550','p_selected','p_cams','p_residual_own','p_direct_coord','p_residual_no_coord','p_spatial_only'])
  a=a[a.minimum_native.eq(1)&a.primary&a.task.eq('actual_gap')];ids=a.flat_grid_index.to_numpy(int);freq=rate.ravel()[ids];eligible=mask.ravel()[ids]
  for level,sel in [('low_<25%',eligible&(freq<.25)),('25–50%',eligible&(freq>=.25)&(freq<.5)),('50–75%',eligible&(freq>=.5)&(freq<.75)),('persistent_>=75%',eligible&(freq>=.75)),('other_geometry',~eligible)]:
   z=a.iloc[np.flatnonzero(sel)]
   if not len(z):continue
   w=hier_weights(z,False)
   for k in ['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']:
    e=z['p_'+k].to_numpy()-z.aeronet_aod550.to_numpy();rows.append([day,level,k,len(z),z.site.nunique(),float(w@(e**2)),float(w@e)])
  if i%200==0:print('ground',i,flush=True)
 s=pd.DataFrame(rows,columns=['date','frequency_level','candidate','memberships','sites_on_day','mse','bias']);s.to_parquet(P/'geographic_persistence_ground_daily.parquet',index=False)
 q=s.groupby(['frequency_level','candidate']).agg(dates=('date','nunique'),memberships=('memberships','sum'),mse=('mse','mean'),bias=('bias','mean')).reset_index();q['rmse']=np.sqrt(q.mse);q.to_csv(P/'geographic_persistence_ground_metrics.csv',index=False)
 print('COMPLETE',count.to_string(index=False),flush=True)
