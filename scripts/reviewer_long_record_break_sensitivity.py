"""Descriptive fixed-location-season segmented error trends.
Known observing-system epochs (2012, 2016, 2020) only; no ex post break search."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path('results/rebuild_2026_12_09/production_homogeneity_orbits_v2');P=R.parent/'reviewer_completion_v1'
d=pd.read_parquet(R/'station_daily.parquet');loc=pd.read_parquet(R/'fixed_location_universe.parquet')
d=d[d.location_id.isin(loc.loc[loc.long_location,'location_id'])].copy();d['season']=(pd.to_datetime(d.date).dt.month%12)//3
models=['p_selected','p_cams','p_cams_unblended'];rng=np.random.default_rng(20261209);res=[];loo=[]
for task,x in [('all',d),('any_gap',d[d.missing_geometry_fraction>0])]:
 a=x[['location_id','component','season','year']].copy()
 for k in models:
  e=x[k]-x.aeronet_aod550;a[k+'_bias']=e;a[k+'_rmse']=e**2
 by=['component','location_id','season','year'];v=a.groupby(by);z=v[[k+'_'+t for k in models for t in ['bias','rmse']]].mean().join(v.size().rename('n')).reset_index()
 z=z[z.n>=10].copy()
 for k in models:z[k+'_rmse']=np.sqrt(z[k+'_rmse'])
 for br in [2012,2016,2020]:
  g=z.copy();g['post']=g.year>=br;grp=['component','location_id','season'];n=g.groupby(grp+['post']).year.nunique().unstack(fill_value=0);valid=n[(n>=3).all(axis=1)].index
  g=g.set_index(grp);g=g[g.index.isin(valid)].reset_index()
  if not len(g):continue
  g['t']=g.year-br;g['step']=g.post.astype(float);g['post_t']=g.t.clip(lower=0.)
  xs=['t','step','post_t']; ys=[k+'_'+m for k in models for m in ['bias','rmse']]
  demean=g[xs+ys]-g.groupby(grp)[xs+ys].transform('mean')
  g[xs+ys]=demean
  mats=[];outs=[];cs=[]
  for c,h in g.groupby('component'):
   X=h[xs].to_numpy();Y=h[ys].to_numpy();mats.append(X.T@X);outs.append(X.T@Y);cs.append(c)
  A=np.array(mats);B=np.array(outs);A0=A.sum(axis=0);B0=B.sum(axis=0)
  assert np.linalg.matrix_rank(A0)==3
  beta=np.linalg.solve(A0,B0);ncomp=len(A)
  lb=np.stack([np.linalg.lstsq(A0-a,B0-b,rcond=None)[0] for a,b in zip(A,B)]) if ncomp>1 else np.full((1,3,len(ys)),np.nan)
  draws=rng.integers(0,ncomp,(5000,ncomp))
  b=np.stack([np.linalg.lstsq(A[h].sum(axis=0),B[h].sum(axis=0),rcond=None)[0] for h in draws]) if ncomp>1 else np.full((1,3,len(ys)),np.nan)
  for i,k in enumerate(ys):
   for j,term in enumerate(['pre_slope_per_year','step_at_epoch','slope_change_per_year']):
    low,high=np.quantile(b[:,j,i],[.025,.975]);res.append([task,br,k,term,len(g),g.location_id.nunique(),len(valid),ncomp,beta[j,i],np.nanmin(lb[:,j,i]),np.nanmax(lb[:,j,i]),low,high,ncomp>=30])
 pd.DataFrame(res,columns=['task','break_year','series','term','cell_years','locations','location_season_cells','station_components','estimate','leave_component_out_min','leave_component_out_max','exploratory_resample_low','exploratory_resample_high','adequate_components_for_formal_ci']).to_csv(P/'segmented_station_error_sensitivity.csv',index=False)
print(pd.DataFrame(res,columns=['task','break_year','series','term','cell_years','locations','location_season_cells','station_components','estimate','leave_component_out_min','leave_component_out_max','exploratory_resample_low','exploratory_resample_high','adequate_components_for_formal_ci']).query("task=='all' and series=='p_selected_rmse'").to_string(index=False))
