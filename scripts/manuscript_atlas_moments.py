#!/usr/bin/env python3
"""Compute exact Taylor sufficient statistics from audited stored moments, without re-fitting models."""
from pathlib import Path
import numpy as np,pandas as pd,json
from concurrent.futures import ThreadPoolExecutor
from sys import argv
R=Path('results/rebuild_2026_12_08')
O=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09/tables')
def taylor(m):
 e,mae,b,y,y2,p,p2,yp,negative=np.moveaxis(m,-1,0)
 vy=np.maximum(y2-y*y,0);vp=np.maximum(p2-p*p,0)
 r=np.divide(yp-y*p,np.sqrt(vy*vp),out=np.full_like(vy,np.nan),where=(vy*vp)>1e-28).clip(-1,1)
 crm=np.sqrt(np.maximum(e-b*b,0))
 sd=np.sqrt(vp)/np.sqrt(vy);normcrm=crm/np.sqrt(vy)
 np.testing.assert_allclose(normcrm**2,1+sd**2-2*sd*r,rtol=2e-7,atol=2e-8,equal_nan=True)
 return dict(rmse=np.sqrt(e),mae=mae,bias=b,pearson_r=r,r2=1-e/vy,sd_obs=np.sqrt(vy),sd_pred=np.sqrt(vp),sd_ratio=sd,crmse=crm,normalized_crmse=normcrm,mean_obs=y,mean_pred=p,negative_fraction=negative)
def verify(df,base,key,idcol):
 q=base.merge(df,on=idcol,validate='one_to_one',suffixes=('_old','_new'));assert len(q)==len(base)==len(df),(key,len(q),len(base),len(df))
 for c in ['rmse','mae','bias','pearson_r','r2']:
  np.testing.assert_allclose(q[c+'_new'],q[c+'_old'],atol=3e-9,rtol=2e-7,equal_nan=True)
 print('verified',key,len(q),flush=True)
def aggregate(root,stem,idx,dates):
 def load(d):
  f=root/'days'/d/stem
  with np.load(f,allow_pickle=False) as z:
   a=z['balanced'][idx].copy()
  return a
 count=None;s=None
 with ThreadPoolExecutor(4) as pool:
  for i,a in enumerate(pool.map(load,dates)):
   valid=np.isfinite(a[...,0]);b=np.nan_to_num(a,nan=0.)
   if s is None:s=np.zeros_like(b);count=np.zeros(valid.shape,dtype=np.int64)
   s+=b;count+=valid
   if (i+1)%250==0:print(root.name,stem,i+1,flush=True)
 assert (count>0).all()
 return s/count[...,None],count
def conditional(n):
 root=R/'conditional_diagnostics_v1';plan=json.load(open(root/'plan.json'));meta=pd.read_parquet(root/f'n{n}_catalogue.parquet').query("pool=='primary'").reset_index(drop=True)
 # catalogue is in the same verified result ID order as daily arrays
 m,num=aggregate(root,f'n{n}_primary_moments.npz',(slice(None),0,slice(None)),plan['dates'])
 f=meta.assign(**taylor(m),dates=num,cohort='transferred_mask',minimum_native=n)
 base=pd.read_parquet(root/f'n{n}_primary_metrics.parquet',filters=[('period','==','all'),('estimator','==','balanced_date'),('stratum','==','real::all::all')])
 verify(f,base,f'masked n{n}','result_id');f.to_parquet(O/f'taylor_masked_n{n}.parquet',index=False)
def ground(n,daily=False):
 folder='aeronet_daily_scores_v2' if daily else 'aeronet_fragment_scores_v2'
 root=R/folder;plan=json.load(open(root/'plan.json'));meta=pd.read_parquet(R/'aeronet_fragment_scores_v2/catalogue.parquet').query("pool=='primary'").reset_index(drop=True)
 # daily catalogue includes two unblended baselines
 ids=plan['candidate_ids']; extra=[v for v in ids if v not in set(meta.candidate_id)]
 if extra:meta=pd.concat([meta,pd.DataFrame({'candidate_id':extra,'kind':'unblended_baseline','branch':'unblended'})],ignore_index=True)
 assert meta.candidate_id.tolist()==ids
 tasks=['product_any_gap','product_all_gap','product_all'] if daily else ['actual_gap','station_mask_all','station_mask_observed']
 t=[plan['tasks'].index(x) for x in tasks]
 stem=f'primary_n{n}_daily.npz' if daily else f'primary_n{n}_statistics.npz'
 m,num=aggregate(root,stem,(slice(None),t,0,slice(None)),plan['dates'])
 rows=[]
 for i,task in enumerate(tasks):
  f=meta.assign(**taylor(m[:,i,:]),dates=num[:,i],cohort=task,minimum_native=n)
  b=pd.read_parquet(root/'reports'/f'primary_n{n}_metrics.parquet',filters=[('period','==','all'),('weighting','==','equal_date_site_location' if daily else 'equal_date_site_fragment'),('stratum','==','all'),('task','==',task)])
  verify(f,b,f'{task} n{n}','candidate_id');rows.append(f)
 pd.concat(rows,ignore_index=True).to_parquet(O/f'taylor_{"daily" if daily else "ground"}_n{n}.parquet',index=False)
def final():
 root=R/'final_reports_v1';dates=sorted((root/'days').glob('*/stats.parquet'));ids=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only','raw_maiac','cams_unblended'];mom=['den','sse','abs','err','y','y2','p','p2','yp']
 cols=['kind','task','pool','minimum_native','weighting','stratum','level']+[f'{i}_{j}' for i in ids for j in mom]
 def load(f):return pd.read_parquet(f,columns=cols,filters=[('stratum','==','all'),('weighting','==','equal_date')])
 with ThreadPoolExecutor(4) as p: ds=list(p.map(load,dates))
 s=pd.concat(ds,ignore_index=True).groupby(['kind','task','pool','minimum_native'],as_index=False).sum(numeric_only=True)
 rows=[]
 for _,g in s.iterrows():
  for k in ids:
   den=g[k+'_den']
   if not den>0:continue
   m=np.array([g[k+'_'+x]/den for x in mom[1:]]+[np.nan]);t=taylor(m)
   rows.append(dict(kind=g.kind,task=g.task,pool=g.pool,minimum_native=g.minimum_native,candidate=k,dates=den,**{k:float(v) for k,v in t.items()}))
 f=pd.DataFrame(rows);b=pd.read_parquet(root/'metrics.parquet').query("period=='all' and stratum=='all' and weighting=='equal_date'")
 key=['kind','task','pool','minimum_native','candidate'];q=b.merge(f,on=key,suffixes=('_old','_new'),validate='one_to_one')
 assert len(q)==len(b)==len(f),(len(q),len(b),len(f))
 for c in ['rmse','mae','bias','r2']:np.testing.assert_allclose(q[c+'_old'],q[c+'_new'],atol=3e-9,rtol=2e-7)
 np.testing.assert_allclose(q.r,q.pearson_r,atol=3e-9,rtol=2e-7)
 f.to_parquet(O/'taylor_final_all_cohorts.parquet',index=False);print('verified final',len(f),flush=True)
if __name__=='__main__':
 for n in ['1','5']:
  conditional(int(n));ground(int(n));ground(int(n),True)
 final()
 print('ALL TAYLOR MOMENTS VERIFIED',flush=True)
