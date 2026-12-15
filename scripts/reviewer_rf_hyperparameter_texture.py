"""Spatial texture over every one of the 80 hyperparameter screening fits.
Reuses exact previously audited same-orbit, same-mask target pairs and RF predictions."""
from pathlib import Path
import sys,json, numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.revision.spatial_structure import GROUPS,pair_weights
from run_final_reports import hier_weights
R=Path('results/rebuild_2026_12_06/rf_stage_a_v1');Q=Path('results/rebuild_2026_12_08');P=Path('results/rebuild_2026_12_09/reviewer_completion_v1')
def poolrun(pool):
 m=R/'matrices'/pool;y=np.load(m/'eval_y.npy',mmap_mode='r');off=json.load(open(Q/'conditional_diagnostics_v1/plan.json'))['sources']['1']['offsets'][pool]
 model=sorted((R/'models').glob(pool+'__*'));assert len(model)==20
 pred=[np.load(f/'predictions.npy',mmap_mode='r') for f in model];assert all(a.shape==y.shape for a in pred)
 names=[f.name.split('__') for f in model];dates=sorted(off);res=[];metrics=[]
 for i,day in enumerate(dates):
  cache=R/'cache/evaluation'/day;cl=pd.read_parquet(cache/(pool+'_cases.parquet'));l=pd.read_parquet(cache/(pool+'_links.parquet'))
  start=off[day]['start'];end=start+off[day]['rows'];gi=l.eval_row.to_numpy(int)+start;cr=l.case_row.to_numpy(int)
  assert np.all((gi>=start)&(gi<end))
  assert np.array_equal(np.bincount(cr,minlength=len(cl)),cl.n_256)
  if i in [0,533,1066]:
   target=pd.read_parquet(cache/(pool+'_targets.parquet'))
   np.testing.assert_allclose(y[start:end],target.maiac_aod.to_numpy(float),rtol=1e-6,atol=1e-6)
  truth=y[gi].astype(float);p=np.stack([q[gi] for q in pred]).astype(float)
  c=cl.iloc[cr].reset_index(drop=True);c=c[c.arm.isin(['calendar','weather'])&c.source_complete.astype(bool)];sel=c.index.to_numpy()
  if len(sel):
   w=hier_weights(c,True);err=p[:,sel]-truth[sel];rmse2=(err**2)@w;bias=err@w
   for j,n in enumerate(names):metrics.append([day,*n,len(sel),rmse2[j],bias[j]])
  f=pd.read_parquet(Q/'spatial_structure_v1/days'/day/f'n1_{pool}_pairs.parquet')
  if not len(f):continue
  w,_,cov=pair_weights(f,cl);v=np.vstack([p,truth]);d=v[:,f['second'].to_numpy(int)]-v[:,f['first'].to_numpy(int)];g=np.abs(d)*100/f.distance_km.to_numpy()
  sem=(.5*d*d)@w.T;grad=g@w.T
  for k,n in enumerate(names+[[pool,'raw','raw']]):
   for j,grp in enumerate(GROUPS):
    count=int(cov.sample_pairs.iloc[j])
    if count:res.append([day,*n,grp,count,sem[k,j],grad[k,j]])
  if i%200==0:print(pool,i,flush=True)
 s=pd.DataFrame(res,columns=['date','pool','architecture','setting','lag','pairs','semivariance','gradient']);s.to_parquet(P/f'rf_texture_daily_{pool}.parquet',index=False)
 q=pd.DataFrame(metrics,columns=['date','pool','architecture','setting','memberships','mse','bias']);q.to_parquet(P/f'rf_hyperparam_daily_{pool}.parquet',index=False)
 return pool
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2) as ex:
  for s in ex.map(poolrun,['primary','west','central','east']):print('completed',s,flush=True)
 s=pd.concat([pd.read_parquet(P/f'rf_texture_daily_{k}.parquet') for k in ['primary','west','central','east']])
 a=s.groupby(['pool','architecture','setting','lag']).agg(dates=('date','nunique'),pairs=('pairs','sum'),semivariance=('semivariance','mean'),gradient=('gradient','mean')).reset_index()
 raw=a[a.architecture.eq('raw')][['pool','lag','semivariance','gradient']].rename(columns={'semivariance':'raw_semivariance','gradient':'raw_gradient'});a=a.merge(raw,on=['pool','lag'],validate='many_to_one');a['semivariance_ratio']=a.semivariance/a.raw_semivariance;a['gradient_ratio']=a.gradient/a.raw_gradient;a.to_csv(P/'rf_hyperparameter_texture.csv',index=False)
 q=pd.concat([pd.read_parquet(P/f'rf_hyperparam_daily_{k}.parquet') for k in ['primary','west','central','east']])
 b=q.groupby(['pool','architecture','setting']).agg(dates=('date','nunique'),memberships=('memberships','sum'),mse=('mse','mean'),bias=('bias','mean')).reset_index();b['rmse']=np.sqrt(b.mse);b.to_csv(P/'rf_hyperparameter_point_metrics.csv',index=False)
 print('COMPLETE',len(a),len(b),flush=True)
