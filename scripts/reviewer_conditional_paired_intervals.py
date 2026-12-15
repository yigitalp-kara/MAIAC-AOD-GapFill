from pathlib import Path
import numpy as np,pandas as pd
R=Path('results/rebuild_2026_12_09/reviewer_completion_v1')
E=Path('results/rebuild_2026_12_08/final_evaluation_v1/days')
dates=sorted(p.name for p in E.iterdir() if(p/'manifest.json').exists());di=pd.Index(dates)
draws=np.load('results/rebuild_2026_12_08/final_reports_v1/moving_block_28_days_draws.npz')['indices']
cnt=np.stack([np.bincount(j,minlength=len(dates)) for j in draws]).astype('f4')
rows=[]
for category,file,keys in [('persistence','persistent_transferred_mask_daily',['stratum','level']),('geographic','geographic_persistence_ground_daily',['frequency_level']),('informative_selection','informative_selection_daily',['scenario'])]:
 d=pd.read_parquet(R/(file+'.parquet'))
 for key,t in d.groupby(keys):
  if not isinstance(key,tuple):key=(key,)
  a=t.pivot(index='date',columns='candidate',values='mse').dropna()
  if len(a)==0:continue
  ms=a.to_numpy();p=np.sqrt(ms.mean(0));center=a.columns.get_loc('selected')
  c=cnt[:,di.get_indexer(a.index)];n=c.sum(1);valid=n>0
  b=np.sqrt((c[valid]@ms)/n[valid,None]);adequate=len(a)>=30 and valid.mean()>=.95
  for i,k in enumerate(a.columns):
   lo,hi=np.quantile(b[:,center]-b[:,i],[.025,.975]) if adequate else [np.nan,np.nan]
   rows.append([category,' | '.join(map(str,key)),k,len(a),p[center],p[i],p[center]-p[i],lo,hi,adequate])
pd.DataFrame(rows,columns=['analysis','stratum','comparator','dates','rf_sf_rmse','comparator_rmse','difference','ci_low','ci_high','adequate']).to_csv(R/'conditional_paired_28day_intervals.csv',index=False)
