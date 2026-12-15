"""Daily full-grid fusion distribution from existing production files; no data/model changes."""
from pathlib import Path
import os,json,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from netCDF4 import Dataset
R=Path('results/rebuild_2026_12_09')
P=R/'reviewer_completion_v1';P.mkdir(exist_ok=True)
SRC=R/'full_production_orbits_v2/days'
BINS=np.array([0,.01,.05,.1,.25,.5,.75,.9,1.000001])
def one(p):
 with Dataset(p,'r') as d:
  s=d['status'][0]; x=d['mean_gap_fusion_weight'][0]
  st=np.asarray(s); a=np.asarray(x)
  ok=(~np.ma.getmaskarray(x))&np.isfinite(a)
  expected=np.isin(st,[2,3])
  assert np.all(ok==expected),(p, np.sum(ok),np.sum(expected))
  assert np.all((a[ok]>=0)&(a[ok]<=1.00001))
  row={'date':p.parent.name,'source_grid':int(a.size)}
  for name,sel in [('missing_fragments',expected),('partial_fill',st==2),('all_fill',st==3)]:
   v=a[sel];h=np.histogram(v,bins=BINS)[0];row.update({name+'_n':len(v),name+'_sum':float(np.sum(v,dtype='f8')),name+'_zero':int(np.sum(v==0)),name+'_below005':int(np.sum(v<.05))})
   for i,n in enumerate(h):row[f'{name}_bin{i}']=int(n)
  return row
if __name__=='__main__':
 paths=sorted(SRC.glob('*/aod550.nc'));assert len(paths)==8401,len(paths)
 rows=[];out=P/'full_grid_fusion_daily.parquet'
 with ProcessPoolExecutor(max_workers=int(os.environ.get('AUDIT_WORKERS','8'))) as ex:
  for i,row in enumerate(ex.map(one,paths,chunksize=8),1):
   rows.append(row)
   if i%250==0:print(i,flush=True)
 d=pd.DataFrame(rows);d.to_parquet(out,index=False)
 ag=[]
 for period,g in [('all',d)]+[(str(y),g) for y,g in d.groupby(d.date.str[:4])]:
  for x in ['missing_fragments','partial_fill','all_fill']:
   n=int(g[x+'_n'].sum());ag.append({'period':period,'cohort':x,'cells':n,'mean':g[x+'_sum'].sum()/n if n else np.nan,'fraction_zero':g[x+'_zero'].sum()/n if n else np.nan,'fraction_below_005':g[x+'_below005'].sum()/n if n else np.nan,**{f'bin{i}_count':int(g[f'{x}_bin{i}'].sum()) for i in range(len(BINS)-1)}})
 pd.DataFrame(ag).to_csv(P/'full_grid_fusion_summary.csv',index=False)
 print(pd.DataFrame(ag).query("period=='all'").to_string(index=False),flush=True)
