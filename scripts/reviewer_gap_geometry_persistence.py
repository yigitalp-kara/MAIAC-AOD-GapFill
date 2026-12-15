"""Compare natural/transferred/circular gap geometry and consecutive donor-run risk.
Four-neighbour area components; physical distances to retained daily-union observations
are distinct from nominal-orbit target/support distances in the benchmark."""
from pathlib import Path
import os, json,numpy as np,pandas as pd
from scipy.ndimage import label
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
from run_final_reports import hier_weights
R=Path('results/rebuild_2026_12_08');P=Path('results/rebuild_2026_12_09/reviewer_completion_v1')
M=R/'final_masks_v1'/'days'; PRE=R/'final_preparation_v1'/'days';E=R/'final_evaluation_v1'/'days'
N=1600000;NLAT=800;NLON=2000;EARTH=6371.0088
LATS=10.025+np.arange(800)*.05;LONS=-29.975+np.arange(2000)*.05
# verified against actual support coordinates in each date
AR=EARTH**2*np.deg2rad(.05)*(np.sin(np.deg2rad(LATS+.025))-np.sin(np.deg2rad(LATS-.025)))
AREA=np.repeat(AR,NLON)
xyz=None; SHAPE_DATES=set(); DIST_DATES=set()
def init(shape,dist):
 global SHAPE_DATES,DIST_DATES,xyz
 SHAPE_DATES=set(shape);DIST_DATES=set(dist)
 la=np.repeat(np.deg2rad(LATS),NLON);lo=np.tile(np.deg2rad(LONS),NLAT)
 xyz=np.c_[np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]
def unpack(b):return np.unpackbits(b,bitorder='little',axis=-1,count=N).astype(bool)
def pack(b):return np.packbits(b,bitorder='little',axis=-1)
def geom(v):
 m=v.reshape(NLAT,NLON);r,c=np.where(m);n=len(r)
 if not n:return [0,0,0,0,0,0,np.nan,np.nan]
 lo=r.min();hi=r.max()+1;left=c.min();right=c.max()+1
 a=m[lo:hi,left:right];lab,k=label(a)
 weights=np.broadcast_to(AR[lo:hi,None],a.shape)
 s=np.bincount(lab.ravel(),weights=weights.ravel(),minlength=k+1);s[0]=0
 big=int(np.argmax(s));largest=float(s[big]);area=float(s.sum());b=lab==big
 # physical 4-neighbour boundary, row-weighted horizontal distances; vertical length of latitude step
 u=np.pad(b,((1,1),(0,0)));h=np.sum(u[1:]!=u[:-1],axis=1);phi=np.deg2rad(10.+np.arange(lo,hi+1)*.05)
 v=np.pad(b,((0,0),(1,1)));vv=(v[:,1:]!=v[:,:-1]).sum()
 edge=EARTH*np.deg2rad(.05);perim=float(h@(edge*np.cos(phi))+vv*edge)
 comp=4*np.pi*largest/perim**2 if perim>0 else np.nan
 return [n,k,area,largest, s[s>=np.pi*100**2].sum()/area,s[s>=np.pi*200**2].sum()/area,comp,largest/area]
def distances(day,name,gap,retained):
 ids=np.flatnonzero(gap);obs=np.flatnonzero(retained)
 if not len(ids):return None
 rng=np.random.default_rng(int(day.replace('-',''))+sum(name.encode()));idx=rng.choice(ids,min(4096,len(ids)),replace=False)
 if not len(obs):v=np.full(len(idx),np.inf)
 else:
  t=cKDTree(xyz[obs]);ch,_=t.query(xyz[idx],workers=1);v=2*EARTH*np.arcsin(np.minimum(ch/2,1))
 return [day,name,len(ids),len(obs),len(idx),int((v>100).sum()),int((v>200).sum()),int((v>400).sum()),int(np.isinf(v).sum()),float(np.median(v)),float(np.quantile(v,.9))]
def block(arg):
 bid,dates=arg;dates=sorted(dates);T=len(dates); packed=np.zeros((7,T,N//8),'u1'); shape=[];dist=[];target=[];natural=[]
 for j,day in enumerate(dates):
  cases=pd.read_parquet(M/day/'cases.parquet');support=np.load(PRE/day/'daily_support.npz');obs=support['retrieval_present'].ravel() & ~support['spatial_exclusion'].ravel();geo=support['geometry_present'].ravel() & ~support['spatial_exclusion'].ravel()
  np.testing.assert_allclose(support['lat'],LATS,atol=1e-8);np.testing.assert_allclose(support['lon'],LONS,atol=1e-8)
  manifest=json.load(open(PRE/day/'manifest.json'));missing=geo&~obs if manifest['source_complete'] else np.zeros(N,bool)
  packed[6,j]=pack(missing)
  with np.load(M/day/'masks.npz') as f:
   names=list(f['case_ids']);a=f['masks']
   for i,name in enumerate(['calendar_1','calendar_2','calendar_3','weather_1','weather_2','weather_3']):packed[i,j]=a[names.index(name)]
   if day in SHAPE_DATES:
    shape.append([day,'natural','natural',np.nan,*geom(missing)])
    for id,row in cases.set_index('case_id').iterrows():
     v=unpack(a[names.index(id)])
     assert int(v.sum())==row.mask_grid_cells
     shape.append([day,id,row.arm,row.radius_km,*geom(v)])
   if day in DIST_DATES:
    z=distances(day,'natural',missing,obs)
    if z:dist.append(z)
    for id,row in cases.set_index('case_id').iterrows():
     if row.arm=='circle' and row['repeat']!=cases.loc[cases.arm.eq('circle'),'repeat'].min():continue
     v=unpack(a[names.index(id)])
     z=distances(day,id,obs&v,obs&~v)
     if z:dist.append(z)
  g=pd.read_parquet(E/day/'masked.parquet',columns=['minimum_native','pool','arm','case_id','flat_grid_index','nearest_km','maiac_aod','p_selected','p_cams','p_residual_own','p_direct_coord','p_residual_no_coord','p_spatial_only'])
  g=g[g.minimum_native.eq(1)&g.pool.eq('primary')&g.arm.isin(['calendar','weather'])].copy();g['run']=0;g['censored']=False;target.append(g)
 for i,name in enumerate(['calendar_1','calendar_2','calendar_3','weather_1','weather_2','weather_3','natural']):
  masks=unpack(packed[i]);forward=np.zeros((T,N),np.uint8);back=np.zeros_like(forward)
  forward[0]=masks[0];back[-1]=masks[-1]
  for j in range(1,T):forward[j]=(forward[j-1]+1)*masks[j]
  for j in range(T-2,-1,-1):back[j]=(back[j+1]+1)*masks[j]
  for j,day in enumerate(dates):
   run=(forward[j]+back[j]-1)*masks[j];cens=(forward[j]==j+1)|(back[j]==T-j)
   if i==6:
    active=masks[j];h=np.bincount(run[active],minlength=29);hc=np.bincount(run[active&cens],minlength=29)
    natural.append([day,*h[:29],*hc[:29]])
   else:
    g=target[j];sel=g.case_id.eq(name);ids=g.loc[sel,'flat_grid_index'].to_numpy(int);assert (run[ids]>0).all()
    g.loc[sel,'run']=run[ids];g.loc[sel,'censored']=cens[ids]
 rows=[]
 for day,g in zip(dates,target):
  if not len(g):continue
  assert (g.run>0).all()
  run=g.run.to_numpy();near=g.nearest_km.to_numpy()
  for dim,lev,sel in [('all','all',np.ones(len(g),bool))]+[('run',k,(run>=a)&(run<=b)) for k,a,b in [('1',1,1),('2–3',2,3),('4–7',4,7),('8–14',8,14),('15–28',15,28)]]+[('remote','>100 km',near>100),('remote','no support',np.isinf(near)),('run_remote','>=4 days and >100 km',(run>=4)&(near>100)),('run_remote','>=8 days and >100 km',(run>=8)&(near>100))]:
   z=g.iloc[np.flatnonzero(sel)];n=len(z)
   if not n:continue
   w=hier_weights(z,True)
   for k in ['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']:
    e=z['p_'+k].to_numpy()-z.maiac_aod.to_numpy()
    rows.append([day,bid,dim,lev,k,n,int(z.censored.sum()),int(np.isinf(z.nearest_km).sum()),float(w@(e*e)),float(w@e)])
 return shape,dist,rows,natural
if __name__=='__main__':
 dd=pd.read_parquet(R/'final_weather_donors_v1/donor_dates.parquet')[['block_id','target_date']].drop_duplicates()
 ds=sorted(dd.target_date.unique());assert len(ds)==1447
 t=pd.DataFrame({'date':ds});t['year']=t.date.str[:4];t['season']=(pd.to_datetime(t.date).dt.month%12)//3
 shape=[];dist=[]
 for _,g in t.groupby(['year','season']):
  d=g.date.tolist();shape.extend([d[j] for j in np.linspace(0,len(d)-1,12,dtype=int)]);dist.extend([d[j] for j in np.linspace(0,len(d)-1,3,dtype=int)])
 args=[(k,g.target_date.tolist()) for k,g in dd.groupby('block_id')];S=[];D=[];T=[];NAT=[]
 with ProcessPoolExecutor(max_workers=int(os.environ.get('AUDIT_WORKERS','4')),initializer=init,initargs=(shape,dist)) as ex:
  for i,(a,b,c,d) in enumerate(ex.map(block,args),1):
   S+=a;D+=b;T+=c;NAT+=d;print('blocks',i,'/',len(args),flush=True)
 s=pd.DataFrame(S,columns=['date','case_id','arm','radius_km','cells','components','area_km2','largest_component_km2','area_fraction_component_r100','area_fraction_component_r200','largest_component_compactness','largest_component_fraction']);s.to_parquet(P/'gap_shape_daily.parquet',index=False)
 s['family']=np.where(s.arm.eq('circle'),'circle_'+s.radius_km.fillna(0).astype(int).astype(str),s.arm);s['season']=np.array(['DJF','MAM','JJA','SON'])[(pd.to_datetime(s.date).dt.month%12)//3]
 rows=[]
 for season,g in [('all',s)]+[(k,g) for k,g in s.groupby('season')]:
  for k,z in g.groupby('family'):
   v=z[z.cells>0]
   rows.append([season,k,len(z),len(v),*v[['area_km2','largest_component_km2','area_fraction_component_r100','area_fraction_component_r200','largest_component_compactness','largest_component_fraction']].median().tolist()])
 pd.DataFrame(rows,columns=['season','family','cases','nonempty','median_area_km2','median_largest_component_km2','median_fraction_r100','median_fraction_r200','median_compactness','median_largest_fraction']).to_csv(P/'gap_shape_summary.csv',index=False)
 pd.DataFrame(D,columns=['date','case_id','target_cells','retained_daily_observed_cells','sample','gt100','gt200','gt400','no_support','median_km','q90_km']).to_csv(P/'gap_daily_union_distance.csv',index=False)
 st=pd.DataFrame(T,columns=['date','block','stratum','level','candidate','memberships','censored','no_support','mse','bias']);st.to_parquet(P/'persistent_transferred_mask_daily.parquet',index=False)
 a=st.groupby(['stratum','level','candidate']).agg(dates=('date','nunique'),memberships=('memberships','sum'),censored=('censored','sum'),no_support=('no_support','sum'),mse=('mse','mean'),bias=('bias','mean')).reset_index();a['rmse']=np.sqrt(a.mse);a.to_csv(P/'persistent_transferred_mask_metrics.csv',index=False)
 n=pd.DataFrame(NAT,columns=['date']+[f'length_{i}' for i in range(29)]+[f'censored_{i}' for i in range(29)]);n.to_parquet(P/'natural_gap_run_daily.parquet',index=False)
 print('COMPLETE',flush=True)
