from pathlib import Path
import sys, numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm,TwoSlopeNorm
from matplotlib.collections import LineCollection
from netCDF4 import Dataset
from plot_daily_production_2x2 import polylines,COAST
P=Path('MAKALE/MANUSCRIPT_REVISED_STYLE_2026-12-09'); F=P/'figures'; R=Path('results/rebuild_2026_12_09')
H=R/'production_homogeneity_orbits_v2'; D=R/'full_domain_rf_diagnostics_v3'; cols=['#158c99','#d89a35','#7859a2']; names=['RF–SF','CAMS filler','CAMS unblended']; models=['p_selected','p_cams','p_cams_unblended']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'})
def read(n):return pd.read_parquet(H/(n+'.parquet'))
def save(fig,n):
 fig.savefig(F/(n+'.pdf'),bbox_inches='tight');fig.savefig(F/(n+'.png'),dpi=400,bbox_inches='tight');plt.close(fig)
def panel(ax,l):ax.set_title(l,loc='left')
m=read('annual_metrics');u=read('fixed_location_universe');s=read('station_daily');s=s[s.location_id.isin(u[u.long_location].location_id)].copy();s['date']=pd.to_datetime(s.date);s['season']=(s.date.dt.month%12)//3
# annual common-day estimates with date-cluster bootstrap. Daily site means; one matched location per site/date normally, locations within sites balanced explicitly.
rows=[];rng=np.random.default_rng(2292026)
for task,df in [('all',s),('any_gap',s[s.missing_geometry_fraction>0])]:
 for year,g in df.groupby('year'):
  d=g[['date','site','location_id','aeronet_aod550']+models].copy()
  for k in models:
   e=d[k]-d.aeronet_aod550;d[k+'_sq']=e**2;d[k+'_err']=e
  c=[k+x for k in models for x in ['_sq','_err']]
  vals=d.groupby(['date','site'])[c].mean().groupby('date').mean()
  if not len(vals):continue
  draws=rng.integers(0,len(vals),size=(5000,len(vals))) if len(vals)>=30 else None
  for k in models:
   v=vals[[k+'_sq',k+'_err']].to_numpy()
   point=v.mean(axis=0);point[0]=np.sqrt(point[0])
   if draws is not None:
    b=v[draws].mean(axis=1);b[:,0]=np.sqrt(b[:,0]);ci=np.quantile(b,[.025,.975],axis=0)
   else:ci=np.full((2,2),np.nan)
   rows.append([task,year,k,len(g),g.location_id.nunique(),len(vals),*point,*ci[:,0],*ci[:,1]])
a=pd.DataFrame(rows,columns=['task','year','candidate','rows','locations','dates','rmse','bias','rmse_lo','rmse_hi','bias_lo','bias_hi'])
a.to_csv(P/'tables/annual_long_location_date_bootstrap.csv',index=False)
# fixed location-season cells (>=10 matched location-days per period): equal-weight descriptive pre/post comparison
s=s[s.year>=2014].copy();s['period']=np.where(s.year<2020,'2014–2019','2020–2025')
out=[]
for task,g in [('all',s),('any_gap',s[s.missing_geometry_fraction>0])]:
 counts=g.groupby(['location_id','season','period']).size().unstack(fill_value=0)
 valid=counts[(counts>=10).all(axis=1)].index
 z=g.set_index(['location_id','season']);z=z[z.index.isin(valid)].reset_index()
 for k in models:
  z['err']=z[k]-z.aeronet_aod550;z['sq']=z.err**2
  t=z.groupby(['location_id','season','period'])[['err','sq']].mean().groupby('period').mean()
  for per,r in t.iterrows():out.append([task,k,per,len(valid),len(set(v[0] for v in valid)),len(z[z.period==per]),r.err,np.sqrt(r.sq)])
pd.DataFrame(out,columns=['task','candidate','period','location_season_cells','locations','rows','bias','rmse']).to_csv(P/'tables/matched_location_season_sensitivity.csv',index=False)
# Figure 11: multimetric annual heat maps, source-class proportions and shifts in observation times
fig,ax=plt.subplots(3,2,figsize=(9.4,8.0),layout='constrained',gridspec_kw={'height_ratios':[1,1,1.1]})
years=list(range(2003,2026)); labels=[str(y)[-2:] for y in years]
for i,task in enumerate(['all','any_gap']):
 for j,metric in enumerate(['rmse','bias']):
  p=a[a.task.eq(task)].pivot(index='candidate',columns='year',values=metric).reindex(index=models,columns=years)
  norm=TwoSlopeNorm(vcenter=0,vmin=-.10,vmax=.10) if metric=='bias' else None
  im=ax[i,j].imshow(p,cmap='RdBu_r' if metric=='bias' else 'viridis_r',norm=norm,aspect='auto',interpolation='nearest')
  ax[i,j].set_yticks(range(3),names);ax[i,j].set_xticks(range(23),labels,rotation=90,fontsize=6)
  ax[i,j].axvline(16.5,color='black',lw=1.0,ls='--')
  fig.colorbar(im,ax=ax[i,j],shrink=.8,label=metric.upper() if metric=='rmse' else 'Signed bias')
  panel(ax[i,j],f'({chr(97+i*2+j)}) '+('All matched days' if i==0 else 'Days with gaps')+' — '+metric.upper())
z=read('annual_coverage');fractions=[z[f'status_{i}_fraction']*100 for i in [1,2,3,0,4]]
ax[2,0].stackplot(z.year,*fractions,colors=['#398e8a','#a6c9b4','#8466ac','#e3b14c','#c35058'],labels=['Raw only','Partial fill','All filled','No geometry','Source incomplete'])
ax[2,0].set(ylim=(0,100),ylabel='Grid-cell days (%)',xticks=[2003,2008,2013,2018,2025]);ax[2,0].legend(frameon=False,ncol=2,fontsize=6.4,loc='upper center',bbox_to_anchor=(.5,-.17));panel(ax[2,0],'(e) Satellite coverage and provenance')
z=read('platform_timing')
for k,c in [('Terra','#e88432'),('Aqua','#7b50a4')]:
 t=z[z.platform==k].sort_values('year');ax[2,1].fill_between(t.year,t.q10,t.q90,color=c,alpha=.16);ax[2,1].scatter(t.year,t.median_local_solar_hour,s=18,color=c,label=k,zorder=4);ax[2,1].plot(t.year,t.median_local_solar_hour,c=c,lw=1)
ax[2,1].axvline(2020,color='.45',ls='--');ax[2,1].set(xticks=[2003,2008,2013,2018,2025],ylabel='Local solar hour');ax[2,1].legend(frameon=False,ncol=2,loc='center left');panel(ax[2,1],'(f) Matched Terra/Aqua observation times')
save(fig,'Fig11_long_record_homogeneity')
# Figure 12: common colour scale and full-domain provenance
p=R/'full_domain_rf_extension_v3/days/2022-03-18/aod550.nc'
with Dataset(p) as ds:
 lat=ds['lat'][:];lon=ds['lon'][:]; ext=[float(lon.min()-.025),float(lon.max()+.025),float(lat.min()-.025),float(lat.max()+.025)]
 keys=['maiac_observed_only','aod550_cams_full_domain','aod550','aod550_full_domain','full_domain_source','terra_geometry_fraction']
 vals=[ds[k][0] for k in keys]
fig,ax=plt.subplots(3,2,figsize=(9.4,8.0),layout='constrained',sharex=True,sharey=True)
lines=polylines(COAST,(ext[0],ext[2],ext[1],ext[3]))
titles=['Observed MAIAC','CAMS, full domain','RF–SF, overpass support','RF–SF + RF reference estimates','Full-domain source','Terra/Aqua geometry fraction']
cmap=plt.get_cmap('turbo').copy();cmap.set_bad('#eeeeee')
pc=ListedColormap(['#528a89','#dba43d','#b74d70']);pc.set_bad('#eeeeee')
tc=plt.get_cmap('PuOr_r').copy();tc.set_bad('#eeeeee')
for i,(a,v,title) in enumerate(zip(ax.flat,vals,titles)):
 kw=dict(origin='lower',extent=ext,interpolation='nearest')
 if lat[0]>lat[-1]:v=v[::-1]
 if i<4:im=a.imshow(v,cmap=cmap,vmin=0,vmax=1.5,**kw)
 elif i==4:im2=a.imshow(v,cmap=pc,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),**kw)
 else:im3=a.imshow(v,cmap=tc,vmin=0,vmax=1,**kw)
 a.add_collection(LineCollection(lines,colors='#252a2c',linewidths=.48));a.set(xlim=(ext[0],ext[1]),ylim=(ext[2],ext[3]),aspect=1.05);panel(a,f'({chr(97+i)}) {title}')
for a in ax[-1]:a.set_xlabel('Longitude (°)')
for a in ax[:,0]:a.set_ylabel('Latitude (°N)')
fig.colorbar(im,ax=ax[:2].ravel().tolist(),orientation='horizontal',shrink=.72,pad=.02,label='AOD at 550 nm',extend='max')
cb=fig.colorbar(im2,ax=ax[2,0],orientation='horizontal',shrink=.85,pad=.03,ticks=[0,1,2]);cb.ax.set_xticklabels(['Primary','RF: no geometry','RF: source absent'],fontsize=6)
cb=fig.colorbar(im3,ax=ax[2,1],orientation='horizontal',shrink=.85,pad=.03,ticks=[0,.5,1]);cb.ax.set_xticklabels(['Aqua','Mixed','Terra'])
save(fig,'Fig12_daily_full_domain_provenance')
print(pd.read_csv(P/'tables/matched_location_season_sensitivity.csv').to_string(index=False))
