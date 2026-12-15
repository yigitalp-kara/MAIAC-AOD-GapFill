from pathlib import Path
import sys, numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm,TwoSlopeNorm
from matplotlib.collections import LineCollection
from netCDF4 import Dataset
from plot_daily_production_2x2 import polylines,COAST
P=Path('MAKALE/MANUSCRIPT_FULL_DOMAIN_2026-12-09'); F=P/'figures'; R=Path('results/rebuild_2026_12_09')
H=R/'production_homogeneity_orbits_v2'; D=R/'full_domain_rf_diagnostics_v3'; cols=['#158c99','#d89a35','#7859a2']; names=['RF–SF','CAMS filler','CAMS unblended']; models=['p_selected','p_cams','p_cams_unblended']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'})
def read(n):return pd.read_parquet(H/(n+'.parquet'))
def save(fig,n):
 fig.savefig(F/(n+'.pdf'),bbox_inches='tight');fig.savefig(F/(n+'.png'),dpi=400,bbox_inches='tight');plt.close(fig)
def panel(ax,l):ax.set_title(l,loc='left')
m=read('annual_metrics');u=read('fixed_location_universe');s=read('station_daily');s=s[s.location_id.isin(u[u.long_location].location_id)].copy();s['date']=pd.to_datetime(s.date);s['season']=(s.date.dt.month%12)//3
a=pd.read_csv(Path('MAKALE/MANUSCRIPT_REVISED_STYLE_2026-12-09/tables/annual_long_location_date_bootstrap.csv'))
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
z=read('annual_coverage');fractions=[z.status_1_fraction*100,z.status_2_fraction*100,(z.status_3_fraction+z.status_0_fraction+z.status_4_fraction)*100]
ax[2,0].stackplot(z.year,*fractions,colors=['#398e8a','#a6c9b4','#8466ac'],labels=['MAIAC only','MAIAC + model','Model only'])
ax[2,0].set(ylim=(0,100),ylabel='Grid-cell days (%)',xticks=[2003,2008,2013,2018,2025]);ax[2,0].legend(frameon=False,ncol=2,fontsize=6.4,loc='upper center',bbox_to_anchor=(.5,-.17));panel(ax[2,0],'(e) Daily AOD composition')
z=read('platform_timing')
for k,c in [('Terra','#e88432'),('Aqua','#7b50a4')]:
 t=z[z.platform==k].sort_values('year');ax[2,1].fill_between(t.year,t.q10,t.q90,color=c,alpha=.16);ax[2,1].scatter(t.year,t.median_local_solar_hour,s=18,color=c,label=k,zorder=4);ax[2,1].plot(t.year,t.median_local_solar_hour,c=c,lw=1)
ax[2,1].axvline(2020,color='.45',ls='--');ax[2,1].set(xticks=[2003,2008,2013,2018,2025],ylabel='Local solar hour');ax[2,1].legend(frameon=False,ncol=2,loc='center left');panel(ax[2,1],'(f) Matched Terra/Aqua observation times')
save(fig,'Fig11_long_record_daily_product')
# Fig. 12: full-domain AOD as a single product; common colour scale
p=R/'full_domain_rf_extension_v3/days/2022-03-18/aod550.nc'
with Dataset(p) as ds:
 lat=ds['lat'][:];lon=ds['lon'][:];ext=[float(lon.min()-.025),float(lon.max()+.025),float(lat.min()-.025),float(lat.max()+.025)]
 raw,cams,rf=[ds[k][0] for k in ['maiac_observed_only','aod550_cams_full_domain','aod550_full_domain']]
 assert np.isfinite(np.asarray(cams)).all() and np.isfinite(np.asarray(rf)).all()
 assert not np.ma.getmaskarray(rf).any() and not np.ma.getmaskarray(cams).any()
diff=rf-cams
# A fixed symmetric color range; out-of-range values are retained and visually saturated.
lim=.35
fig,ax=plt.subplots(2,2,figsize=(9.4,5.5),layout='constrained',sharex=True,sharey=True)
lines=polylines(COAST,(ext[0],ext[2],ext[1],ext[3]))
titles=['Observed MAIAC','CAMS','Reconstructed daily AOD','Reconstructed AOD − CAMS']
cmap=plt.get_cmap('turbo').copy();cmap.set_bad('#eeeeee')
dmap=plt.get_cmap('RdBu_r').copy()
for i,(a,v,title) in enumerate(zip(ax.flat,[raw,cams,rf,diff],titles)):
 if lat[0]>lat[-1]:v=v[::-1]
 kw=dict(origin='lower',extent=ext,interpolation='nearest')
 if i<3:im=a.imshow(v,cmap=cmap,vmin=0,vmax=1.5,**kw)
 else:other=a.imshow(v,cmap=dmap,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),**kw)
 a.add_collection(LineCollection(lines,colors='#292f33',linewidths=.52))
 a.set(xlim=(ext[0],ext[1]),ylim=(ext[2],ext[3]),aspect=1.05);panel(a,f'({chr(97+i)}) {title}')
for a in ax[-1]:a.set_xlabel('Longitude (°)')
for a in ax[:,0]:a.set_ylabel('Latitude (°N)')
fig.colorbar(im,ax=ax[1,0],orientation='horizontal',shrink=.76,pad=.02,label='AOD at 550 nm',extend='both')
# Independent scale for signed contrasts.
fig.colorbar(other,ax=ax[1,1],orientation='horizontal',shrink=.85,pad=.02,label='AOD difference',extend='both')
save(fig,'Fig12_daily_AOD_reconstruction')
print('Full-domain illustration validated:',rf.shape, 'finite cells:',np.isfinite(rf).sum())
