"""Study-area holdout map and independent AERONET scatter on exact shared records."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap,LogNorm
from matplotlib.patches import Patch
from plot_daily_production_2x2 import polylines,COAST,BORDER,lonlab,latlab
from matplotlib.ticker import FuncFormatter
from concurrent.futures import ThreadPoolExecutor
P=Path('MAKALE/RESULTS_PACKAGE_2026-12-09')
design=Path('results/rebuild_2026_12_05/full_record_design_v2')
s=pd.read_parquet(design/'station_locations.parquet')
M=np.load(design/'spatial_masks.npz');lat=M['lat'];lon=M['lon'];bounds=(-30,10,70,50)
lines=polylines(COAST,bounds);borders=polylines(BORDER,bounds)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,1,figsize=(10.4,8.8),layout='constrained')
for ax in axs:
 ax.add_collection(LineCollection(lines,colors='#424b54',linewidths=.5,zorder=3));ax.add_collection(LineCollection(borders,colors='#999999',linewidths=.26,zorder=2));ax.set(xlim=(-30,70),ylim=(10,50));ax.xaxis.set_major_formatter(FuncFormatter(lonlab));ax.yaxis.set_major_formatter(FuncFormatter(latlab));ax.set_aspect(1.10)
# Primary training exclusions and held station components
arr=np.zeros(M['primary_excluded'].shape,dtype='uint8');arr[M['primary_excluded']]=1;arr[M['outer_core']]=2;arr[M['station_excluded']]=3
axs[0].imshow(arr,origin='lower',extent=(-30,70,10,50),interpolation='nearest',cmap=ListedColormap(['#ffffff','#dce7ec','#a1c6d8','#edd8b4']),vmin=0,vmax=3)
for x,g in s.groupby('held_station'):
 axs[0].scatter(g.lon,g.lat,s=13,c='#CB7027' if x else '#17678B',marker='^' if x else 'o',edgecolor='white',lw=.3,zorder=4,label=('Held station site' if x else 'Other registered site')+f' ({g.site.nunique()})')
axs[0].set_title('a) Registered domain, outer-core and station holdouts',loc='left',fontweight='bold')
h,l=axs[0].get_legend_handles_labels();h+= [Patch(facecolor='#dce7ec'),Patch(facecolor='#a1c6d8'),Patch(facecolor='#edd8b4')];l+=['Primary exclusion','Outer-core','Station buffer'];axs[0].legend(h,l,ncol=3,frameon=False,loc='lower left',fontsize=8)
arr=np.zeros(M['primary_excluded'].shape,dtype='uint8')
for i,key in enumerate(['west','central','east'],1):arr[M[key+'_validation']]=i
axs[1].imshow(arr,origin='lower',extent=(-30,70,10,50),interpolation='nearest',cmap=ListedColormap(['#ffffff','#b8cce2','#bbe0d5','#e9d1ad']),vmin=0,vmax=3)
for i,key in enumerate(['west','central','east']):
 b=M[key+'_excluded'];axs[1].contour(lon,lat,b.astype('uint8'),levels=[.5],colors=['#667D9E','#4B957E','#B07B45'][i],linewidths=.6,linestyles='--')
axs[1].set_title('b) Three tuning region holdouts and exclusion boundaries',loc='left',fontweight='bold')
axs[1].legend([Patch(facecolor=c) for c in ['#b8cce2','#bbe0d5','#e9d1ad']],['West','Central','East'],ncol=3,frameon=False,loc='lower left')
for ext in ['pdf','png']:fig.savefig(P/'figures'/f'F16_study_domain_holdouts.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig); print('F16 complete',flush=True)
root=Path('results/rebuild_2026_12_08/final_evaluation_v1/days')
cols=['date','site','location_id','minimum_native','task','aeronet_aod550','primary','p_selected','p_cams','p_spatial_only','p_residual_own','station_lat','station_lon']
files=sorted(root.glob('*/ground_fragments.parquet'))
def load(f):
 d=pd.read_parquet(f,columns=cols)
 return d[(d.minimum_native==1)&d.primary&(d.task=='actual_gap')]
with ThreadPoolExecutor(3) as pool: groups=list(pool.map(load,files))
d=pd.concat(groups,ignore_index=True);print('raw filtered',len(d),flush=True)
assert len(d)==18162,(len(d),d.task.unique())
assert d[['aeronet_aod550','p_selected','p_cams','p_spatial_only','p_residual_own']].notna().all().all()
# Scatter is descriptive membership plot; report equal-date metrics separately, not scatter-derived R2.
fig,axs=plt.subplots(2,2,figsize=(8.8,8),layout='constrained',sharex=True,sharey=True)
pcols=['p_selected','p_cams','p_residual_own','p_spatial_only'];name=['Selected RF + spatial','CAMS','Residual RF','Spatial-only']
upper=max(2,np.nanquantile(d.aeronet_aod550,.999));lower=min(-.05,d[pcols].min().min())
report=pd.read_csv(P/'tables/T01_confirmatory_model_metrics.csv').query("task=='actual_gap'").set_index('candidate')
for i,ax in enumerate(axs.flat):
 pred=d[pcols[i]]; ob=d.aeronet_aod550
 ax.scatter(ob,pred,s=3,alpha=.13,c='#116D9A',edgecolors='none',rasterized=True)
 ax.plot([lower,upper],[lower,upper],ls='--',color='.5',lw=.8)
 key=pcols[i][2:];ax.set(xlim=(lower,upper),ylim=(lower,upper));ax.set_aspect('equal');ax.set_title(f'{chr(97+i)}) {name[i]}',loc='left',fontweight='bold')
 row=report.loc[key];ax.text(.04,.94,f'Equal-date RMSE = {row.rmse:.3f}\nMAE = {row.mae:.3f}\nBias = {row.bias:+.3f}',transform=ax.transAxes,va='top',fontsize=8)
 clipped=((ob<lower)|(ob>upper)|(pred<lower)|(pred>upper)).sum();ax.text(.04,.04,f'Outside display: {clipped}',transform=ax.transAxes,fontsize=7,color='.4')
fig.supxlabel('AERONET AOD$_{550}$');fig.supylabel('Predicted AOD$_{550}$')
for ext in ['pdf','png']:fig.savefig(P/'figures'/f'F17_actual_gap_agreement.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
d.to_parquet(P/'tables/actual_gap_scatter_records.parquet',index=False)
print('F17 complete',flush=True)
