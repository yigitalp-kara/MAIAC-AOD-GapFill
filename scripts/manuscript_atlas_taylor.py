"""Taylor diagrams with exact variance + centered RMSE and complementary bias diagrams."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
P=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');T=P/'tables';F=P/'figures'
SEL='fusion::residual_derived_with_coordinates__natural__fusion_L20_a1_t1.25_d0.1'
families=['CAMS','RF','RF background','Gate','Fusion','Gate + fusion','Spatial only','Unblended']
col=dict(zip(families,['#df902c','#284a7a','#9b9fb1','#9b71af','#168b96','#659552','#a65b3f','#556774']))
markers=dict(zip(families,['D','o','s','v','o','^','s','P']))
fin=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only','raw_maiac','cams_unblended']
finlabels=['Frozen hybrid','CAMS','Residual RF','Direct RF +XY','Residual RF −XY','Spatial only','Raw MAIAC','CAMS unblended']
fcol=dict(zip(fin,['#cf3f35','#df902c','#168b96','#284a7a','#9b71af','#659552','#27333e','#a65b3f']))
fm=dict(zip(fin,['*','D','o','s','v','^','P','X']))
plt.rcParams.update({'font.size':9,'axes.titleweight':'bold','axes.titlesize':11,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','font.family':'DejaVu Sans'})
def save(fig,n):
 if fig.get_layout_engine() is not None:fig.get_layout_engine().set(h_pad=.17,hspace=.13)
 fig.savefig(F/(n+'.png'),dpi=300,bbox_inches='tight',facecolor='white');fig.savefig(F/(n+'.pdf'),bbox_inches='tight');plt.close(fig);print(n,flush=True)
def family(x):
 if x=='cams' or x=='cams_development_bias' or x.startswith('baseline::'):return 'CAMS'
 if x.startswith('rf::') or x.startswith('refinement::'):return 'RF'
 if '__spatial_only_' in x:return 'Spatial only'
 if '__gate_fusion_' in x:return 'Gate + fusion'
 if '__fusion_' in x:return 'Fusion'
 if '__gate_' in x:return 'Gate'
 if '__background' in x:return 'RF background'
 return 'Unblended'
def canonical(x):
 if x.kind=='fusion':return 'fusion::'+x.recipe
 if x.kind=='baseline':return x.architecture
 return f'rf::n{int(x.training_minimum_native)}::{x.architecture}::{x.sampling_arm}'
def load_mask(n):
 d=pd.read_parquet(T/f'taylor_masked_n{n}.parquet');d['candidate_id']=[canonical(x) for x in d.itertuples()];return d
def load_ground(n,daily=False):
 return pd.read_parquet(T/f'taylor_{"daily" if daily else "ground"}_n{n}.parquet')
def legend(fig,final=False):
 if final: h=[Line2D([0],[0],marker=fm[k],markersize=7,c=fcol[k],linestyle='',label=l) for k,l in zip(fin,finlabels)]
 else:h=[Line2D([0],[0],marker=markers[k],markersize=6,c=col[k],linestyle='',label=k) for k in families]+[Line2D([0],[0],marker='*',markersize=11,c='#cf3f35',linestyle='',label='Frozen recipe')]
 h+=[Line2D([0],[0],marker='o',markerfacecolor='white',markeredgecolor='#111111',markersize=7,linestyle='',label='Observation')]
 fig.legend(handles=h,loc='outside lower center',ncol=5,frameon=False)
def taylor(ax,d,ttl,final=False,show_labels=False):
 d=d[np.isfinite(d.pearson_r)&np.isfinite(d.sd_ratio)].copy();theta=np.arccos(d.pearson_r.clip(-1,1))
 max_theta=180 if d.pearson_r.min()<0 else 90;rr=max(1.2,np.ceil(d.sd_ratio.max()*5)/5+.05)
 ax.set_thetamin(0);ax.set_thetamax(max_theta);ax.set_theta_zero_location('E');ax.set_ylim(0,rr)
 # Explicit standard-deviation rings and correlation rays.
 ticks=np.array([0,.2,.4,.6,.7,.8,.9,.95,.99,1.])
 if max_theta==180:ticks=np.r_[-1.,-.9,-.7,-.5,-.2,ticks]
 ax.set_thetagrids(np.degrees(np.arccos(ticks)),[f'{v:g}' for v in ticks],fontsize=7)
 rt=np.arange(.2,rr+.03,.2) if rr<2 else np.linspace(.5,rr,5);ax.set_rgrids(rt[rt<=rr],angle=max_theta-2,fontsize=7)
 ax.grid(color='#aeb8c0',alpha=.42,linewidth=.6)
 th,r=np.meshgrid(np.linspace(0,np.deg2rad(max_theta),240),np.linspace(0,rr,200));c=np.sqrt(1+r**2-2*r*np.cos(th))
 lev=np.arange(.2, max(1.4,rr+1),.2);cs=ax.contour(th,r,c,levels=lev,colors='#6d9b82',linewidths=.52,linestyles='--',alpha=.85);ax.clabel(cs,cs.levels[::2],inline=True,fontsize=6,fmt='%.1f')
 ax.scatter([0],[1],s=55,marker='o',facecolor='white',edgecolor='#111',linewidth=1.3,zorder=9,clip_on=False)
 if final:
  for k,g in d.groupby('candidate'):
   ax.scatter(np.arccos(g.pearson_r),g.sd_ratio,s=78 if k=='selected' else 48,marker=fm[k],color=fcol[k],edgecolor='white',linewidth=.45,zorder=10 if k=='selected' else 4)
 else:
  d['family']=d.candidate_id.map(family)
  for k,g in sorted(d.groupby('family'), key=lambda pair: -len(pair[1])):
   ax.scatter(np.arccos(g.pearson_r),g.sd_ratio,s=11 if len(g)>100 else 24,marker=markers[k],color=col[k],alpha=.47 if len(g)>100 else .84,linewidths=0,rasterized=True,zorder=3)
  g=d[d.candidate_id.eq(SEL)]
  if len(g):ax.scatter(np.arccos(g.pearson_r),g.sd_ratio,s=135,marker='*',c='#cf3f35',edgecolors='white',linewidth=.5,zorder=10)
 ax.set_title(ttl+f'\n{len(d)} models',loc='left',pad=14,color='#183147',fontsize=11)
def title(fig,txt):
 fig.suptitle(txt+'\nAngular scale: Pearson r · radial scale: SD(pred)/SD(obs) · green dashed contours: centered RMSE/SD(obs)',fontsize=14,fontweight='bold',ha='left',x=.015,color='#183147')
def taylor_main():
 fig,axs=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,10.5),layout='constrained')
 for i,n in enumerate([1,5]):
  d=load_mask(n);g=load_ground(n)
  for j,(z,ttl) in enumerate([(d,'Transferred real masks'),(g[g.cohort.eq('actual_gap')],'AERONET actual gaps'),(g[g.cohort.eq('station_mask_observed')],'AERONET withheld observed cells')]):
   taylor(axs[i,j],z,f'{chr(97+3*i+j)}) n{n} · {ttl}')
 title(fig,'All-model Taylor atlas — held-date tuning, 2017–2019');legend(fig);save(fig,'T01_Taylor_all_models_masked_and_AERONET')
def family_detail():
 m=load_mask(1);g=load_ground(1).query("cohort=='actual_gap'")
 blocks=[['CAMS','RF','RF background','Gate'],['Fusion'],['Gate + fusion'],['Spatial only']]
 f,axs=plt.subplots(2,4,subplot_kw={'projection':'polar'},figsize=(17,9.7),layout='constrained')
 for i,d in enumerate([m,g]):
  for j,names in enumerate(blocks):
   z=d[d.candidate_id.map(family).isin(names)]
   label=['Reference / RF / gate','RF + fusion','Gate + fusion','Spatial only'][j]
   taylor(axs[i,j],z,f'{chr(97+i*4+j)}) {"Mask" if i==0 else "Actual gap"} · {label}')
 title(f,'Taylor diagrams separated by method family');legend(f);save(f,'T02_Taylor_all_model_families_detail')
def daily():
 fig,axs=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,10.5),layout='constrained')
 for i,n in enumerate([1,5]):
  d=load_ground(n,True)
  for j,(task,lab) in enumerate([('product_all','All daily composites'),('product_any_gap','Any-gap composites'),('product_all_gap','All-gap composites')]):taylor(axs[i,j],d[d.cohort.eq(task)],f'{chr(97+i*3+j)}) n{n} · {lab}')
 title(fig,'Daily AERONET product Taylor atlas — 922 model and baseline configurations');legend(fig);save(fig,'T03_Taylor_daily_AERONET_all_candidates')
def target():
 fig,axs=plt.subplots(2,3,figsize=(15,9.5),layout='constrained')
 for i,n in enumerate([1,5]):
  d=load_mask(n);g=load_ground(n);q=load_ground(n,True)
  for j,(z,ttl) in enumerate([(d,'Real-mask satellite'),(g[g.cohort.eq('actual_gap')],'Actual gap'),(q[q.cohort.eq('product_any_gap')],'Daily any gap')]):
   ax=axs[i,j];z=z.copy();z['x']=z.normalized_crmse*np.sign(z.sd_ratio-1);z['y']=z.bias/z.sd_obs;z['group']=z.candidate_id.map(family)
   maxr=max(.5,np.ceil(np.nanmax(np.hypot(z.x,z.y))*4)/4)
   for r in np.arange(.25,maxr+.1,.25):
    ax.add_patch(plt.Circle((0,0),r,fill=False,edgecolor='#a8b7ad',linestyle='--',lw=.65));ax.text(r/np.sqrt(2),r/np.sqrt(2),f'{r:g}',fontsize=6,color='#68826e')
   for k,b in z.groupby('group'):ax.scatter(b.x,b.y,s=13,c=col[k],marker=markers[k],alpha=.5,linewidths=0,rasterized=True)
   b=z[z.candidate_id.eq(SEL)];ax.scatter(b.x,b.y,marker='*',c='#cf3f35',s=125,edgecolor='white',linewidth=.5,zorder=7);ax.set(xlim=(-maxr*1.07,maxr*1.07),ylim=(-maxr*1.07,maxr*1.07));ax.axhline(0,c='.55',lw=.7);ax.axvline(0,c='.55',lw=.7);ax.set_aspect('equal');ax.set_xlabel('Signed normalized centered RMSE');ax.set_ylabel('Normalized mean bias');ax.set_title(f'{chr(97+i*3+j)}) n{n} · {ttl}\n{len(z)} candidates',loc='left')
 fig.suptitle('Complementary target diagrams — error variability and bias\nNegative x: modeled SD below observed SD; radius: normalized total RMSE; ideal at origin',fontsize=14,fontweight='bold',x=.015,ha='left',color='#183147')
 legend(fig);save(fig,'T04_target_diagram_bias_all_candidates')
def final():
 d=pd.read_parquet(T/'taylor_final_all_cohorts.parquet')
 fig,axs=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,10.5),layout='constrained')
 q=d.query("pool=='primary' and minimum_native==1")
 tasks=[('masked','real','Transferred real gaps'),('masked','circle_100','100-km masks'),('masked','circle_400','400-km masks'),('fragment','actual_gap','AERONET actual gaps'),('fragment','station_mask_observed','AERONET observed station masks'),('daily','any_gap','Daily any-gap composites')]
 for i,(k,t,lab) in enumerate(tasks):taylor(axs.flat[i],q.query("kind==@k and task==@t"),f'{chr(97+i)}) {lab}',final=True)
 title(fig,'Independent 2022–2025 Taylor diagrams — six pre-frozen comparators');legend(fig,final=True);save(fig,'T05_Taylor_independent_final_primary')
 fig,axs=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,10.5),layout='constrained')
 for i,n in enumerate([1,5]):
  q=d.query("minimum_native==@n")
  for j,(p,k,t,lab) in enumerate([('outer_core','masked','real','Outer core: real masks'),('held_station','fragment','actual_gap','Held stations: actual gaps'),('primary','daily','all_gap','Primary: all-gap daily')]):
   taylor(axs[i,j],q.query("pool==@p and kind==@k and task==@t"),f'{chr(97+i*3+j)}) n{n} · {lab}',final=True)
 title(fig,'Independent geographic and native-support Taylor diagnostics');legend(fig,final=True);save(fig,'T06_Taylor_independent_spatial_and_native_transfer')
def primary():
 m=load_mask(1);g=load_ground(1);d=load_ground(1,True)
 f,a=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,11.6),layout='constrained')
 for i,(z,name) in enumerate([(m,'Transferred real masks'),(g[g.cohort.eq('actual_gap')],'AERONET actual gaps'),(g[g.cohort.eq('station_mask_observed')],'Withheld observed stations'),(d[d.cohort.eq('product_all')],'Daily all composites'),(d[d.cohort.eq('product_any_gap')],'Daily any-gap composites'),(d[d.cohort.eq('product_all_gap')],'Daily all-gap composites')]):taylor(a.flat[i],z,f'{chr(97+i)}) {name}')
 title(f,'Primary model-universe Taylor diagrams — all n1 tuning candidates');legend(f);save(f,'T00_Taylor_primary_all_validation_cohorts')
def zoom():
 fig,axs=plt.subplots(2,3,figsize=(15,10),layout='constrained')
 for i,n in enumerate([1,5]):
  d=load_mask(n);g=load_ground(n);q=load_ground(n,True)
  for j,(z,ttl) in enumerate([(d,'Transferred real masks'),(g[g.cohort.eq('actual_gap')],'AERONET actual gaps'),(q[q.cohort.eq('product_any_gap')],'Daily any-gap composites')]):
   ax=axs[i,j];z=z.copy();z['x']=z.sd_ratio*z.pearson_r;z['y']=z.sd_ratio*np.sqrt(1-z.pearson_r**2);z['family']=z.candidate_id.map(family)
   span=max(z.x.max()-z.x.min(),z.y.max()-z.y.min(),.11);xm=(z.x.max()+z.x.min())/2;ym=(z.y.max()+z.y.min())/2;pad=.10*span;xl=(xm-span/2-pad,xm+span/2+pad);yl=(ym-span/2-pad,ym+span/2+pad)
   x,y=np.meshgrid(np.linspace(*xl,150),np.linspace(*yl,150))
   c=np.sqrt((x-1)**2+y**2);sd=np.sqrt(x*x+y*y);r=x/np.maximum(sd,1e-9)
   for v,levels,colr,st in [(c,np.arange(.1,2,.1),'#689878','--'),(sd,np.arange(.1,2,.1),'#adb5bf',':'),(r,[.5,.6,.7,.75,.8,.85,.9,.95,.98],'#9faab3','-')]:
    levels=[k for k in levels if np.nanmin(v)<k<np.nanmax(v)]
    if levels:cs=ax.contour(x,y,v,levels=levels,colors=colr,linewidths=.65,linestyles=st);ax.clabel(cs,inline=True,fontsize=6,fmt='%.2f')
   for k,b in sorted(z.groupby('family'),key=lambda x:-len(x[1])):
    ax.scatter(b.x,b.y,s=15 if len(b)>100 else 34,marker=markers[k],c=col[k],alpha=.48 if len(b)>100 else .85,linewidths=0,rasterized=True)
   b=z[z.candidate_id.eq(SEL)];ax.scatter(b.x,b.y,marker='*',c='#cf3f35',s=140,edgecolor='white',linewidth=.6,zorder=9)
   ax.set(xlim=xl,ylim=yl);ax.set_aspect('equal');ax.set_xlabel('Normalized Taylor x');ax.set_ylabel('Normalized Taylor y');ax.set_title(f'{chr(97+i*3+j)}) n{n} · {ttl} ({len(z)})',loc='left')
 fig.suptitle('High-density detail of the Taylor model clouds\nCartesian crop of the same Taylor projection: rays = r, dotted rings = SD ratio, green dashed contours = centered RMSE',fontsize=14,fontweight='bold',ha='left',x=.015,color='#183147')
 legend(fig);save(fig,'T07_Taylor_candidate_cloud_zoom')
if __name__=='__main__':
 primary();taylor_main();family_detail();daily();target();final();zoom()
