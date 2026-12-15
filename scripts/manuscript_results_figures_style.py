"""Compact journal-width figures derived from audited experiment atlas and final reports."""
from pathlib import Path
import json,math, numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm,ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from plot_daily_production_2x2 import polylines,COAST
P=Path('MAKALE/MANUSCRIPT_REVISED_STYLE_2026-12-09');F=P/'figures';R=Path('results');R5=R/'rebuild_2026_12_05';R6=R/'rebuild_2026_12_06';R7=R/'rebuild_2026_12_07';R8=R/'rebuild_2026_12_08';A=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09/tables');S=Path('MAKALE/RESULTS_PACKAGE_2026-12-09/tables')
SEL='fusion::residual_derived_with_coordinates__natural__fusion_L20_a1_t1.25_d0.1';models=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only'];lab=dict(zip(models,['RF–SF','CAMS','Residual RF + XY','Direct RF + XY','Residual RF − XY','Spatial-only']));col=dict(zip(models,['#147e8d','#d68c36','#385b87','#7f6ba8','#6e9fb4','#a65b43']));markers=dict(zip(models,['*','D','o','s','v','^']))
branchcol={'CAMS baseline':'#d68c36','RF only':'#385b87','Background duplicates':'#9aa9b5','Gate only':'#9873ac','RF + fusion':'#168b96','Gate + fusion':'#69985c','Spatial only':'#a65b43'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.labelsize':8.5,'xtick.labelsize':7.3,'ytick.labelsize':7.3,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','axes.labelcolor':'#23313c','text.color':'#192c3a','axes.titlecolor':'#192c3a'})
def read(r,n,**kw):return pd.read_parquet(r/(n+'.parquet'),**kw)
def fig2x2(height=6.6):return plt.subplots(2,2,figsize=(7.3,height),layout='constrained')
def panel(ax,i,text):ax.set_title(f'({chr(97+i)}) {text}',loc='left',pad=7)
def save(fig,num,slug):
 name=f'Fig{num:02d}_{slug}'
 fig.savefig(F/(name+'.png'),dpi=450,bbox_inches='tight',facecolor='white');fig.savefig(F/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig);print(name,flush=True)
def leg(fig,handles,ncol=3):fig.legend(handles=handles,loc='outside lower center',ncol=ncol,frameon=False,fontsize=7.2)
def modellegend(fig,keys=models):leg(fig,[Line2D([0],[0],c=col[k],marker=markers[k],label=lab[k],ms=5,lw=1.5) for k in keys],3)
def heat(ax,mat,rows,cols,metric='RMSE',div=False,fmt='.3f',cmap=None):
 mat=np.array(mat,dtype=float);fin=mat[np.isfinite(mat)]
 norm=Normalize(np.nanmin(mat),np.nanmax(mat)) if not div else TwoSlopeNorm(vmin=-max(abs(fin)),vcenter=0,vmax=max(abs(fin)))
 im=ax.imshow(mat,cmap=cmap or ('RdBu_r' if div else 'viridis_r'),norm=norm,aspect='auto',interpolation='nearest')
 ax.set_yticks(range(len(rows)),rows,fontsize=6.6)
 ax.set_xticks(range(len(cols)),cols,fontsize=6.6)
 for i in range(len(rows)):
  for j in range(len(cols)):
   v=mat[i,j]
   if np.isfinite(v):
    c=im.cmap(im.norm(v));light=.2126*c[0]+.7152*c[1]+.0722*c[2]
    ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=5.6 if len(cols)>=8 else 6.5,color='#182e38' if light>.55 else 'white')
 ax.set_xticks(np.arange(-.5,len(cols),1),minor=True);ax.set_yticks(np.arange(-.5,len(rows),1),minor=True)
 ax.grid(which='minor',color='white',lw=1.1);ax.tick_params(which='minor',length=0)
 ax.figure.colorbar(im,ax=ax,label=metric,shrink=.8,pad=.025)
def line(ax,d,levels,metric,keys=models):
 mat=d.pivot(index='candidate',columns='level',values=metric).reindex(index=keys,columns=levels)
 heat(ax,mat,[lab[k] for k in keys],levels,'RMSE' if metric=='rmse' else 'Bias',metric=='bias')

q=read(R8,'final_reports_v1/metrics');qq=q.query("pool=='primary' and minimum_native==1 and weighting=='equal_date' and period=='all'")
# Figure 1: target audit and missingness distribution
native=read(R8,'aeronet_native_neighborhood_v1/metrics');w=pd.read_csv(R5/'target_weight_development_v2/overall_common_sample_metrics.csv');ma=read(R6,'benchmark_masks_tuning_v1/case_summary');pp=pd.read_csv(R5/'gap_persistence_development_v1/window_counts.csv')
fig,ax=fig2x2(6.2)
for n in [1,5]:
 for method in ['native','grid']:
  z=native.query("minimum_native==@n and variant=='owned' and population=='common' and weighting=='equal_date_site' and level=='fragment' and stratum=='all' and method==@method").sort_values('radius_km')
  ax[0,0].bar(np.arange(len(z))+(2*(n==5)+(method=='grid')-1.5)*.19,z.rmse,width=.18,color={'native':'#147e8d','grid':'#d68c36'}[method],hatch='///' if n==5 else None,edgecolor='white',lw=.5,label=f'{method.title()}, n≥{n}')
ax[0,0].set_xticks(range(3),[5,10,25]);ax[0,0].set_xlabel('Collocation radius (km)');ax[0,0].set_ylabel('AERONET RMSE');ax[0,0].set_ylim(0,.135);ax[0,0].legend(frameon=False,fontsize=6.5,ncol=2,loc='upper center');panel(ax[0,0],0,'Native versus gridded target')
z=w.query("support=='grid_10km' and pixel_policy=='common_pixels' and group=='all' and stratum=='overall'")
levels=['equal','angle','unc','angle_unc','edge10','edge30','edge60','angle_unc_edge30_cobs'];d=z.set_index('variant').reindex(levels)
ax[0,1].barh(np.arange(len(d)),d.rmse,color=plt.cm.viridis(np.linspace(.25,.85,len(d))),height=.67);ax[0,1].set_xlim(d.rmse.min()*.94,d.rmse.max()*1.012);ax[0,1].set_yticks(np.arange(len(d)),['Equal','Angle','Uncertainty','Angle + uncertainty','Edge 10','Edge 30','Edge 60','Angle/unc./edge + confidence']);ax[0,1].invert_yaxis();ax[0,1].set_xlabel('Common-case RMSE (expanded scale)');ax[0,1].grid(axis='x',alpha=.2);panel(ax[0,1],1,'Within-pass weighting sensitivity')
ma['group']=ma.arm.where(ma.arm!='circle',ma.radius_km.fillna(0).astype(int).astype(str)+' km');order=['calendar','weather','10 km','50 km','100 km','200 km','400 km']
b=ax[1,0].boxplot([np.log10(1+ma[ma.group.eq(k)].mask_grid_cells) for k in order],patch_artist=True,showfliers=False,medianprops={'color':'#1d3444','lw':1.2})
for i,p in enumerate(b['boxes']):p.set_facecolor('#147e8d' if i<2 else '#94a9b8');p.set_alpha(.75)
ax[1,0].set_xticks(range(1,8),['Calendar','Weather','10','50','100','200','400'],rotation=33,ha='right');ax[1,0].set_xlabel('Donor arm / circular radius (km)');ax[1,0].set_ylabel('log₁₀(mask cells + 1)');panel(ax[1,0],2,'All 33,077 tuning masks')
pp['year']=pd.to_datetime(pp.centre).dt.year;pp['fraction']=100*pp.cells_missing_entire_window/pp.cells_eligible_every_day
ax[1,1].scatter(pp.year,pp.fraction,s=32,c=pp.fraction,cmap='plasma',alpha=.86,edgecolors='white',lw=.3);g=pp.groupby('year').fraction.mean();ax[1,1].bar(g.index,g,color='#c8dce1',width=.55,zorder=0);ax[1,1].set_xticks([2003,2006,2009,2012,2016]);ax[1,1].set_ylabel('Missing all 7 days (%)');ax[1,1].set_xlabel('Development year');panel(ax[1,1],3,'56 persistence windows')
save(fig,1,'target_and_missingness_diagnostics')
# Figure2 RF stages
a=read(R6,'rf_stage_a_v1/common_setting_ranking');a['rmse']=np.sqrt(a.mean_eight_context_mse);a=a.sort_values('rmse')
b=read(R7,'rf_stage_b_v1/candidate_ranking');l=read(R7,'rf_learning_curve_v1/training_size_comparisons');seed=read(R7,'rf_seed_confirmation_v1/seed_context_scores')
fig,ax=fig2x2(6.2)
ax[0,0].barh(np.arange(len(a)),a.rmse,color=plt.cm.viridis(np.linspace(.85,.17,len(a))),height=.68);ax[0,0].set_xlim(a.rmse.min()*.95,a.rmse.max()*1.008);ax[0,0].set_yticks(range(len(a)),a.setting.str.replace('_',' '));ax[0,0].invert_yaxis();ax[0,0].set_xlabel('Eight-context RMSE (expanded scale)');ax[0,0].grid(axis='x',alpha=.2);panel(ax[0,0],0,'All 10 screening settings')
arch=b.architecture.unique();labels=[x.replace('direct','D').replace('residual','R').replace('_derived',' derived').replace('_raw',' raw').replace('_with_coordinates',' +XY').replace('_without_coordinates',' −XY') for x in arch]
p=b.pivot(index='architecture',columns='sampling_arm',values='balanced_rmse_four_contexts').reindex(index=arch,columns=['natural','enriched','enriched_ipw'])
im=ax[0,1].imshow(p,cmap='viridis_r',aspect='auto');ax[0,1].set_yticks(range(len(arch)),labels,fontsize=6.8);ax[0,1].set_xticks(range(3),['Natural','Enriched','IPW'],fontsize=7)
for i in range(len(p)):
 for j in range(3):ax[0,1].text(j,i,f'{p.iloc[i,j]:.3f}',ha='center',va='center',fontsize=6.7,color='white' if im.norm(p.iloc[i,j])>.55 else '#182e38')
fig.colorbar(im,ax=ax[0,1],label='RMSE',shrink=.78);panel(ax[0,1],1,'Architecture × sampling')
cl=['#385b87','#147e8d','#7f6ba8','#d68c36']
short=lambda x:x.replace('direct','D').replace('residual','R').replace('_derived',' der').replace('_raw',' raw').replace('_with_coordinates',' +XY').replace('_without_coordinates',' −XY')
heat(ax[1,0],l[['rmse_256','rmse_1024','rmse_2048']],[short(k) for k in l.architecture],['256','1,024','2,048'],'RMSE',fmt='.4f');ax[1,0].set_xlabel('Training cap per date');panel(ax[1,0],2,'Sample-budget convergence')
p=seed.pivot(index='architecture',columns='seed',values='balanced_rmse_four_contexts')
heat(ax[1,1],p,[short(k) for k in p.index],[str(k) for k in p.columns],'RMSE',fmt='.4f');ax[1,1].set_xlabel('RF seed');panel(ax[1,1],3,'Seed sensitivity')
save(fig,2,'RF_factorial_and_robustness')
# Figure3 full family distributions, independent geometry factors and support
fr=read(R7,'fusion_tuning_v2/candidate_ranking');w=read(R7/'fusion_temporal_sensitivity_v1/analysis','paired_intervals')
fig,ax=fig2x2(6.2);groups=['background','gate','fusion','gate_fusion','spatial_only'];labels=['RF','Gate','Fusion','Gate +\nfusion','Spatial\nonly']
b=ax[0,0].boxplot([fr[fr.branch.eq(k)].four_context_rmse for k in groups],patch_artist=True,showfliers=False,medianprops={'color':'#26394a'})
for patch,c in zip(b['boxes'],['#8b9cab','#9873ac','#168b96','#69985c','#a65b43']):patch.set_facecolor(c);patch.set_alpha(.75)
ax[0,0].set_xticks(range(1,6),[f'{k}\n({len(fr[fr.branch.eq(b)])})' for k,b in zip(labels,groups)],rotation=0,ha='center',fontsize=6.6);ax[0,0].set_ylabel('Four-context RMSE');panel(ax[0,0],0,'900 recipe outcomes')
g=fr[fr.branch.isin(['fusion','gate_fusion'])];p=g.pivot_table(index='L',columns='aspect',values='four_context_rmse',aggfunc='median').reindex(index=[20,40,80,120],columns=[1,2,4])
im=ax[0,1].imshow(p,cmap='viridis_r',aspect='auto');ax[0,1].set_xticks(range(3),['1:1','2:1','4:1']);ax[0,1].set_yticks(range(4),[20,40,80,120]);ax[0,1].set_xlabel('Aspect ratio');ax[0,1].set_ylabel('L (km)')
for i in range(4):
 for j in range(3):ax[0,1].text(j,i,f'{p.iloc[i,j]:.4f}',ha='center',va='center',fontsize=7,color='white' if im.norm(p.iloc[i,j])>.5 else '#182e38')
fig.colorbar(im,ax=ax[0,1],label='Median RMSE',shrink=.8);panel(ax[0,1],1,'Length × directional sensitivity')
g=fr.query("base=='residual_derived_with_coordinates__natural' and branch=='fusion' and density_constant==0.1 and aspect==1")
p=g.pivot(index='taper_end',columns='L',values='four_context_rmse')
heat(ax[1,0],p,[f'{v:g}L' for v in p.index],p.columns,'RMSE',fmt='.4f')
ax[1,0].scatter(list(p.columns).index(20),list(p.index).index(1.25)-.31,s=42,marker='*',color='#ed774b',edgecolors='white',lw=.4,zorder=6)
ax[1,0].set_xlabel('L (km)');ax[1,0].set_ylabel('Taper end');panel(ax[1,0],2,'Isotropic taper sensitivity')
z=w.query("pool=='primary' and method=='utc_date'");ks=['window_0_minus_10','window_0_minus_30','window_10_minus_30'];b=ax[1,1].boxplot([z[z.family.eq(k)].point_difference*1000 for k in ks],patch_artist=True,showfliers=False)
for p in b['boxes']:p.set_facecolor('#168b96');p.set_alpha(.72)
ax[1,1].set_xticks([1,2,3],['0 – 10','0 – 30','10 – 30']);ax[1,1].axhline(0,ls='--',color='.5');ax[1,1].set_ylabel('1,000 × RMSE difference');ax[1,1].set_xlabel('Support window (min)');panel(ax[1,1],3,'All 900 paired time-support tests')
save(fig,3,'fusion_and_temporal_support')
# Fig4: Taylor + all candidate tradeoffs
from manuscript_atlas_taylor import family as tf, load_mask,load_ground
tm=load_mask(1);tg=load_ground(1).query("cohort=='actual_gap'");e=read(A,'ALL08_920_candidate_multimetric_dashboard');cost=read(A,'ALL11_62_finalist_direct_performance')
def canonfam(q):
 return q.candidate_id.map(tf)
pc={'CAMS':'#d68c36','RF':'#385b87','RF background':'#a5afb8','Gate':'#9873ac','Fusion':'#168b96','Gate + fusion':'#69985c','Spatial only':'#a65b43','Unblended':'#556774'}
fig=plt.figure(figsize=(7.3,7.15),layout='constrained');fig.get_layout_engine().set(h_pad=.14,hspace=.15);gs=fig.add_gridspec(2,2,height_ratios=[1.12,1.0]);ax=[fig.add_subplot(gs[0,j],projection='polar') for j in range(2)]+[fig.add_subplot(gs[1,j]) for j in range(2)]
for i,z in enumerate([tm,tg]):
 a=ax[i];a.set_thetamin(0);a.set_thetamax(90);a.set_theta_zero_location('E');a.set_ylim(0,1.25);r=np.array([0,.3,.5,.7,.8,.9,.95,1]);a.set_thetagrids(np.degrees(np.arccos(r)),[f'{k:g}' for k in r],fontsize=6.4);a.set_rgrids([.25,.5,.75,1,1.25],angle=84,fontsize=6.5);a.grid(alpha=.33)
 th,rad=np.meshgrid(np.linspace(0,np.pi/2,140),np.linspace(0,1.25,110));cs=a.contour(th,rad,np.sqrt(1+rad**2-2*rad*np.cos(th)),levels=[.2,.4,.6,.8,1,1.2],colors='#699671',linewidths=.55,linestyles='--');a.clabel(cs,inline=True,fontsize=6,fmt='%.1f')
 z=z.assign(family=canonfam(z));
 for k,d in sorted(z.groupby('family'),key=lambda x:-len(x[1])):a.scatter(np.arccos(d.pearson_r),d.sd_ratio,s=8 if len(d)>100 else 16,c=pc[k],alpha=.5 if len(d)>100 else .9,linewidths=0,rasterized=True)
 d=z[z.candidate_id.eq(SEL)];a.scatter(np.arccos(d.pearson_r),d.sd_ratio,s=60,c='#cf3f35',marker='*',edgecolor='white',lw=.4,zorder=8);a.scatter([0],[1],s=31,facecolor='white',edgecolor='black',lw=.8,clip_on=False);panel(a,i,['Masked MAIAC (918)','Actual AERONET gaps (920)'][i])
for i,(z,x,y,title) in enumerate([(e,'masked_rmse','aeronet_actual_gap_rmse','All candidate trade-offs'),(cost,'direct_mean_case_seconds','masked_rmse','62 directly timed finalists')],2):
 a=ax[i]
 for k,d in z.groupby('family'):a.scatter(d[x],d[y],s=9,alpha=.48,c=branchcol.get(k,'#567'),linewidths=0,rasterized=True)
 d=z[z.candidate_id.eq(SEL)];a.scatter(d[x],d[y],marker='*',s=66,c='#cf3f35',edgecolor='white',lw=.4,zorder=8);a.set_xlabel('Four-context mask RMSE' if i==2 else 'Measured case time (s)');a.set_ylabel('Ground actual-gap RMSE' if i==2 else 'Four-context mask RMSE');a.grid(alpha=.18);panel(a,i,title)
handles=[Line2D([0],[0],marker='o',c=v,linestyle='',label=k,ms=4) for k,v in pc.items() if k!='Unblended']+[Line2D([0],[0],marker='*',c='#cf3f35',linestyle='',label='RF–SF',ms=8)]
leg(fig,handles,4);save(fig,4,'all_candidate_Taylor_and_selection')
# Figure5 final satellite validation and locality
ci=read(R8,'final_reports_v1/paired_date_intervals');c=ci.query("pool=='primary' and minimum_native==1 and weighting=='equal_date' and method=='moving_block_28_days' and kind=='masked' and task=='real' and stratum=='all'")
fig,ax=fig2x2(6.2);z=qq.query("kind=='masked' and task=='real' and stratum=='all'").set_index('candidate')
for i,k in enumerate(models):
 d=c[c.reference.eq(k)] if k!='selected' else c.iloc[:1];lo='selected_ci_lower' if k=='selected' else 'reference_ci_lower';hi='selected_ci_upper' if k=='selected' else 'reference_ci_upper';v=z.loc[k,'rmse'];ax[0,0].hlines(i,d[lo].iloc[0],d[hi].iloc[0],color=col[k],lw=1.3);ax[0,0].scatter(v,i,c=col[k],s=30,marker=markers[k],zorder=5)
ax[0,0].set_yticks(range(len(models)),[lab[k] for k in models],fontsize=6.9);ax[0,0].invert_yaxis();ax[0,0].set_xlabel('RMSE (95% block CI)');ax[0,0].grid(axis='x',alpha=.2);panel(ax[0,0],0,'Transferred real masks')
for j,k in enumerate(models[1:]):
 d=c[c.reference.eq(k)].iloc[0];ax[0,1].hlines(j,d.difference_ci_lower,d.difference_ci_upper,color=col[k],lw=1.3);ax[0,1].scatter(d.difference,j,c=col[k],s=22,marker=markers[k],zorder=4)
ax[0,1].set_yticks(range(5),[lab[k] for k in models[1:]],fontsize=6.9);ax[0,1].invert_yaxis();ax[0,1].axvline(0,color='.45',ls='--');ax[0,1].set_xlabel('Selected − comparator RMSE');ax[0,1].grid(axis='x',alpha=.2);panel(ax[0,1],1,'Paired improvement')
levels=['<=10','10–25','25–50','50–100','100–200','200–400','>400','no_support'];dl=['≤10','10–25','25–50','50–100','100–200','200–400','>400','None'];z=qq.query("kind=='masked' and task=='real' and stratum=='distance_km'")
keys=['selected','cams','residual_own','spatial_only'];line(ax[1,0],z,levels,'rmse',models);ax[1,0].set_xticks(range(len(dl)),dl,rotation=35,ha='right');ax[1,0].set_xlabel('Nearest retained observation (km)');panel(ax[1,0],2,'Gap-distance errors')
s=z[z.candidate.eq('selected')].set_index('level').reindex(levels);rf=z[z.candidate.eq('residual_own')].set_index('level').reindex(levels)
ax[1,1].bar(range(len(dl)),s.fusion_mean*100,color='#9bc0c3',label='Mean weight (%)');ax[1,1].set_xticks(range(len(dl)),dl,rotation=35,ha='right');ax[1,1].set_ylabel('Mean fusion weight (%)');ax[1,1].set_ylim(0,100);ax2=ax[1,1].twinx();ax2.scatter(range(len(dl)),rf.rmse-s.rmse,s=26,marker='D',color='#cf3f35',edgecolors='white',lw=.45,label='RF − fusion RMSE');ax2.set_ylabel('Incremental RMSE gain',color='#cf3f35');ax2.tick_params(axis='y',labelcolor='#cf3f35');ax[1,1].set_xlabel('Distance (km)');panel(ax[1,1],3,'Local contribution of fusion')
save(fig,5,'final_satellite_validation_and_fusion_support')
# Fig6 independent ground and AOD regimes
fig,ax=fig2x2(6.5);taskinfo=[('fragment','actual_gap','Actual gap'),('daily','any_gap','Daily any gap')]
for i,(k,t,l) in enumerate(taskinfo):
 d=qq.query("kind==@k and task==@t and stratum=='all'").set_index('candidate')
 for j,n in enumerate(models):ax[0,0].scatter(d.loc[n,'rmse'],j+(i-.5)*.23,marker='o' if i==0 else 's',color=col[n],s=25,zorder=3)
ax[0,0].set_yticks(range(len(models)),[lab[k] for k in models],fontsize=6.8);ax[0,0].invert_yaxis();ax[0,0].legend(handles=[Line2D([0],[0],marker='o',c='#444',ls='',label='Actual gap'),Line2D([0],[0],marker='s',c='#444',ls='',label='Daily gap')],frameon=False,fontsize=6.5,loc='lower right');ax[0,0].set_xlabel('RMSE');ax[0,0].grid(axis='x',alpha=.2);panel(ax[0,0],0,'Ground performance (all models)')
levels=['<=0.2','0.2–0.5','0.5–0.8','0.8–1','1–1.5','>1.5'];ll=['≤0.2','0.2–0.5','0.5–0.8','0.8–1','1–1.5','>1.5'];z=qq.query("kind=='fragment' and task=='actual_gap' and stratum=='reference_aod'");n=z[z.candidate.eq('selected')].set_index('level').reindex(levels).sample_rows
ax[0,1].bar(range(6),n,color='#8eafbb');ax[0,1].set_yscale('log');ax[0,1].set_xticks(range(6),ll,rotation=35,ha='right');ax[0,1].set_ylabel('Fragment memberships (log scale)');panel(ax[0,1],1,'AERONET AOD distribution')
for i,metric in enumerate(['rmse','bias']):
 a=ax[1,i];line(a,z,levels,metric,models);a.set_xticks(range(6),ll,rotation=35,ha='right');a.set_xlabel('Reference AOD₅₅₀');panel(a,2+i,'Actual-gap '+metric.upper())
 if metric=='bias':pass
save(fig,6,'final_AERONET_ground_and_AOD_regimes')
# Fig7 temporal and independent geography
fig,ax=fig2x2(6.3);years=['year_2022','year_2023','year_2024','year_2025']
for i,(kind,task,name) in enumerate([('masked','real','Independent satellite tests by year'),('fragment','actual_gap','Independent ground gaps by year')]):
 d=q.query("pool=='primary' and minimum_native==1 and weighting=='equal_date' and stratum=='all' and kind==@kind and task==@task and period in @years").rename(columns={'level':'old','period':'level'})
 line(ax[0,i],d,years,'rmse',models);ax[0,i].set_xticks(range(4),[x[-4:] for x in years]);panel(ax[0,i],i,name)
for i,(kind,task,pools,names,title) in enumerate([('masked','real',['primary','outer_core'],['Primary','Outer core'],'Masked geographic transfer'),('fragment','actual_gap',['primary','outer_core','held_station'],['Primary','Outer core','Held sites'],'Ground geographic transfer')],2):
 d=q.query("minimum_native==1 and weighting=='equal_date' and stratum=='all' and kind==@kind and task==@task and period=='all'").rename(columns={'level':'old','pool':'level'});line(ax.flat[i],d,pools,'rmse',models);ax.flat[i].set_xticks(range(len(pools)),names);panel(ax.flat[i],i,title)
save(fig,7,'independent_temporal_geographic_transfer')
# Fig8 feature dependence and spatial fidelity, exact tuning diagnostics
imp=pd.read_csv(S/'feature_group_permutation_summary.csv');imi=pd.read_csv(S/'feature_impurity_importance.csv')
sp=read(R8,'spatial_structure_v1/reports/n1_primary_metrics',filters=[('period','==','all'),('weighting','==','balanced_date')]);ids={'selected':SEL+'::primary','cams':'baseline::cams::none::none::0::0::0::primary','direct_coord':'refinement::direct_derived_with_coordinates::natural::half_features::1024::1::42::primary','residual_no_coord':'refinement::residual_derived_without_coordinates::natural::half_features::1024::1::39::primary'}
fig,ax=fig2x2(6.7)
labels={'Aerosol optical depth and composition':'AOD/species','Coordinates and land class':'Coordinates/land','Aerosol mass and particle-size ratios':'Mass/size ratios','Land surface and boundary layer':'Land/PBL','Thermodynamics and cloud/precipitation':'Thermo/cloud/precip.','Seasonal phase':'Seasonal phase','Wind and wind-derived fields':'Wind'}
order=imp.query("mode=='global'").sort_values('delta_rmse_mean').group.tolist()
for i,(mode,label) in enumerate([('global','Across dates'),('within_date','Within date')]):
 d=imp[imp['mode'].eq(mode)].set_index('group').loc[order];v=d.delta_rmse_mean.to_numpy();yy=np.arange(len(order))+(i-.5)*.29;ax[0,0].barh(yy,v,height=.27,color=['#385b87','#d68c36'][i],label=label);ax[0,0].errorbar(v,yy,xerr=[v-d.delta_rmse_min,d.delta_rmse_max-v],fmt='none',ecolor='.3',capsize=1,lw=.4)
ax[0,0].set_yticks(range(len(order)),[labels[k] for k in order],fontsize=6.8);ax[0,0].set_xlabel('Increase in RMSE');ax[0,0].legend(frameon=False,fontsize=6.4);panel(ax[0,0],0,'Grouped permutation importance')
g=imi.head(12).iloc[::-1];ax[0,1].barh(g.feature.str.replace('_',' '),g.mean_decrease_impurity*100,color=plt.cm.viridis(np.linspace(.2,.8,len(g))));ax[0,1].set_xlabel('MDI (%)');ax[0,1].tick_params(axis='y',labelsize=6.5);panel(ax[0,1],1,'Individual RF split importance')
ids['residual_no_coord']=next((x for x in sp.candidate_id.unique() if x.startswith('refinement::residual_derived_without_coordinates::natural::')),ids['residual_no_coord'])
for i,(metric,title) in enumerate([('semivariance_ratio_to_raw','Semivariance'),('gradient_ratio_to_raw','Gradient magnitude')],2):
 a=ax.flat[i]
 ds=[]
 for k,id in ids.items():
  d=sp[(sp.candidate_id==id)&sp.group.str.startswith('lag_')].sort_values('mean_balanced_distance_km');ds.append(d.set_index('group')[metric])
 p=pd.DataFrame(ds,index=[lab[k] for k in ids]); labels=['≤10','10–25','25–50','50–100','100–200'] if len(p.columns)==5 else [str(c).replace('lag_','').replace('_','–') for c in p.columns]
 heat(a,p,p.index,labels,'Ratio to MAIAC',fmt='.2f',cmap='magma');a.tick_params(axis='x',labelrotation=25);a.set_xlabel('Lag class (km)');panel(a,i,title)
save(fig,8,'predictor_dependence_and_spatial_fidelity')
# Fig9 descriptive independently catalogued tuning-event field comparison
date='2017-02-21';r=R8/'event_map_cases_v1/cases'/date;meta=json.load(open(r/'manifest.json'));b=meta['region'];fig,ax=plt.subplots(3,2,figsize=(7.3,8.1),layout='constrained',sharex=True,sharey=True)
with np.load(r/'maps.npz') as z:
 lat=z['lat'];lon=z['lon'];extent=[lon.min()-.025,lon.max()+.025,lat.min()-.025,lat.max()+.025];keys=['raw_observed_partial','cams_unblended','rf::n1::direct_derived_with_coordinates::natural','rf::n1::residual_derived_with_coordinates::natural','rf::n1::residual_derived_without_coordinates::natural','fusion::residual_derived_with_coordinates__natural__fusion_L40_a1_t1.75_d0.1'];names=['Observed MAIAC','CAMS (unblended)','Direct RF + XY','Residual RF + XY','Residual RF − XY','Representative RF fusion (L40)'];cm=plt.get_cmap('viridis').copy();cm.set_bad('#f1f1f1');lines=polylines(COAST,(b[2],b[0],b[3],b[1]))
 for i,(key,name) in enumerate(zip(keys,names)):
  a=ax.flat[i];p=z[key] if lat[0]<lat[-1] else z[key][::-1];ex=z['excluded'] if lat[0]<lat[-1] else z['excluded'][::-1];im=a.imshow(p,origin='lower',extent=extent,cmap=cm,norm=Normalize(0,2),interpolation='nearest');a.imshow(np.ma.masked_where(~ex,ex),origin='lower',extent=extent,cmap=ListedColormap(['#bdbdbd']),vmin=0,vmax=1,interpolation='nearest');a.add_collection(LineCollection(lines,colors='#333',linewidths=.45));a.set(xlim=(b[2],b[3]),ylim=(b[0],b[1]),aspect=1/np.cos(np.deg2rad((b[0]+b[1])/2)));panel(a,i,name)
 for a in ax[-1]:a.set_xlabel('Longitude (°)')
 for a in ax[:,0]:a.set_ylabel('Latitude (°N)')
 fig.colorbar(im,ax=ax.ravel().tolist(),orientation='horizontal',shrink=.7,pad=.025,label='AOD at 550 nm',extend='both')
 leg(fig,[Patch(facecolor='#f1f1f1',edgecolor='.7',label='Unavailable geometry / AOD'),Patch(facecolor='#bdbdbd',edgecolor='.7',label='Reserved exclusion')],2)
save(fig,9,'illustrative_tuning_event_spatial_fields')
# Fig10 event performance and empirical intervals
fig,ax=fig2x2(6.7)
for j,(kind,task,ttl) in enumerate([('masked','real','Satellite event windows'),('fragment','actual_gap','AERONET actual-gap events')]):
 d=qq.query("kind==@kind and task==@task and stratum=='event_core' and level!='any' and candidate in @models");p=d.pivot(index='candidate',columns='level',values='rmse').reindex(models);skill=100*(1-p/p.loc['cams']);im=ax[0,j].imshow(skill,cmap='RdBu',norm=TwoSlopeNorm(vmin=-50,vcenter=0,vmax=50),aspect='auto');ax[0,j].set_yticks(range(6),[lab[k] for k in models],fontsize=6.2);ax[0,j].set_xticks(range(len(p.columns)),p.columns,rotation=65,ha='right',fontsize=6.6);fig.colorbar(im,ax=ax[0,j],label='Skill (%)',shrink=.8);panel(ax[0,j],j,ttl)
for i,(metric,ylab,title) in enumerate([('coverage','Coverage (%)','Conditional coverage'),('width','Mean width (AOD)','Conditional interval width')],2):
 a=ax.flat[i];rows=[];vals=[]
 for j,(kind,task,label) in enumerate([('masked','real','Satellite'),('fragment','actual_gap','Ground gap'),('daily','any_gap','Daily gap')]):
  d=qq.query("candidate=='selected' and kind==@kind and task==@task and stratum=='reference_aod'").set_index('level').reindex(levels)
  for level in [90,95]:
   rows.append(f'{label} {level}%');vals.append(d[f'pi{level}_{metric}']*(100 if metric=='coverage' else 1))
 heat(a,vals,rows,ll,ylab,fmt='.0f' if metric=='coverage' else '.2f',cmap='RdYlGn' if metric=='coverage' else 'magma');a.tick_params(axis='x',labelrotation=35);a.set_xlabel('Reference AOD');panel(a,i,title)
save(fig,10,'physical_events_and_prediction_uncertainty')
print('RESULTS FIGURES COMPLETE',flush=True)
