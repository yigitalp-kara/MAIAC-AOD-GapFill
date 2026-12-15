"""Secondary full-candidate experiments: temporal support, robustness, masks, uncertainty."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
P=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');T=P/'tables';F=P/'figures';R=Path('results');R5=R/'rebuild_2026_12_05';R6=R/'rebuild_2026_12_06';R7=R/'rebuild_2026_12_07';R8=R/'rebuild_2026_12_08'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold','axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#284a7a','#168b96','#df902c','#a65b3f','#9b71af','#659552'];SEL='fusion::residual_derived_with_coordinates__natural__fusion_L20_a1_t1.25_d0.1'
def save(fig,n):
 fig.savefig(F/(n+'.png'),dpi=285,bbox_inches='tight');fig.savefig(F/(n+'.pdf'),bbox_inches='tight');plt.close(fig);print(n,flush=True)
def title(fig,main,sub):fig.suptitle(main+'\n'+sub,x=.015,ha='left',color='#183147',fontsize=15,fontweight='bold')
def panel(ax,i,txt):ax.set_title(f'{chr(97+i)}) {txt}',loc='left',color='#183147')
def family(x):
 if 'spatial_only' in x:return 'Spatial-only'
 if '__gate_fusion_' in x:return 'Gate + fusion'
 if '__fusion_' in x:return 'RF + fusion'
 if '__gate_' in x:return 'Gate'
 if '__background' in x:return 'Background'
 return 'RF'
orderfam=['Background','Gate','RF + fusion','Gate + fusion','Spatial-only'];fc=dict(zip(orderfam,colors))
def heat(ax,p,xlab,ylab=None,cmap='viridis_r',norm=None):
 cm=plt.get_cmap(cmap).copy();cm.set_bad('#d8dce0');im=ax.imshow(np.asarray(p),aspect='auto',cmap=cm,norm=norm,interpolation='nearest');ax.set_xticks(range(len(xlab)),xlab,rotation=35,ha='right');ax.set_yticks(range(len(ylab)),ylab) if ylab is not None else ax.set_yticks([]);return im
def bands(ax,rows):
 for family,g in rows.groupby('family',sort=False,observed=True):
  ax.axhline(g.index.min()-.5,c='white',lw=.8);ax.text(-.025,np.mean(g.index.to_numpy()),family+f' ({len(g)})',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8,c=fc.get(family,'#555'))
def read(r,n,**kw):return pd.read_parquet(r/(n+'.parquet'),**kw)
def export(x,n):x.to_parquet(T/(n+'.parquet'),index=False)
# A15 temporal support sensitivity (0/10/30 min observation support, not fixed UTC predictors)
r=R7/'fusion_temporal_sensitivity_v1/analysis';a=read(r,'rmse_intervals');c=read(r,'paired_intervals');export(a,'FUSION04_13500_temporal_window_scores');export(c,'FUSION05_all_temporal_paired_intervals')
print('temporal pools',a.pool.unique(),a.method.unique(),c.family.unique(),flush=True)
q=a[a.method.eq('utc_date')].pivot(index='recipe',columns=['pool','window_minutes'],values='point_rmse')
ctx=list(q.columns.get_level_values(0).unique());ctx=[k for k in ['primary','west','central','east','four_contexts'] if k in ctx]+[k for k in ctx if k not in ['primary','west','central','east','four_contexts']]
v=pd.DataFrame(index=q.index)
for p in ctx:
 for n in [0,10]:v[f'{p} · {n}−30']=1000*(q[(p,n)]-q[(p,30)])
ord=pd.DataFrame({'recipe':q.index});ord['family']=pd.Categorical(ord.recipe.map(family),categories=orderfam,ordered=True);ord['score']=ord.recipe.map(q[('primary',30)])
ord=ord.sort_values(['family','score','recipe']).reset_index(drop=True)
fig,axs=plt.subplots(1,2,figsize=(14.5,10.5),gridspec_kw={'width_ratios':[1.8,1.05]},layout='constrained')
lim=max(.4,np.nanquantile(np.abs(v.values),.98));im=heat(axs[0],v.reindex(ord.recipe),v.columns.tolist(),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim));bands(axs[0],ord);fig.colorbar(im,ax=axs[0],label='1,000 × RMSE difference relative to 30-min support',shrink=.65);panel(axs[0],0,'All 900 recipes across support-window contrasts')
cp=c[c.pool.eq('primary')&c.method.eq('utc_date')].copy();cp['recipe']=cp.candidate.str.split('::',n=1).str[1];cp['model_family']=cp.recipe.map(family)
groups=[];labels=[];cl=[]
for h,g in cp.groupby('family'):
 for f,k in g.groupby('model_family'):
  if f in fc:
   groups.append(k.point_difference.to_numpy()*1000);labels.append(h.replace('window_','').replace('_minus_','−')+' · '+f);cl.append(fc[f])
b=axs[1].boxplot(groups,vert=False,patch_artist=True,showfliers=False,medianprops={'color':'#183147'})
for box,col in zip(b['boxes'],cl):box.set_facecolor(col);box.set_alpha(.7)
axs[1].set_yticks(range(1,len(labels)+1),labels,fontsize=7);axs[1].axvline(0,ls='--',color='.5',lw=.8);axs[1].set_xlabel('Paired RMSE difference × 1,000');panel(axs[1],1,'Primary paired contrast distributions')
title(fig,'Temporal support sensitivity: every tested spatial recipe','0, 10 and 30 minutes refer to same-day support matching, not fixed predictor UTC time. All tested recipes retained.');save(fig,'A15_all_temporal_support_window_experiments')
# A16 RF robustness: seed, budget, training threshold, uncertainty, all contexts.
seed=read(R7,'rf_seed_confirmation_v1/model_scores');ss=read(R7,'rf_seed_confirmation_v1/seed_context_scores');lc=read(R7,'rf_learning_curve_v1/training_size_comparisons');nn=read(R7,'rf_min_native_v1/native_sensitivity_comparisons')
for d,n in [(seed,'RF10_48_seed_context_fits'),(ss,'RF11_seed_context_aggregates'),(lc,'RF12_complete_learning_curve_contrasts'),(nn,'RF13_native_training_matched_comparisons')]:export(d,n)
fig,axs=plt.subplots(2,2,figsize=(13,9.5),layout='constrained')
for i,((a,s),g) in enumerate(ss.groupby(['architecture','sampling_arm'])):
 g=g.sort_values('seed');ax=axs[0,0];ax.plot(g.seed.astype(str),g.balanced_rmse_four_contexts,'-o',color=colors[i],label=a.split('_')[0]+' · '+s)
axs[0,0].legend(frameon=False,fontsize=8);axs[0,0].set_xlabel('Random seed');axs[0,0].set_ylabel('Four-context RMSE');panel(axs[0,0],0,'Three seeds × four candidate configurations')
for i,r in enumerate(lc.itertuples()):
 axs[0,1].plot([256,1024,2048],[r.rmse_256,r.rmse_1024,r.rmse_2048],'-o',color=colors[i],label=r.architecture.split('_')[0]+' · '+r.sampling_arm)
axs[0,1].set_xscale('log',base=2);axs[0,1].set_xticks([256,1024,2048],['256','1024','2048']);axs[0,1].set_xlabel('Training rows per eligible date (cap)');axs[0,1].set_ylabel('Primary RMSE');axs[0,1].legend(frameon=False,fontsize=8);panel(axs[0,1],1,'Extended training-budget learning curves')
n=nn.copy();n['label']=n.pool+' · '+n.architecture.str.split('_').str[0];n=n.sort_values(['architecture','pool']);axs[1,0].barh(n.label,1000*n.rmse_difference_native_5_minus_1,color=[colors[0] if v<0 else colors[2] for v in n.rmse_difference_native_5_minus_1]);axs[1,0].axvline(0,c='.4',lw=.7);axs[1,0].set_xlabel('1,000 × matched RMSE difference (n5 − n1 training)');panel(axs[1,0],2,'Eight matched native eligibility experiments')
a=read(R7,'rf_paired_uncertainty_v1/rmse_intervals');export(a,'RF14_registered_RF_bootstrap_intervals');print('RF paired method',a.method.unique(),a.pool.unique(),flush=True)
q=a[(a.pool=='primary')&a.method.eq('utc_date')].sort_values('point_rmse');q=q.head(35)
y=np.arange(len(q));ax=axs[1,1];ax.hlines(y,q.ci95_lower,q.ci95_upper,color='#92a3ab',lw=1);ax.scatter(q.point_rmse,y,c='#284a7a',s=16);ax.invert_yaxis();ax.set_yticks(y,[f'{i+1}' for i in y],fontsize=6);ax.set_ylabel('Best 35 registered primary fits (rank)');ax.set_xlabel('RMSE + date-bootstrap 95% CI');panel(ax,3,'Model uncertainty, not just point rankings')
title(fig,'RF sensitivity, convergence and evaluation robustness','Seed, training budget, native threshold and date-bootstrap intervals are separate experimental controls. Full registry in RF tables.');save(fig,'A16_RF_robustness_and_uncertainty')
# A17 all 900 recipes, annual/seasonal variation
a=read(R7,'fusion_tuning_v2/scores');a=a[a.pool.eq('primary')].copy();a['family']=a.recipe.map(family);o=a.sort_values(['family','balanced_rmse']).reset_index(drop=True)
cols=['rmse_2017','rmse_2018','rmse_2019','rmse_DJF','rmse_MAM','rmse_JJA','rmse_SON'];lab=['2017','2018','2019','DJF','MAM','JJA','SON']
fig,axs=plt.subplots(1,2,figsize=(13.2,10.2),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
im=heat(axs[0],o[cols],lab);bands(axs[0],o);fig.colorbar(im,ax=axs[0],label='Balanced RMSE',shrink=.65);panel(axs[0],0,'All 900 primary recipes × seven subperiods')
for f,g in a.groupby('family'):
 q=g[cols].quantile([.1,.5,.9]);x=np.arange(len(cols));axs[1].fill_between(x,q.loc[.1],q.loc[.9],alpha=.15,color=fc.get(f,'gray'));axs[1].plot(x,q.loc[.5],'-o',color=fc.get(f,'gray'),label=f)
axs[1].set_xticks(range(len(lab)),lab,rotation=30,ha='right');axs[1].set_ylabel('RMSE');axs[1].grid(alpha=.2);axs[1].legend(frameon=False);panel(axs[1],1,'Family medians and 10–90% spread')
title(fig,'Year-to-year and seasonal consistency of all tuning recipes','Registered 2017–2019 temporal diagnostics; variation among candidates is not a 23-year homogenization claim.');save(fig,'A17_all_recipes_annual_seasonal_robustness')
# A18 real mask sizes + persistence plus design statistics.
a=read(R6,'benchmark_masks_tuning_v1/case_summary');export(a,'DESIGN01_all_33077_registered_masks')
w=pd.read_csv(R5/'gap_persistence_development_v1/window_counts.csv');p=pd.read_csv(R5/'gap_persistence_development_v1/run_counts.csv');export(w,'DESIGN02_56_persistence_windows');export(p,'DESIGN03_gap_run_counts')
a['mask_group']=a.arm.where(a.arm.ne('circle'),'circle '+a.radius_km.fillna(0).astype(int).astype(str));print('arms',a.arm.unique(),flush=True)
order=['calendar','weather','circle 10','circle 50','circle 100','circle 200','circle 400'];order=[x for x in order if x in a.mask_group.unique()]
fig,axs=plt.subplots(2,2,figsize=(13,9.5),layout='constrained')
for i,(key,lab) in enumerate([('mask_grid_cells','Grid cells in registered mask'),('withheld_primary_fragment_rows','Potential withheld primary fragment rows')]):
 ax=axs[0,i];values=[np.log10(1+a[a.mask_group.eq(k)][key]) for k in order];v=ax.violinplot(values,showmedians=True,showextrema=False);[b.set_facecolor(colors[j%len(colors)]) for j,b in enumerate(v['bodies'])];ax.set_xticks(np.arange(len(order))+1,order,rotation=35,ha='right');ax.set_ylabel('log10(count + 1)');panel(ax,i,lab)
w['fraction']=w.cells_missing_entire_window/w.cells_eligible_every_day;w['year']=pd.to_datetime(w.centre).dt.year
ax=axs[1,0];ax.scatter(w.year,w.fraction*100,s=28,c='#168b96',alpha=.7);y=w.groupby('year').fraction.mean();ax.plot(y.index,100*y,color='#284a7a',lw=1.5);ax.set_ylabel('Eligible cells missing all seven days (%)');ax.set_xlabel('Development year');panel(ax,2,'56 persistence windows (not full-duration survival)')
p['censor']=np.where(p.left_censored|p.right_censored,'Boundary-censored','Both ends observed');q=p.groupby(['observed_run_days','censor']).cell_runs.sum().unstack(fill_value=0);q.plot(kind='bar',stacked=True,ax=axs[1,1],color=['#8b9db1','#df902c']);axs[1,1].set_yscale('log');axs[1,1].set_xlabel('Observed run length within 7-day window');axs[1,1].set_ylabel('Cell runs (log scale)');axs[1,1].legend(frameon=False,fontsize=8);panel(axs[1,1],3,'Observed gap-run lengths and censoring')
title(fig,'The missingness experiment is much broader than circular masking','Every registered mask and the separate development persistence audit; source-incomplete or boundary-censored intervals are not treated as full-duration truth.');save(fig,'A18_mask_geometry_and_persistence_diagnostics')
# A19 independent actual event matrix + conditional prediction interval performance
a=read(R8,'final_reports_v1/metrics');q=a.query("pool=='primary' and minimum_native==1 and weighting=='equal_date' and period=='all'")
models=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only'];ml=['Frozen','CAMS','Residual','Direct +XY','Residual −XY','Spatial']
def ev(task,kind):
 d=q.query("task==@task and kind==@kind and stratum=='event_core' and level!='any' and candidate in @models")
 return d.pivot(index='candidate',columns='level',values='rmse').reindex(models),d[d.candidate.eq('selected')].set_index('level').sample_rows
fig,axs=plt.subplots(2,2,figsize=(15,10.5),layout='constrained')
for i,(kind,task,ttl) in enumerate([('fragment','actual_gap','Physical event AERONET actual gaps'),('masked','real','Physical event masked satellite')]):
 p,n=ev(task,kind);skill=100*(1-p/p.loc['cams']);im=heat(axs[0,i],skill,[f'{k}\n({int(n.loc[k]):,})' for k in p.columns],ml,cmap='RdBu',norm=TwoSlopeNorm(vmin=-50,vcenter=0,vmax=50));fig.colorbar(im,ax=axs[0,i],label='RMSE skill (%)',shrink=.7);panel(axs[0,i],i,ttl)
ax=axs[1,0];ls=['<=0.2','0.2–0.5','0.5–0.8','0.8–1','1–1.5','>1.5']
for (kind,task,lab),color in zip([('masked','real','Masked MAIAC'),('fragment','actual_gap','Actual AERONET gaps'),('daily','any_gap','Daily gap composites')],colors):
 p=q.query("candidate=='selected' and kind==@kind and task==@task and stratum=='reference_aod'").set_index('level').reindex(ls)
 ax.plot(range(len(ls)),p.pi90_coverage*100,'-o',c=color,label=lab+' 90%');ax.plot(range(len(ls)),p.pi95_coverage*100,'--s',c=color,alpha=.75,label=lab+' 95%')
ax.axhline(90,c='.5',lw=.65,ls='-');ax.axhline(95,c='.5',lw=.65,ls='--');ax.set_xticks(range(len(ls)),ls,rotation=25);ax.set_ylabel('Empirical coverage (%)');ax.set_ylim(0,102);ax.legend(frameon=False,fontsize=7,ncol=2);panel(ax,2,'Extreme-AOD undercoverage across all tasks')
ax=axs[1,1]
for (kind,task,lab),color in zip([('masked','real','Masked MAIAC'),('fragment','actual_gap','Actual gaps'),('daily','any_gap','Daily composites')],colors):
 p=q.query("candidate=='selected' and kind==@kind and task==@task and stratum=='reference_aod'").set_index('level').reindex(ls)
 ax.plot(range(len(ls)),p.pi90_width,'-o',c=color,label=lab+' 90%');ax.plot(range(len(ls)),p.pi95_width,'--s',c=color,alpha=.75,label=lab+' 95%')
ax.set_xticks(range(len(ls)),ls,rotation=25);ax.set_ylabel('Mean prediction interval width (AOD)');ax.legend(frameon=False,fontsize=7,ncol=2);panel(ax,3,'Interval width, not just marginal coverage')
title(fig,'Independent event evidence and conditional prediction uncertainty','Final 2022–2025 test; event sample memberships in parentheses, calibrated interval target = observable MAIAC, not true all-weather AOD.');save(fig,'A19_final_physical_events_and_prediction_intervals')
print('EXTRA COMPLETE',flush=True)
