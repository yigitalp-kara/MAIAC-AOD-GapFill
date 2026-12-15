#!/usr/bin/env python3
"""Full, descriptive model inventory atlas. No model selection, training or new test-data access."""
from pathlib import Path
import json,warnings,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator,PercentFormatter
R=Path('results');R6=R/'rebuild_2026_12_06';R7=R/'rebuild_2026_12_07';R8=R/'rebuild_2026_12_08'
O=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');F=O/'figures';T=O/'tables'
S=Path('MAKALE/RESULTS_PACKAGE_2026-12-09')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold','axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','axes.grid':False})
SEL='fusion::residual_derived_with_coordinates__natural__fusion_L20_a1_t1.25_d0.1'
family_order=['CAMS baseline','RF only','Background duplicates','Gate only','RF + fusion','Gate + fusion','Spatial only']
palette=dict(zip(family_order,['#df902c','#284a7a','#8b9db1','#9b71af','#168b96','#659552','#a65b3f']))
short_arch={'direct_derived_with_coordinates':'D · derived · +XY','direct_derived_without_coordinates':'D · derived · −XY','direct_raw_with_coordinates':'D · raw · +XY','direct_raw_without_coordinates':'D · raw · −XY','residual_derived_with_coordinates':'R · derived · +XY','residual_derived_without_coordinates':'R · derived · −XY','residual_raw_with_coordinates':'R · raw · +XY','residual_raw_without_coordinates':'R · raw · −XY'}
arch_order=list(short_arch)
pools=['primary','west','central','east'];poollab=['Primary','West','Central','East']
nodes={'natural':'N','enriched':'E','enriched_ipw':'IPW'}
def read(root,n,**kw):return pd.read_parquet(root/(n+'.parquet'),**kw)
def export(x,n):x.to_parquet(T/(n+'.parquet'),index=False)
def save(fig,n):
 fig.savefig(F/(n+'.png'),dpi=270,bbox_inches='tight',facecolor='white');fig.savefig(F/(n+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig);print(n,flush=True)
def title(fig,main,sub):
 fig.suptitle(main+'\n'+sub,x=.01,ha='left',fontsize=16,fontweight='bold',color='#183147')
def panel(ax,i,s): ax.set_title(f'{chr(97+i)}) {s}',loc='left',color='#183147',pad=8)
def family(x):
 if x in ['cams','cams_development_bias'] or x.startswith('baseline::'):return 'CAMS baseline'
 if x.startswith('rf::') or x.startswith('refinement::'):return 'RF only'
 if '__spatial_only_' in x:return 'Spatial only'
 if '__gate_fusion_' in x:return 'Gate + fusion'
 if '__fusion_' in x:return 'RF + fusion'
 if '__gate_' in x:return 'Gate only'
 if '__background' in x:return 'Background duplicates'
 return 'RF only'
def modelkey(row):
 if row.kind=='fusion':return 'fusion::'+row.recipe
 if row.kind=='baseline':return row.architecture
 return f'rf::n{int(row.training_minimum_native)}::{row.architecture}::{row.sampling_arm}'
def short_id(key):
 if key==SEL:return 'Selected: R-derived +XY, L20'
 if key in ['cams','cams_development_bias']:return key.replace('_',' ')
 if key.startswith('rf::'):
  _,n,a,s=key.split('::');return f'{short_arch.get(a,a)} · {nodes.get(s,s)} · {n}'
 if key.startswith('fusion::'):
  a=key.split('::')[1];parts=a.split('__');return short_arch.get(parts[0],parts[0])+' · '+parts[-1].replace('gate_fusion','GF').replace('spatial_only','SO').replace('fusion','F')
 return key
def legend_family(fig):
 fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='',markersize=6,color=palette[k],label=k) for k in family_order]+[Line2D([0],[0],marker='*',markersize=11,color='#cf3f35',linestyle='',label='Frozen recipe')],loc='outside lower center',ncol=4,frameon=False,fontsize=8)
def order_candidates(ids,score=None):
 d=pd.DataFrame({'candidate_id':list(ids)});d['family']=d.candidate_id.map(family);d['f_order']=pd.Categorical(d.family,categories=family_order,ordered=True)
 if score is not None:d['score']=d.candidate_id.map(score)
 else:d['score']=0
 return d.sort_values(['f_order','score','candidate_id'],na_position='last').reset_index(drop=True)
def family_bands(ax,order,fontsize=8):
 for k,g in order.groupby('family',sort=False):
  l=int(g.index.min());u=int(g.index.max());ax.axhline(l-.5,color='white',lw=.65)
  if u-l+1>=15:ax.text(-.025,(l+u)/2,k+'  '+str(u-l+1),transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=fontsize,color=palette[k])
  else:ax.plot([-.009,-.009],[l,u],transform=ax.get_yaxis_transform(),clip_on=False,lw=3,color=palette[k])
 if SEL in set(order.candidate_id):
  i=int(order.index[order.candidate_id.eq(SEL)][0]);ax.axhline(i,color='#cf3f35',lw=1.3)
 ax.set_yticks([]);ax.set_ylabel('')
def heat(ax,mat,lab,order=None,lim=None,cmap='RdBu_r',norm=None):
 if norm is None: norm=Normalize(vmin=lim[0],vmax=lim[1]) if lim else None
 cm=plt.get_cmap(cmap).copy();cm.set_bad('#d8dce0')
 im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap=cm,norm=norm)
 ax.set_xticks(np.arange(len(lab)),lab,rotation=35,ha='right')
 if order is not None:family_bands(ax,order)
 return im
def family_scat(ax,z,x,y,ms=19):
 for k in family_order:
  g=z[z.family.eq(k)];ax.scatter(g[x],g[y],s=ms,color=palette[k],alpha=.55,linewidths=0,rasterized=True)
 t=z[z.candidate_id.eq(SEL)]
 if len(t):ax.scatter(t[x],t[y],s=160,marker='*',c='#cf3f35',edgecolors='white',linewidths=.65,zorder=8)
 ax.grid(alpha=.18);ax.set_xlabel(x.replace('_',' '));ax.set_ylabel(y.replace('_',' '))
# Shared evidence tables, no loss of candidate identities.
A=read(R6,'rf_stage_a_v1/model_scores');B=read(R7,'rf_stage_b_v1/model_scores');C=read(R7,'rf_refinement_v1/model_scores')
for x,n in [(A,'RF01_80_hyperparameter_fits'),(B,'RF02_96_architecture_sampling_fits'),(C,'RF03_64_refinement_fits')]:export(x,n)
for file,n in [('rf_seed_confirmation_v1/model_scores','RF04_seed_fits'),('rf_learning_curve_v1/model_scores','RF05_learning_curve_fits'),('rf_min_native_v1/model_scores','RF06_native_training_fits'),('rf_paired_uncertainty_v1/paired_intervals','RF07_paired_intervals'),('rf_min5_evaluation_v1/scores','RF08_native5_scores')]:export(read(R7,file),n)
cat=read(R8,'aeronet_fragment_scores_v2/catalogue').query("pool=='primary'").reset_index(drop=True)
E=read(R8,'model_selection_evidence_v1/candidate_evidence');E['family']=E.candidate_id.map(family)
export(E,'ALL01_1840_selection_rows'); et=E.query('minimum_native_eval==1').copy()
def cond(n,filtered=True):
 filters=[('period','==','all'),('estimator','==','balanced_date')] if filtered else None
 d=read(R8,f'conditional_diagnostics_v1/n{n}_primary_metrics',filters=filters);d['candidate_id']=[modelkey(x) for x in d.itertuples()];d['family']=d.candidate_id.map(family)
 assert not d.duplicated(['candidate_id','period','estimator','stratum']).any()
 return d
def ground(n,daily=False,task=None):
 root='aeronet_daily_scores_v2' if daily else 'aeronet_fragment_scores_v2'
 w='equal_date_site_location' if daily else 'equal_date_site_fragment'
 filt=[('period','==','all'),('weighting','==',w)]
 if task:filt.append(('task','==',task))
 d=read(R8,f'{root}/reports/primary_n{n}_metrics',filters=filt);d['family']=d.candidate_id.map(family);return d
co=cond(1);co5=cond(5);gg=ground(1);gg5=ground(5);dd=ground(1,True);dd5=ground(5,True)
for d,name in [(co,'ALL02_masked_all_strata_n1'),(co5,'ALL03_masked_all_strata_n5'),(gg,'ALL04_ground_all_strata_n1'),(gg5,'ALL05_ground_all_strata_n5'),(dd,'ALL06_daily_all_strata_n1'),(dd5,'ALL07_daily_all_strata_n5')]:export(d,name)
# Full candidate metrics: same exact primary tuning cohorts, explicit missing not substituted.
z=et.copy()
for src,prefix,task in [(co,'mask',None),(gg,'gap','actual_gap'),(gg,'station_mask','station_mask_observed'),(dd,'daily','product_any_gap')]:
 d=src[src.stratum.eq('real::all::all' if task is None else 'all')].copy()
 if task:d=d[d.task.eq(task)]
 d=d[['candidate_id','rmse','mae','bias','pearson_r','r2']].rename(columns={x:prefix+'_'+x for x in ['rmse','mae','bias','pearson_r','r2']})
 z=z.merge(d,on='candidate_id',how='left',validate='one_to_one')
export(z,'ALL08_920_candidate_multimetric_dashboard')
z.to_csv(T/'ALL08_920_candidate_multimetric_dashboard.csv',index=False,float_format='%.8g')
score=et.set_index('candidate_id').masked_rmse
# A01 every RF configuration, contexts never conflated.
fig,axs=plt.subplots(2,2,figsize=(14,12),layout='constrained')
aa=A.pivot(index='setting',columns=['anchor','pool'],values='balanced_rmse')
cols=[(a,p) for a in A.anchor.unique() for p in pools];aa=aa.reindex(columns=pd.MultiIndex.from_tuples(cols));aa=aa.loc[aa.mean(axis=1).sort_values().index]
im=heat(axs[0,0],aa.to_numpy(),[a.split('_')[0][0].upper()+' / '+p[:2].upper() for a,p in cols],cmap='viridis_r');axs[0,0].set_yticks(range(len(aa)),aa.index.str.replace('_',' '));panel(axs[0,0],0,'80 RF fits: settings × 2 anchors × 4 regions')
for i in range(len(aa)):
 for j in range(len(cols)):axs[0,0].text(j,i,f'{aa.iloc[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if im.norm(aa.iloc[i,j])>.53 else 'black')
fig.colorbar(im,ax=axs[0,0],label='RMSE')
for j,(d,name) in enumerate([(B,'96 fits: architecture × sampling × region'),(C,'64 fits: refined 1,024 rows per date')],1):
 ax=axs.flat[j];p=d.pivot(index=['architecture','sampling_arm'],columns='pool',values='balanced_rmse').reindex(columns=pools);p=p.reindex([i for i in [(a,s) for a in arch_order for s in ['natural','enriched','enriched_ipw']] if i in p.index])
 im=heat(ax,p, poollab,cmap='viridis_r');ax.set_yticks(range(len(p)),[short_arch[a]+' · '+nodes[s] for a,s in p.index],fontsize=7)
 for i in range(len(p)):
  for k in range(4):ax.text(k,i,f'{p.iloc[i,k]:.3f}',ha='center',va='center',fontsize=7,color='white' if im.norm(p.iloc[i,k])>.55 else 'black')
 panel(ax,j,name);fig.colorbar(im,ax=ax,label='RMSE')
ax=axs[1,1];small=B.merge(C,on=['pool','architecture','sampling_arm'],suffixes=('_256','_1024'));small['delta']=small.balanced_rmse_1024-small.balanced_rmse_256
for a,g in small.groupby('architecture'):
 ax.scatter(g.fit_seconds_1024/np.maximum(g.fit_seconds_256,1e-8),100*g.delta/g.balanced_rmse_256,s=30,alpha=.8,label=short_arch[a])
ax.axhline(0,ls='--',c='.35');ax.set_xlabel('Refined fit time / original fit time');ax.set_ylabel('RMSE change (%)');ax.legend(frameon=False,fontsize=7,ncol=2);panel(ax,3,'Cost–accuracy impact of refinement (matched fits)')
title(fig,'RF experimental ladder','D = direct · R = residual · XY = latitude/longitude · N = natural · E = enriched · IPW = inverse probability weighting');save(fig,'A01_RF_full_experimental_ladder')
# A02 full 900 candidate grid
fr=read(R7,'fusion_tuning_v2/candidate_ranking');export(fr,'FUSION01_900_recipe_parameter_grid')
bases=fr.base.dropna().unique().tolist();gates=[None,.2,.45,.8];L=[20,40,80,120];aspects=[1,2,4];tapers=[1.25,1.75];dens=[.1,.35,1.]
params=[(l,a) for l in L for a in aspects];cols=[(t,d) for t in tapers for d in dens]
allgrid=fr[fr.branch.isin(['fusion','gate_fusion'])];norm=Normalize(allgrid.four_context_rmse.min(),allgrid.four_context_rmse.max())
fig,axs=plt.subplots(3,4,figsize=(16,12.5),layout='constrained')
for i,base in enumerate(bases):
 for j,gate in enumerate(gates):
  ax=axs[i,j];q=fr[fr.base.eq(base)&(fr.branch.eq('fusion') if gate is None else (fr.branch.eq('gate_fusion')&fr.gate.eq(gate)))]
  p=q.pivot(index=['L','aspect'],columns=['taper_end','density_constant'],values='four_context_rmse').reindex(index=pd.MultiIndex.from_tuples(params),columns=pd.MultiIndex.from_tuples(cols));assert p.notna().all().all()
  im=heat(ax,p,[f'{t:g}\n{d:g}' for t,d in cols],cmap='viridis_r',norm=norm)
  ax.tick_params(axis='x',rotation=0);ax.set_yticks(range(len(params)),[f'{l:g} km / {a:g}:1' for l,a in params] if j==0 else ['']*len(params));ax.set_title(('No gate' if gate is None else f'Gate {gate:g}') if i==0 else ('No gate' if gate is None else f'g = {gate:g}'),fontsize=10)
  if j==0:ax.set_ylabel(short_arch[base.split('__')[0]]+'\nLength / aspect')
  a,b=np.unravel_index(np.argmin(p.to_numpy()),p.shape);ax.add_patch(Rectangle((b-.48,a-.48),.96,.96,fill=False,edgecolor='white',lw=1.6))
  if base=='residual_derived_with_coordinates__natural' and gate is None:ax.scatter(0,0,marker='*',s=140,c='#cf3f35',edgecolors='white',linewidths=.6,zorder=5)
  if i==2:ax.set_xlabel('Taper factor / density')
fig.colorbar(im,ax=axs.ravel().tolist(),label='Four-context balanced RMSE',shrink=.66,pad=.015)
title(fig,'864 RF–spatial fusion permutations','All 3 residual backgrounds × 4 gate states × 4 lengths × 3 aspects × 2 taper factors × 3 densities; white box = within-panel minimum; red star = frozen recipe');save(fig,'A02_fusion_full_parameter_landscape')
# A03 remaining 36 non-composite fusion variants + family distributions
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
q=fr[fr.branch.isin(['background','gate'])].copy();q['gate_label']=q.gate.fillna(0)
for base,g in q.groupby('base'):
 axs[0,0].plot(g.sort_values('gate_label').gate_label,g.sort_values('gate_label').four_context_rmse,'-o',lw=2,label=short_arch[base.split('__')[0]])
axs[0,0].set_xticks([0,.2,.45,.8],['No gate','.20','.45','.80']);axs[0,0].set_ylabel('Four-context RMSE');axs[0,0].legend(frameon=False,fontsize=8);panel(axs[0,0],0,'12 background / gate configurations')
q=fr[fr.branch.eq('spatial_only')];p=q.pivot(index='L',columns=['taper_end','density_constant'],values='four_context_rmse').reindex(index=L,columns=pd.MultiIndex.from_tuples(cols))
im=heat(axs[0,1],p,[f'{t}/{d}' for t,d in cols],cmap='viridis_r');axs[0,1].set_yticks(range(4),[f'{l} km' for l in L]);panel(axs[0,1],1,'24 spatial-only configurations');fig.colorbar(im,ax=axs[0,1],label='RMSE')
for i in range(4):
 for j in range(6):axs[0,1].text(j,i,f'{p.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if im.norm(p.iloc[i,j])>.55 else 'black')
for i,(key,lab) in enumerate([('L','Kernel length (km)'),('aspect','Wind-aligned aspect ratio')],2):
 ax=axs.flat[i];p=fr[fr.branch.isin(['fusion','gate_fusion'])];levels=sorted(p[key].unique());data=[p[p[key].eq(x)].four_context_rmse for x in levels]
 v=ax.violinplot(data,showmedians=True,showextrema=False);[body.set_facecolor('#168b96') for body in v['bodies']];[body.set_alpha(.65) for body in v['bodies']]
 ax.set_xticks(np.arange(len(levels))+1,[f'{x:g}' for x in levels]);ax.set_xlabel(lab);ax.set_ylabel('RMSE across all other settings');panel(ax,i,'Complete marginal sensitivity')
title(fig,'Components, alternatives and marginal sensitivity','All remaining background / gate / spatial-only recipes and distributions across the 864 hybrid configurations');save(fig,'A03_fusion_component_and_marginal_sensitivity')
# A04 920 candidate heatmap; columns transformed independently to performance percentiles.
metrics=['masked_rmse','mask_mae','mask_bias','mask_pearson_r','aeronet_actual_gap_rmse','gap_mae','gap_bias','gap_pearson_r','aeronet_low_aod_rmse','event_window_rmse','daily_any_gap_rmse','station_mask_rmse']
labs=['Mask RMSE','Mask MAE','|Mask bias|','Mask r','Actual gap RMSE','Gap MAE','|Gap bias|','Gap r','Low AOD RMSE','Event RMSE','Any-gap daily RMSE','Station-mask RMSE']
order=order_candidates(z.candidate_id,score);p=z.set_index('candidate_id').reindex(order.candidate_id)[metrics].copy()
for c in metrics:
 v=p[c].abs() if 'bias' in c else p[c];p[c]=v.rank(pct=True,ascending='pearson' not in c)
fig,axs=plt.subplots(1,2,figsize=(15,11),gridspec_kw={'width_ratios':[3.4,1.4]},layout='constrained')
im=heat(axs[0],p,labs,order,lim=(0,1),cmap='RdYlBu_r');fig.colorbar(im,ax=axs[0],label='Within-cohort percentile rank (blue = lower error / higher correlation)',shrink=.65);axs[0].set_xlabel('Every row = one registered candidate; gray = unavailable')
panel(axs[0],0,'All 920 candidates, 12 complementary metrics')
for k,g in z.groupby('family'):
 vals=g.masked_rmse.sort_values().to_numpy();axs[1].plot(vals,np.linspace(0,1,len(vals)),lw=2,color=palette[k],label=f'{k} ({len(g)})')
axs[1].axvline(float(z[z.candidate_id.eq(SEL)].masked_rmse.iloc[0]),c='#cf3f35',ls='--',label='Frozen recipe');axs[1].set_xlabel('Transferred-mask RMSE');axs[1].set_ylabel('Within-family empirical cumulative fraction');axs[1].legend(frameon=False,fontsize=8);axs[1].grid(alpha=.2);panel(axs[1],1,'Full distribution by recipe family')
title(fig,'All-candidate multi-metric performance atlas','Primary tuning, 2017–2019; same metric-specific cohort and separate ranks; no final-test model selection');save(fig,'A04_920_model_multimetric_score_matrix')
# A05 multi-objective landscape and cross-metric conflicts
fig,axs=plt.subplots(2,3,figsize=(15,10),layout='constrained')
for i,(x,y,ttl) in enumerate([('masked_rmse','aeronet_actual_gap_rmse','Masked satellite vs actual gap'),('masked_rmse','daily_any_gap_rmse','Masked satellite vs daily gap'),('aeronet_low_aod_rmse','event_window_rmse','Low-AOD vs documented events'),('mask_pearson_r','gap_pearson_r','Satellite vs ground correlation'),('mask_bias','gap_bias','Signed bias transport')]):
 family_scat(axs.flat[i],z,x,y);panel(axs.flat[i],i,ttl)
ax=axs.flat[5];rank=z[['masked_rmse','aeronet_actual_gap_rmse','daily_any_gap_rmse','event_window_rmse','aeronet_low_aod_rmse']].rank();corr=rank.corr(method='spearman');im=ax.imshow(corr,cmap='RdBu',vmin=-1,vmax=1);lab=['Mask','Actual gap','Daily gap','Event','Low AOD'];ax.set_xticks(range(5),lab,rotation=40,ha='right');ax.set_yticks(range(5),lab)
for i in range(5):
 for j in range(5):ax.text(j,i,f'{corr.iloc[i,j]:+.2f}',ha='center',va='center',fontsize=9,color='white' if abs(corr.iloc[i,j])>.6 else 'black')
fig.colorbar(im,ax=ax,label='Spearman rank correlation',shrink=.75);panel(ax,5,'Agreement of ranking objectives')
legend_family(fig);title(fig,'Why a single overall winner is not sufficient','Every tuning candidate shown; comparable cohorts within a panel, but each panel has a distinct scientific target');save(fig,'A05_all_model_multiobjective_tradeoffs')
# A06 conditional metrics: every candidate x every real/circular stratum; paired to CAMS within stratum
order=order_candidates(co.candidate_id.unique(),score);raw=co.pivot(index='candidate_id',columns='stratum',values='rmse');strata=co.stratum.drop_duplicates().tolist()
raw=raw.reindex(index=order.candidate_id,columns=strata);skill=100*(1-raw/raw.loc['cams'])
labs=[s.replace('real::','').replace('circle::radius_km::','r=').replace('::',' · ').replace('gt_','>').replace('le_','≤').replace('_',' ') for s in strata]
fig,axs=plt.subplots(2,1,figsize=(17,12),gridspec_kw={'height_ratios':[4,1.1]},layout='constrained')
norm=TwoSlopeNorm(vmin=-60,vcenter=0,vmax=60);im=heat(axs[0],skill,labs,order,cmap='RdBu',norm=norm);axs[0].tick_params(axis='x',labelbottom=False);panel(axs[0],0,'Every 918 masked-MAIAC candidate × 40 conditional strata')
med=skill.assign(family=order.family.to_numpy()).groupby('family').median().reindex(family_order)
im2=heat(axs[1],med,labs,cmap='RdBu',norm=norm);axs[1].set_yticks(range(len(med)),med.index);panel(axs[1],1,'Family median, not a post-hoc best-variant envelope')
fig.colorbar(im,ax=axs,label='RMSE skill relative to CAMS (%) · blue = improvement; clipped at ±60%',shrink=.65)
title(fig,'Conditional benchmark × model universe','AOD, cloud cover, wind, surface, orbit, QA/retrieval, donor arm and circular mask radii; same registered comparison within each column');save(fig,'A06_all_models_conditional_skill_heatmap')
# A07 full distribution response to AOD and gap distance; ribbons by family.
def ribbon(ax,d,levels,lab,baseline,candidate=SEL):
 p=d.pivot(index='candidate_id',columns='stratum',values='rmse').reindex(columns=levels)
 for f in ['RF only','RF + fusion','Gate + fusion','Spatial only']:
  a=p[p.index.map(family)==f];q=a.quantile([.1,.5,.9]);x=np.arange(len(levels));ax.fill_between(x,q.loc[.1],q.loc[.9],color=palette[f],alpha=.13);ax.plot(x,q.loc[.5],'-o',ms=3,color=palette[f],label=f)
 for k,col,style,label in [(baseline,'#df902c','--','CAMS'),(candidate,'#cf3f35','-','Frozen recipe')]:
  if k in p.index:ax.plot(range(len(levels)),p.loc[k],style,lw=2.3,marker='o',ms=4,c=col,label=label)
 ax.set_xticks(range(len(levels)),lab,rotation=20,ha='right');ax.set_ylabel('RMSE');ax.grid(axis='y',alpha=.2)
aod=['le_0.2','gt_0.2_le_0.5','gt_0.5_le_0.8','gt_0.8_le_1','gt_1_le_1.5','gt_1.5'];al=['≤0.2','0.2–0.5','0.5–0.8','0.8–1','1–1.5','>1.5']
ds=['le_10','gt_10_le_50','gt_50_le_100','gt_100_le_200','gt_200_le_400','gt_400','no_support'];dl=['≤10','10–50','50–100','100–200','200–400','>400','No support']
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
ribbon(axs[0,0],co,['real::aod::'+k for k in aod],al,'cams');panel(axs[0,0],0,'Masked MAIAC: AOD magnitude')
ribbon(axs[0,1],gg[gg.task.eq('actual_gap')],['aod_'+k for k in aod],al,'cams');panel(axs[0,1],1,'AERONET: actual-gap AOD magnitude')
ribbon(axs[1,0],co,['real::distance::'+k for k in ds],dl,'cams');panel(axs[1,0],2,'Masked MAIAC: distance to retained data')
ribbon(axs[1,1],gg[gg.task.eq('actual_gap')],['distance_'+k if k not in ['gt_400','no_support'] else 'distance_gt_400_finite' if k=='gt_400' else k for k in ds],dl,'cams');panel(axs[1,1],3,'AERONET: actual-gap distance')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=6,frameon=False,fontsize=8)
title(fig,'Model family behaviour across aerosol and support regimes','All variants contribute to medians and 10th–90th percentile envelopes; envelopes describe candidate spread, not sampling confidence intervals');save(fig,'A07_model_family_regime_envelopes')
# A08 all ground candidates, multiple evaluation protocols x AOD regimes
order=order_candidates(gg.candidate_id.unique(),score)
fig,axs=plt.subplots(1,3,figsize=(16,10.5),layout='constrained',sharey=True)
for i,(d,task,ttl) in enumerate([(gg,'actual_gap','Actual satellite gaps'),(gg,'station_mask_observed','Withheld observed station cells'),(dd,'product_any_gap','Daily any-gap composites')]):
 p=d[d.task.eq(task)].pivot(index='candidate_id',columns='stratum',values='rmse').reindex(index=order.candidate_id,columns=['all']+['aod_'+k for k in aod]+['tail_gt_0.8'])
 b=d[(d.task==task)&(d.candidate_id=='cams')].set_index('stratum').rmse;p=100*(1-p/b.reindex(p.columns))
 im=heat(axs[i],p,['All']+al+['>0.8 tail'],order if i==0 else None,cmap='RdBu',norm=TwoSlopeNorm(vmin=-50,vcenter=0,vmax=50));axs[i].set_yticks([]);panel(axs[i],i,ttl)
 if i:
  for k,g in order.groupby('family',sort=False):axs[i].axhline(g.index.min()-.5,color='white',lw=.65)
  axs[i].axhline(int(order.index[order.candidate_id.eq(SEL)][0]),color='#cf3f35',lw=1.3)
fig.colorbar(im,ax=axs,label='RMSE skill vs matched CAMS reference (%) · blue is better (±50% clipped)',shrink=.65);title(fig,'Independent ground-reference diagnostics for the full model library','2017–2019 tuning cohorts · same reference set within each column · 920 registered candidates, plus unblended baselines in source tables');save(fig,'A08_all_AERONET_model_regime_matrices')
# A09 geometric fidelity for all candidates; map exact registry identity.
s=read(R8,'spatial_structure_v1/reports/n1_primary_metrics',filters=[('period','==','all'),('weighting','==','balanced_date')])
def spatial_id(x):
 if x=='raw_maiac':return x
 parts=x.split('::')
 if parts[0]=='fusion':return '::'.join(parts[:-1])
 if parts[0]=='baseline':return parts[1]
 return 'rf::n1::'+parts[1]+'::'+parts[2]
s['id']=s.candidate_id.map(spatial_id)
export(s,'ALL09_spatial_structure_full')
order=order_candidates([x for x in s.id.unique() if x!='raw_maiac'],score)
lags=['lag_le_10','lag_gt_10_le_25','lag_gt_25_le_50','lag_gt_50_le_100','lag_gt_100_le_200','adjacent_east_west','adjacent_north_south','adjacent_axial']
ll=['≤10','10–25','25–50','50–100','100–200','E–W','N–S','Axial']
fig,axs=plt.subplots(1,3,figsize=(15,9.5),gridspec_kw={'width_ratios':[1.15,1.15,1.35]},layout='constrained')
for i,metric in enumerate(['semivariance_ratio_to_raw','gradient_ratio_to_raw']):
 d=s.pivot(index='id',columns='group',values=metric).reindex(index=order.candidate_id,columns=lags);im=heat(axs[i],d,ll,order if i==0 else None,cmap='magma',lim=(0,1.3));axs[i].set_yticks([]);panel(axs[i],i,'Semivariance ratio' if i==0 else 'Gradient-magnitude ratio');fig.colorbar(im,ax=axs[i],label='Relative to raw MAIAC (=1)',shrink=.63)
v=s[s.group.eq('adjacent_axial')][['id','gradient_ratio_to_raw','semivariance_ratio_to_raw','increment_rmse_vs_raw','gradient_histogram_tv_to_raw']].rename(columns={'id':'candidate_id'}).merge(et[['candidate_id','masked_rmse','family']],on='candidate_id')
family_scat(axs[2],v,'masked_rmse','gradient_ratio_to_raw');axs[2].axhline(1,c='.3',ls='--',lw=1);panel(axs[2],2,'Accuracy vs short-range texture')
legend_family(fig);title(fig,'Spatial structure of the entire reconstruction ensemble','Empirical physical-distance semivariance, directional increments and gradient distributions; values close to one indicate preservation of observed variance, not necessarily lower error');save(fig,'A09_full_spatial_structure_and_texture')
# A10 native threshold / geography / annual metrics 900 recipes
n1=read(R7,'fusion_tuning_v2/scores');n5=read(R7,'fusion_min5_v1/scores')
export(n1,'FUSION02_3600_context_scores_n1');export(n5,'FUSION03_3600_context_scores_n5')
print('n5 columns',list(n5),flush=True)
n1['id']='fusion::'+n1.recipe;n5['id']='fusion::'+n5.recipe
p=n1.pivot(index='id',columns='pool',values='balanced_rmse').reindex(columns=pools);q=n5.pivot(index='id',columns='pool',values='balanced_rmse').reindex(columns=pools)
order=order_candidates(p.index,score)
fig,axs=plt.subplots(1,3,figsize=(15,10),gridspec_kw={'width_ratios':[1.05,1.05,1.45]},layout='constrained')
u=p.reindex(order.candidate_id);v=q.reindex(order.candidate_id)
im=heat(axs[0],u,poollab,order,cmap='viridis_r',lim=(min(u.min().min(),v.min().min()),max(u.max().max(),v.max().max())));panel(axs[0],0,'Minimum native = 1')
im2=heat(axs[1],v,poollab,cmap='viridis_r',norm=im.norm);axs[1].set_yticks([]);panel(axs[1],1,'Minimum native = 5');fig.colorbar(im,ax=axs[:2],label='Balanced RMSE',shrink=.64)
colors=['#284a7a','#168b96','#df902c','#a65b3f']
for j,k in enumerate(pools):axs[2].scatter(p[k],q[k],s=10,color=colors[j],alpha=.45,label=poollab[j],rasterized=True)
lo=min(p.min().min(),q.min().min());hi=max(p.max().max(),q.max().max());axs[2].plot([lo,hi],[lo,hi],ls='--',color='.4');axs[2].set_xlabel('n1 evaluation RMSE');axs[2].set_ylabel('n5 evaluation RMSE');axs[2].legend(frameon=False);panel(axs[2],2,'All 900 paired recipes across regions')
title(fig,'Sensitivity to observation eligibility and geographic transfer','900 recipe configurations × four spatial contexts × two native-pixel thresholds; not the same target population across thresholds');save(fig,'A10_all_fusion_native_and_region_robustness')
# A11 physical event windows; every candidate row + event-level cohort
v=read(R8,'physical_event_evaluation_v1/event_metrics',filters=[('minimum_native','==',1),('task','==','actual_gap'),('window','==','core'),('stratum','==','all'),('weighting','==','equal_date_site_fragment')])
export(v,'ALL10_all_tuning_physical_event_candidate_scores')
p=v.pivot(index='candidate_id',columns='label',values='rmse');labels=[k for k in p.columns if k.startswith('E')];p=p[labels];order=order_candidates(p.index,score);p=p.reindex(order.candidate_id);p=100*(1-p/p.loc['cams'])
fig,axs=plt.subplots(2,1,figsize=(16,11),gridspec_kw={'height_ratios':[4,1]},layout='constrained');im=heat(axs[0],p,labels,order,cmap='RdBu',norm=TwoSlopeNorm(vmin=-70,vcenter=0,vmax=70));axs[0].tick_params(axis='x',labelbottom=False);panel(axs[0],0,'Physical-event core windows × all methods')
med=p.assign(family=order.family.to_numpy()).groupby('family').median().reindex(family_order);im=heat(axs[1],med,labels,cmap='RdBu',norm=im.norm);axs[1].set_yticks(range(len(med)),med.index);panel(axs[1],1,'Median method-family performance');fig.colorbar(im,ax=axs,label='RMSE skill relative to CAMS (%) · ±70% clipped',shrink=.62)
title(fig,'Event-based validation beyond an aggregate error score','Predeclared 2017–2019 physical events only; separate final 2022–25 scores in A19; gray = unavailable reference cohort');save(fig,'A11_all_model_event_window_matrix')
# A12 complete selection and real measured computation
t=read(R8,'frozen_model_v1/direct_finalist_decision_table');t['family']=t.candidate_id.map(family);export(t,'ALL11_62_finalist_direct_performance')
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for i,(x,y,ttl) in enumerate([('direct_mean_case_seconds','masked_rmse','Runtime vs transferred-mask error'),('direct_mean_case_seconds','aeronet_actual_gap_rmse','Runtime vs AERONET error'),('direct_max_case_peak_rss_bytes','masked_rmse','Peak memory vs masked error')]):
 family_scat(axs.flat[i],t,x,y,ms=32);panel(axs.flat[i],i,ttl)
ax=axs.flat[3];states=[('All candidates',len(et)),('Numerically eligible',int(et.numeric_eligibility.sum())),('Within 0.005',int(et.within_0p005_of_best_eligible.sum())),('Direct timing',len(t)),('Selected',1)];ax.barh([a for a,b in states],[b for a,b in states],color=['#284a7a','#168b96','#659552','#8b9db1','#cf3f35']);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlabel('Candidate count (log scale)')
for i,(a,b) in enumerate(states):ax.text(b*1.08,i,str(b),va='center',fontweight='bold');ax.set_xlim(.7,1500)
panel(ax,3,'Predeclared selection funnel')
legend_family(fig);title(fig,'Model complexity and computation are part of the scientific comparison','All 62 numerically eligible near-best candidates were directly timed on matched controlled cases; no estimated component timing mixed with direct measurements');save(fig,'A12_full_selection_runtime_and_memory')
# A13 42-feature importance all variables; original diagnostic + group permutation.
mi=pd.read_csv(S/'tables/feature_impurity_importance.csv');gp=pd.read_csv(S/'tables/feature_group_permutation_summary.csv')
def featgroup(k):
 for _,r in pd.read_csv(S/'tables/feature_group_permutation_repeats.csv').drop_duplicates('group').iterrows():
  if k in r.features.split(';'):return r.group
 return 'Other'
mi['group']=mi.feature.map(featgroup);gp_order=gp.query("mode=='global'").sort_values('delta_rmse_mean').group.tolist();cc=dict(zip(gp_order,['#a2adb8','#8174a6','#dd9a57','#6ca3bc','#89a472','#284a7a','#168b96']))
fig,axs=plt.subplots(1,2,figsize=(14,11),gridspec_kw={'width_ratios':[1.05,1]},layout='constrained')
m=mi.sort_values('mean_decrease_impurity');axs[0].barh(m.feature,100*m.mean_decrease_impurity,color=m.group.map(cc),height=.8);axs[0].tick_params(axis='y',labelsize=7);axs[0].set_xlabel('Mean decrease in impurity (%)');panel(axs[0],0,'All 42 predictors, frozen residual RF')
for i,(mode,label) in enumerate([('global','Across dates'),('within_date','Within date')]):
 g=gp[gp['mode'].eq(mode)].set_index('group').loc[gp_order];x=g.delta_rmse_mean.to_numpy();y=np.arange(len(gp_order))+(i-.5)*.24;axs[1].barh(y,x,height=.23,color=['#284a7a','#df902c'][i],label=label);axs[1].errorbar(x,y,xerr=np.stack([x-g.delta_rmse_min,g.delta_rmse_max-x]),fmt='none',ecolor='.2',capsize=2)
axs[1].set_yticks(range(len(gp_order)),gp_order);axs[1].set_xlabel('Increase in equal-date RMSE');axs[1].legend(frameon=False);panel(axs[1],1,'Grouped held-date importance');axs[1].grid(axis='x',alpha=.2)
title(fig,'Interpretable prediction dependence, not causal attribution','42-input split importance alongside correlated-family permutations on 68,288 fixed tuning targets; no final-test reuse');save(fig,'A13_all_42_feature_dependence')
# A14 final confirmatory: heatmap on all six prespecified comparators, every major primary task
m=read(R8,'final_reports_v1/metrics');export(m,'FINAL01_all_46030_metrics')
q=m.query("pool=='primary' and minimum_native==1 and weighting=='equal_date' and period=='all' and stratum=='all'")
models=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only'];names=['Frozen hybrid','CAMS','Residual RF','Direct RF +XY','Residual RF −XY','Spatial only']
tasks=[('masked','real'),('masked','calendar'),('masked','weather'),('masked','circle_10'),('masked','circle_50'),('masked','circle_100'),('masked','circle_200'),('masked','circle_400'),('fragment','actual_gap'),('fragment','station_mask_all'),('fragment','station_mask_observed'),('daily','all'),('daily','any_gap'),('daily','all_gap'),('daily','no_gap')]
q=q[q.candidate.isin(models)].copy();q['cohort']=q.kind+' · '+q.task;idx=[a+' · '+b for a,b in tasks]
fig,axs=plt.subplots(1,3,figsize=(16,8),layout='constrained')
for i,(metric,ttl) in enumerate([('rmse','RMSE'),('mae','MAE'),('bias','Bias')]):
 a=q.pivot(index='cohort',columns='candidate',values=metric).reindex(index=idx,columns=models)
 if metric=='bias':norm=TwoSlopeNorm(vmin=-np.abs(a).max().max(),vcenter=0,vmax=np.abs(a).max().max());cmap='RdBu_r'
 else:norm=Normalize(a.min().min(),a.max().max());cmap='viridis_r'
 im=heat(axs[i],a,names,cmap=cmap,norm=norm);axs[i].set_yticks(range(len(a)),[x.replace('_',' ') for x in a.index] if i==0 else ['']*len(a),fontsize=8)
 for r in range(a.shape[0]):
  for c in range(a.shape[1]):
   y=a.iloc[r,c]
   if np.isfinite(y):axs[i].text(c,r,f'{y:.3f}',ha='center',va='center',fontsize=7,color='white' if (im.norm(y)<.22 or im.norm(y)>.78) else 'black')
 fig.colorbar(im,ax=axs[i],label=ttl,shrink=.66);panel(axs[i],i,ttl+' across test tasks')
title(fig,'Independent confirmation — all registered final comparator models','Final 2022–2025 only; six comparators were frozen before final evaluation (other candidates belong to tuning)');save(fig,'A14_independent_final_all_task_metrics')
print('ATLAS BASE COMPLETE',flush=True)
