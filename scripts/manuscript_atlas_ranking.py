from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');T=P/'tables'
d=pd.read_parquet(T/'ALL12_candidate_explicit_rankings.parquet');ids={k:f'C{i+1:03d}' for i,k in enumerate(sorted(d.candidate_id))};d['atlas_id']=d.candidate_id.map(ids)
sel='fusion::residual_derived_with_coordinates__natural__fusion_L20_a1_t1.25_d0.1';s=d[d.candidate_id.eq(sel)].iloc[0]
colors={'CAMS baseline':'#df902c','RF only':'#284a7a','Background duplicates':'#8b9db1','Gate only':'#9b71af','RF + fusion':'#168b96','Gate + fusion':'#659552','Spatial only':'#a65b3f'}
def name(k):
 if k in ('cams','cams_development_bias'):return k.replace('_',' ')
 x=k.replace('residual_derived_with_coordinates','R der +XY').replace('residual_derived_without_coordinates','R der −XY').replace('residual_raw_with_coordinates','R raw +XY').replace('residual_raw_without_coordinates','R raw −XY').replace('direct_derived_with_coordinates','D der +XY').replace('direct_derived_without_coordinates','D der −XY').replace('direct_raw_with_coordinates','D raw +XY').replace('direct_raw_without_coordinates','D raw −XY')
 x=x.removeprefix('fusion::').removeprefix('rf::').replace('__natural','').replace('::natural',' · N').replace('::enriched_ipw',' · IPW').replace('__gate_fusion_',' · GF ').replace('__spatial_only_',' · S ').replace('__fusion_',' · F ').replace('__background',' · bg').replace('__gate_',' · G ').replace('_',' ')
 return x
d['short_label']=d.candidate_id.map(name)
cols=[('masked_rmse','Transferred-mask RMSE'),('aeronet_actual_gap_rmse','Actual-gap AERONET RMSE'),('daily_any_gap_rmse','Daily any-gap AERONET RMSE'),('aeronet_low_aod_rmse','Low-AOD AERONET RMSE'),('event_window_rmse','Physical-event RMSE'),('station_mask_rmse','Station-mask RMSE')]
fig,axs=plt.subplots(2,3,figsize=(19,12),layout='constrained')
for ax,(metric,title),i in zip(axs.flat,cols,range(6)):
 x=d.nsmallest(10,metric).copy()
 if sel not in x.candidate_id.to_list():x=pd.concat([x,d[d.candidate_id.eq(sel)]],ignore_index=True)
 x=x.sort_values(metric);ys=np.arange(len(x));colorset=[('#cf3f35' if k==sel else colors[f]) for k,f in zip(x.candidate_id,x.family)]
 for y,row,col in zip(ys,x.itertuples(),colorset):
  v=getattr(row,metric);ax.scatter(v,y,marker='*' if row.candidate_id==sel else 'o',s=95 if row.candidate_id==sel else 26,c=col,zorder=4);ax.text(v,y-.21,f'{v:.4f}',fontsize=7,ha='center',color=col)
 ax.set_yticks(ys,[f'{r.atlas_id} · {r.short_label}' for r in x.itertuples()],fontsize=7);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_xlabel('RMSE');ax.set_title(f'{chr(97+i)}) {title}\nFrozen recipe rank {int(s["rank_"+metric])}/920',loc='left',fontweight='bold',color='#183147')
 lo=x[metric].min();hi=x[metric].max();pad=max((hi-lo)*.15,.00007);ax.set_xlim(lo-pad,hi+pad)
fig.suptitle('Different benchmark objectives favour different candidates\nTen best tuning recipes for each metric plus the frozen recipe (red star); every candidate is documented in the full ranking table.',x=.015,ha='left',fontsize=16,fontweight='bold',color='#183147')
for ext in ['pdf','png']:fig.savefig(P/'figures'/f'A21_model_leaderboards_by_scientific_objective.{ext}',dpi=280,bbox_inches='tight',facecolor='white')
d.to_csv(T/'ALL12_candidate_explicit_rankings.csv',index=False,float_format='%.9g');d.to_parquet(T/'ALL12_candidate_explicit_rankings.parquet',index=False)
d[['atlas_id','candidate_id','short_label','family']].sort_values('atlas_id').to_csv(T/'ALL14_candidate_visual_label_dictionary.csv',index=False)
print('A21 complete')
