from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
P=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');T=P/'tables';S=Path('MAKALE/RESULTS_PACKAGE_2026-12-09/tables')
x=pd.read_parquet(T/'RF09_all_16_primary_feature_importance.parquet')
u=pd.read_csv(S/'feature_group_permutation_repeats.csv').drop_duplicates('group');feature_groups={f:g for f,g in zip(u.features,u.group) for f in f.split(';')};x['group']=x.feature.map(feature_groups)
assert x.group.notna().all()
order=sorted(x.model_id.unique(),key=lambda k:('direct' not in k,'derived' not in k,'without_coordinates' in k,'enriched' in k,k))
features=pd.read_csv(S/'feature_impurity_importance.csv').feature.to_list()
a=x.pivot(index='model_id',columns='feature',values='importance').reindex(index=order,columns=features)*100
labels=[k.replace('primary__','').replace('direct','D').replace('residual','R').replace('_with_coordinates',' +XY').replace('_without_coordinates',' −XY').replace('__natural',' · N').replace('__enriched_ipw',' · IPW').replace('_derived',' derived').replace('_raw',' raw') for k in order]
groups=x.groupby(['model_id','group']).importance.sum().unstack().reindex(order)*100
fig,axs=plt.subplots(2,1,figsize=(17,11),gridspec_kw={'height_ratios':[3,1.8]},layout='constrained')
cm=plt.get_cmap('magma').copy();cm.set_bad('#dce0e3')
im=axs[0].imshow(a,cmap=cm,aspect='auto',vmin=0,vmax=max(15,np.nanpercentile(a,99)));axs[0].set_xticks(range(len(features)),features,rotation=60,ha='right',fontsize=8);axs[0].set_yticks(range(len(labels)),labels,fontsize=8);fig.colorbar(im,ax=axs[0],label='Mean decrease in impurity (% of total)',shrink=.85);axs[0].set_title('a) All 16 refined primary RF candidates × 42 possible inputs',loc='left',fontweight='bold')
c=['#168b96','#284a7a','#df902c','#659552','#a65b3f','#9b71af','#8b9db1'];bottom=np.zeros(len(groups))
for j,g in enumerate(groups.columns):
 v=groups[g].fillna(0);axs[1].bar(range(len(groups)),v,bottom=bottom,color=c[j],label=g,width=.8);bottom+=v.to_numpy()
axs[1].set_xticks(range(len(labels)),labels,rotation=55,ha='right',fontsize=8);axs[1].set_ylabel('Grouped impurity importance (%)');axs[1].set_ylim(0,100);axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.53),ncol=3,frameon=False,fontsize=8);axs[1].set_title('b) Predictor-family composition by architecture and sampling arm',loc='left',fontweight='bold')
fig.suptitle('How predictor dependence changes across the complete refined RF factorial\nGray = input excluded by architecture. N = natural; IPW = importance-weighted enriched sampling. Descriptive split importance, not causal relevance.',ha='left',x=.015,fontsize=15,fontweight='bold',color='#183147')
for ext in ['pdf','png']:fig.savefig(P/'figures'/f'A20_all_16_RF_feature_importance_matrix.{ext}',dpi=280,bbox_inches='tight',facecolor='white')
groups.reset_index().to_csv(T/'RF09_grouped_feature_importance_matrix.csv',index=False);print('A20 complete')
