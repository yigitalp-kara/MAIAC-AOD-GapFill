from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('MAKALE/RESULTS_PACKAGE_2026-12-09')
x=pd.read_csv(P/'tables/feature_group_permutation_summary.csv')
order=x.query("mode=='global'").sort_values('delta_rmse_mean').group.tolist()
fig,ax=plt.subplots(figsize=(9.7,4.3),layout='constrained')
for mode,offset,color,label in [('global',-.16,'#116D9A','Across dates'),('within_date',.16,'#D08132','Within date')]:
 z=x[x['mode'].eq(mode)].set_index('group').loc[order];v=z.delta_rmse_mean.to_numpy()
 ax.barh(np.arange(len(order))+offset,v,height=.29,color=color,label=label)
 ax.errorbar(v,np.arange(len(order))+offset,xerr=[v-z.delta_rmse_min,z.delta_rmse_max-v],fmt='none',ecolor='#333333',capsize=2,lw=.7)
ax.set_yticks(range(len(order)),order);ax.axvline(0,color='.5',lw=.8);ax.set_xlabel('Increase in equal-date RMSE (AOD units)');ax.set_title('Grouped permutation of the frozen residual RF',loc='left',fontweight='bold');ax.legend(frameon=False,loc='lower right');ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
fig.savefig(P/'figures/F15_grouped_permutation_importance.png',dpi=300,bbox_inches='tight');fig.savefig(P/'figures/F15_grouped_permutation_importance.pdf',bbox_inches='tight')
