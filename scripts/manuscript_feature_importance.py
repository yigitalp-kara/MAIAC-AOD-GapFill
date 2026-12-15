"""Descriptive, deterministic feature diagnostic of frozen RF; no refit/selection."""
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
P=Path('MAKALE/RESULTS_PACKAGE_2026-12-09/tables')
root=Path('results/rebuild_2026_12_06/rf_stage_a_v1/matrices/primary')
plan=json.load(open('results/rebuild_2026_12_08/final_evaluation_v1/plan.json'))
f=plan['forest_models']['residual_own']
obj=joblib.load(Path(f['source_root'])/'models'/f['source_model_id']/'bundle.joblib')
model, meta=obj['model'],obj['metadata']; names=meta['input_feature_names']; model.n_jobs=4
assert names==plan['feature_names'] and meta['target_definition']=='residual'
trees=np.array([t.feature_importances_ for t in model.estimators_])
tab=pd.DataFrame({'feature':names,'mean_decrease_impurity':model.feature_importances_,'tree_sd':trees.std(0)})
tab.sort_values('mean_decrease_impurity',ascending=False).to_csv(P/'feature_impurity_importance.csv',index=False)
print('MDI done',flush=True)
d=pd.read_parquet(root/'evaluation_identity.parquet',columns=['date','matrix_row'])
rng=np.random.default_rng(428619)
idx=np.sort(np.concatenate([rng.choice(g.matrix_row.to_numpy(),min(len(g),64),replace=False) for _,g in d.groupby('date',sort=True)]))
ids=d.set_index('matrix_row').loc[idx,'date'].to_numpy(); del d
X=np.load(root/'eval_X.npy')[idx]; y=np.load(root/'eval_y.npy')[idx]
cams=X[:,names.index('cams_aod550')].copy()
print('rows',len(X),'dates',len(np.unique(ids)),'y range',np.nanmin(y),np.nanmax(y),flush=True)
# Matrix evaluation y is observed MAIAC, not residual.
assert np.isfinite(X).all() and np.isfinite(y).all() and y.min()>=0
date, inverse=np.unique(ids,return_inverse=True); n=np.bincount(inverse)
def day_mse(pred): return np.bincount(inverse,weights=(pred-y)**2)/n
def predict(x): return model.predict(x).astype('f8')+cams.astype('f8')
base=day_mse(predict(X)); print('base equal-date rmse',np.sqrt(base.mean()),flush=True)
groups={'Aerosol optical depth and composition':list(range(8))+list(range(25,31)),
'Aerosol mass and particle-size ratios':list(range(8,11))+[31,32],
'Wind and wind-derived fields':[11,12,16,24,33,34],
'Thermodynamics and cloud/precipitation':[13,14,15,17,19,35,36],
'Land surface and boundary layer':[18,20,21,22,23],
'Seasonal phase':[37,38],'Coordinates and land class':[39,40,41]}
assert sorted(sum(groups.values(),[]))==list(range(42))
rows=[]; perdate=[]
date_indices=[np.where(inverse==i)[0] for i in range(len(date))]
for mode in ['global','within_date']:
 for group,cols in groups.items():
  for repeat in range(3):
   perm=rng.permutation(len(X)) if mode=='global' else np.concatenate([rng.permutation(ix) for ix in date_indices])
   if mode=='within_date':
    mapping=np.empty(len(X),int); mapping[np.concatenate(date_indices)]=perm; perm=mapping
   a=X.copy(); a[:,cols]=X[perm][:,cols]
   v=day_mse(predict(a)); rmse=np.sqrt(v.mean())
   rows.append(dict(mode=mode,group=group,repeat=repeat,rows=len(X),dates=len(date),baseline_rmse=np.sqrt(base.mean()),permuted_rmse=rmse,delta_rmse=rmse-np.sqrt(base.mean()),features=';'.join(names[i] for i in cols)))
   perdate.append(pd.DataFrame({'date':date,'mode':mode,'group':group,'repeat':repeat,'baseline_mse':base,'permuted_mse':v}))
   print(mode,group,repeat,rmse,flush=True)
  pd.DataFrame(rows).to_csv(P/'feature_group_permutation_repeats.csv',index=False)
pd.concat(perdate).to_parquet(P/'feature_group_permutation_date_metrics.parquet',index=False)
df=pd.DataFrame(rows); df.groupby(['mode','group'],as_index=False).agg(delta_rmse_mean=('delta_rmse','mean'),delta_rmse_min=('delta_rmse','min'),delta_rmse_max=('delta_rmse','max'),baseline_rmse=('baseline_rmse','first'),rows=('rows','first'),dates=('dates','first')).to_csv(P/'feature_group_permutation_summary.csv',index=False)
print('COMPLETE',flush=True)
