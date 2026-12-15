from pathlib import Path
import pandas as pd,numpy as np,joblib,json
R=Path('results/rebuild_2026_12_07/rf_refinement_v1')
O=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09/tables')
z=pd.read_parquet(R/'model_scores.parquet').query("pool=='primary'")
rows=[]
for r in z.itertuples():
 o=joblib.load(R/'models'/r.model_id/'bundle.joblib');m=o['metadata'];names=[m['input_feature_names'][j] for j in m['input_feature_indices']] if len(m['input_feature_names'])==42 else m['input_feature_names']
 a=o['model'].feature_importances_;assert len(names)==len(a)
 rows.extend(dict(model_id=r.model_id,architecture=r.architecture,sampling_arm=r.sampling_arm,feature=f,importance=v) for f,v in zip(names,a))
 print(r.model_id,len(a),flush=True)
d=pd.DataFrame(rows);assert d.model_id.nunique()==16
sel=d.query("architecture=='residual_derived_with_coordinates' and sampling_arm=='natural'").set_index('feature').importance
x=pd.read_csv('MAKALE/RESULTS_PACKAGE_2026-12-09/tables/feature_impurity_importance.csv').set_index('feature').mean_decrease_impurity
np.testing.assert_allclose(sel.reindex(x.index),x,atol=1e-12)
d.to_parquet(O/'RF09_all_16_primary_feature_importance.parquet',index=False)
print('Importance verified',len(d),flush=True)
