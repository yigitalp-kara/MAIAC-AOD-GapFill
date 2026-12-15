"""Integration on immutable tuning evidence, not a new case selection or final test."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_calibration_evaluation as m
day='2018-07-02';r=ROOT/'results/rebuild_2026_12_06';froot=ROOT/'results/rebuild_2026_12_07'
geo=r/'tuning_preparation_v1/days'/day;mask=r/'benchmark_masks_tuning_v1/days'/day
source=pd.read_parquet(geo/'targets.parquet').sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
with np.load(geo/'fragment_support.npz') as z:frag={k:z[k] for k in z.files}
with np.load(mask/'masks.npz') as z:packed=z['masks'];case_ids=z['case_ids'].tolist()
with np.load(ROOT/'results/rebuild_2026_12_05/full_record_design_v2/spatial_masks.npz') as z:allowed=~z['primary_excluded'].ravel()
cases=pd.read_parquet(mask/'cases.parquet').set_index('case_id')
sample,pop=m.sample_rows(source,packed,case_ids,cases,allowed,frag,day)
prev=pd.read_parquet(r/'tuning_target_samples_v1/days'/day/'memberships.parquet')
prev=prev[(prev.pool=='primary')&(prev.sample_rank<=256)][['case_id','minimum_native','target_id','sample_rank']]
pd.testing.assert_frame_equal(sample.reset_index(drop=True),prev.reset_index(drop=True),check_dtype=False)
print('All registered n1 and n5 primary sample memberships identical',len(sample),flush=True)
f=pd.read_parquet(r/'tuning_features_v1/days'/day/'features.parquet')
frozen=json.load(open(ROOT/'results/rebuild_2026_12_08/frozen_model_v1/frozen_model.json'));cp=json.load(open(ROOT/'results/rebuild_2026_12_08/controlled_cost_v1/plan.json'))
model,meta,_=m.model_loader(frozen['forest_identity'])
inn=pd.read_parquet(froot/'fusion_innovations_v1/days'/day/'innovations.parquet')
orig=pd.read_parquet(geo/'targets.parquet');orig['cams_aod550']=inn.cams_aod550
source=orig.sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
recipe=frozen['selected_recipe'];tokens=frag['tokens'].tolist()
reduced=m.temporal_reductions(source,tokens,30,1)
metrics=pd.read_parquet(froot/'fusion_tuning_v2/days'/day/'primary_case_metrics.parquet')
metrics=metrics[metrics.model=='primary__'+recipe['recipe']]
checks=[]
for case in ['calendar_1','weather_1','circle_1_50']:
 if case not in cases.index:continue
 a=sample[(sample.minimum_native==1)&sample.case_id.eq(case)].merge(f,on='target_id',validate='one_to_one')
 if not len(a):
  print('Empty case retained',case,flush=True);continue
 a['background']=m.fore(a,cp,model,meta)
 pred=[];y=[]
 for token,q in a.groupby('orbit_token'):
  px,d,w=m.support_prediction(q,source,token,tokens,packed[case_ids.index(case)],allowed,1,recipe,q.background.to_numpy('f8'),reduced)
  pred.extend(px);y.extend(q.maiac_aod)
 if len(pred):
  N=pop.loc[(pop.minimum_native==1)&(pop.case_id==case),'N'].iloc[0]
  orig_m=metrics[metrics.case_id==case].iloc[0];sse=np.sum((np.asarray(pred)-np.asarray(y))**2)*N/len(pred)
  np.testing.assert_allclose(sse,orig_m.weighted_sse,rtol=1e-9,atol=1e-9)
  checks.append({'case':case,'sse':sse,'tuning_sse':float(orig_m.weighted_sse),'absolute_difference':abs(sse-orig_m.weighted_sse)})
  print('Fixed recipe SSE parity',case,sse,flush=True)
assert len(checks)>=2
# Synthetic stratification, fallback and interval nesting.
d=pd.DataFrame({'date':np.repeat(pd.date_range('2020-01-15',periods=40).strftime('%Y-%m-%d'),10),
 'site':['a']*400,'prediction':np.repeat(.1,400),'aeronet_aod550':np.linspace(.0,.3,400),'nearest_km':np.repeat([5.,15.,np.inf,30.],100)})
rules=json.load(open(ROOT/'config/postfreeze_validation_protocol_v1.json'))
t=m.interval_tables(d,'fragment_ground',rules);assert len(t)==50 and (t.fallback!='uncalibrated').all()
assert t[(t.aod_bin==0)&(t.support_bin==0)].fallback.eq('prediction_only').all()
assert t[(t.aod_bin==4)&(t.support_bin==4)].fallback.eq('global').all()
for _,b in t.groupby(['aod_bin','support_bin']):assert b.half_width.iloc[1]>=b.half_width.iloc[0]
print('Hierarchy and fallback synthetic tests passed',flush=True)
out=ROOT/'results/rebuild_2026_12_08/calibration_evaluation_integration_v1'
(out/'tuning_recipe_integration.json').write_text(json.dumps({'state':'passed','tuning_date':day,'matching_sample_memberships':len(sample),'score_checks':checks,'interval_synthetic_checks':True,'model_changed':False,'final_values_opened':False},indent=2))
