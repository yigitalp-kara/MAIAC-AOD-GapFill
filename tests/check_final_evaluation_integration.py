"""One fixed eligible final day after verified calibration freeze. Implementation-only check."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'scripts'))
import run_final_evaluation as m
from src.revision.benchmark_masks import circle_distances,pack,count_bits,transplant
from run_final_preparation import admission
pr,fp,frozen,z,v=admission(False)
day='2022-01-15';src=m.PREP/'days'/day;req=m.req
out=m.R/'final_evaluation_integration_v1';out.mkdir(exist_ok=True)
conf=m.read(m.CFG);cp=m.read(m.R/'controlled_cost_v1/plan.json');registry={m.forest_id(x):x for x in cp['models']}
raw=m.AERONET/'AERONET_V3_L2_AOD_2022.parquet'
p={**conf,'calendar':pr['calendar'],'dates':[day],'forest_models':{k:registry[conf['comparators'][k]] for k in m.MODELS},'feature_names':cp['feature_names'],'recipe':frozen['selected_recipe'],'frozen_model_signature':frozen['signature'],'calibration_signature':z['signature'],'raw_sources':{'2022':{'path':str(raw),'sha256':m.sha256_file(raw)}}}
p['signature']=m.identity_hash(p)
if (out/'plan.json').exists():req(m.read(out/'plan.json')==p,'Integration plan changed')
else:m.atomic_json(out/'plan.json',p)
m.station_prep(out,p)
base=PROJECT/pr['calendar'];cal=pd.read_parquet(base/'donor_dates.parquet')
donor=cal[(cal.phase=='final_test')&(cal.target_date==day)&(cal['rank']==1)].donor_date.iloc[0]
with np.load(src/'daily_support.npz') as a,np.load(m.PREP/'days'/donor/'daily_support.npz') as b:
 real=transplant(pack(a['geometry_present']),pack(b['geometry_present']),pack(b['retrieval_present']))
cir=pd.read_parquet(base/'circle_recipes.parquet');r=cir[(cir.date==day)&(cir.radius_km==400)].sort_values('repeat').iloc[0]
circle=pack(circle_distances(m.LAT,m.LON,r.lat,r.lon)<=400)
maskroot=out/'mask_integration';d=maskroot/'days'/day;d.mkdir(parents=True,exist_ok=True)
ids=['calendar_1','circle_'+str(int(r['repeat']))+'_400'];packed=np.stack([real,circle])
with np.load(base/'spatial_masks.npz') as a:allowed=~a['primary_excluded'].ravel()
with np.load(src/'fragment_support.npz') as a:observed=a['observed']
n=[int(count_bits(observed&k&pack(allowed))) for k in packed]
np.savez_compressed(d/'masks.npz',case_ids=np.array(ids),masks=packed)
pd.DataFrame(dict(case_id=ids,arm=['calendar','circle'],radius_km=[np.nan,400.],withheld_primary_fragment_rows=n)).to_parquet(d/'cases.parquet',index=False)
m.atomic_json(d/'manifest.json',{'output_sha256':{x.name:m.sha256_file(x) for x in [d/'masks.npz',d/'cases.parquet']}})
m.atomic_json(maskroot/'summary.json',{'day_manifest_sha256':{day:m.sha256_file(d/'manifest.json')}})
m.MASK=maskroot
(out/'days').mkdir(exist_ok=True);m.init(str(out),p)
try:
 a=m.day_worker(day)
 print('Full fixed final implementation check passed:',{k:a[k] for k in ['masked_rows','ground_fragment_rows','ground_daily_rows','checks','seconds']},flush=True)
 b=pd.read_parquet(out/'days'/day/'masked.parquet');req(set(b.pool)=={'primary','outer_core'},'No outer integration membership')
 g=pd.read_parquet(out/'days'/day/'ground_fragments.parquet');req(g.primary.any() and g.held_station.any() and g.outer_core.any(),'Missing reserved station cohort')
 m.atomic_json(out/'integration_audit.json',{'state':'passed','date':day,'cases':ids,'registered_frozen_signature':frozen['signature'],'calibration_signature':z['signature'],'code_sha256':m.sha256_file(PROJECT/'scripts/run_final_evaluation.py'),'output_manifest_sha256':m.sha256_file(out/'days'/day/'manifest.json'),'checks':a['checks'],'no_selection_or_interval_refit':True})
finally:m.STATE['reader'].close()
