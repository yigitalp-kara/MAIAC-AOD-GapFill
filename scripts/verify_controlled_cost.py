#!/usr/bin/env python3
"""Independent scope, timing aggregation, prediction parity and immutable-resume audit."""
import argparse,json,sys,time,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from src.revision.fusion_family import KERNELS
from src.revision.fusion_evaluation import recipe_prediction
from src.revision.aeronet_fragment_scores import forest_id
from scripts.run_controlled_cost import read,require,check,task_checked

def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--wait',action='store_true');args=a.parse_args();root=args.out_dir.resolve();deadline=time.monotonic()+86400
    while True:
        if (root/'status.json').exists():
            status=read(root/'status.json');require(status['state']!='failed','Cost run failed')
            if status['state']=='complete_and_audited':break
        require(args.wait and time.monotonic()<deadline,'Measurement not complete');time.sleep(15)
    p=read(root/'plan.json');check(p);s=read(root/'summary.json');a=read(root/'completion_audit.json');require(s['state']=='complete' and a['state']=='passed','Cost audit absent')
    for n,h in a['output_sha256'].items():require(sha256_file(root/n)==h,'Measured output changed')
    records=[];peaks={}
    for t in p['tasks']:
        q=task_checked(root/'tasks'/t['id'],p,t);records.extend(q['rows']);peaks[t['id']]=q['process_peak_rss_bytes']
    require(len(records)==s['measurements'],'Timing total differs');timing=pd.DataFrame(records);published=pd.read_parquet(root/'measured_components.parquet');
    for n in ['task','date','kind','method','median_wall_seconds','median_cpu_seconds','process_peak_rss_bytes']:np.testing.assert_array_equal(timing[n],published[n])
    measure=timing.set_index(['task','date','method']);cost=pd.read_parquet(root/'candidate_component_costs.parquet');direct=pd.read_parquet(root/'direct_comparator_costs.parquet');summary=pd.read_parquet(root/'candidate_cost_summary.parquet');require(len(cost)==5520 and len(direct)==30 and not cost.duplicated(['date','minimum_native','candidate_id']).any(),'Cost scope differs')
    recipes={'fusion::'+r['recipe']:r for r in p['recipes']};rf={forest_id(m):m['result_id'] for m in p['models']};values_checked=predictions_checked=direct_checks=0
    for case in p['cases']:
        day=case['date'];cf=PROJECT/p['case_root']/'cases'/day;require(sha256_file(cf/'manifest.json')==p['case_manifest_sha256'][day],'Case changed');X=np.load(cf/'X.npy');cams=X[:,p['feature_names'].index('cams_aod550')].astype(float)
        for n in [1,5]:
            q=cost[cost.date.eq(day)&cost.minimum_native.eq(n)].set_index('candidate_id');require(set(q.index)==set(recipes)|set(rf)|{'cams','cams_development_bias'},'Incomplete cost catalogue')
            bg={};sd={};ms=[]
            for base,mid in p['model_lookup'].items():bg[base]=np.load(root/'tasks'/p['rf_tasks'][mid]/(day+'.npy'));sd[base]=np.load(root/'tasks'/p['dispersion_tasks'][mid]/(day+'.npy'))
            for L,aspect in KERNELS:
                t=p['kernel_tasks'][f'{n}_{L}_{aspect}'];
                with np.load(root/'tasks'/t/(day+'.npz')) as z:ms.append({k:z[k] for k in z.files})
            moments={k:np.stack([m[k] for m in ms]) for k in ms[0]}
            for id,row in q.iterrows():
                if id in rf:parts=[(p['rf_tasks'][rf[id]],rf[id])];kind='direct_isolated_RF'
                elif id in ('cams','cams_development_bias'):parts=[('baseline',id)];kind='direct_isolated_baseline'
                else:
                    kind='component_sum_not_direct';r=recipes[id];parts=[('blend_n'+str(n),id)]
                    if r['base'] is None:parts.append(('baseline','cams'))
                    else:
                        m=p['model_lookup'][r['base']];parts.append((p['rf_tasks'][m],m));
                        if r['gate'] is not None:parts.append((p['dispersion_tasks'][m],m))
                    if r['kernel'] is not None:parts.append((p['kernel_tasks'][f"{n}_{r['L']}_{r['aspect']}"],f"kernel_L{r['L']}_a{r['aspect']}"))
                    pred=recipe_prediction(r,bg,sd,cams,moments)[0];stored=measure.loc[('blend_n'+str(n),day,id)].prediction_sha256;require(hashlib.sha256(pred.tobytes()).hexdigest()==stored,'Cached blend prediction changed');predictions_checked+=len(pred)
                    if r['recipe'] in p['direct_ids']:
                        task=f"direct_n{n}_{p['direct_ids'].index(r['recipe'])}";actual=np.load(root/'tasks'/task/(day+'.npy'));mm=ms[r['kernel']];b=cams.copy() if r['base'] is None else bg[r['base']].copy();
                        if r['gate'] is not None:b=np.where(sd[r['base']]<r['gate'],b,cams)
                        z=np.clip((mm['nearest_km']-r['L'])/(r['L']*(r['taper_end']-1)),0,1);weight=np.clip((1-np.exp(-mm['density']/r['density_constant']))*(1-3*z*z+2*z*z*z),0,1);alt=mm['observation'] if r['branch']=='spatial_only' else cams+mm['innovation'];expected=(1-weight)*b+weight*alt;np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-13);direct_checks+=len(actual)
                        dr=direct[direct.date.eq(day)&direct.minimum_native.eq(n)&direct.candidate_id.eq(id)];require(len(dr)==1,'Direct comparator missing');dr=dr.iloc[0];actual_t=measure.loc[(task,day,id)];require(dr.direct_process_peak_rss_bytes==peaks[task] and dr.direct_wall_seconds==actual_t.median_wall_seconds and dr.direct_cpu_seconds==actual_t.median_cpu_seconds,'Direct measurement differs')
                expected_wall=sum(float(measure.loc[(t,day,k)].median_wall_seconds) for t,k in parts);expected_cpu=sum(float(measure.loc[(t,day,k)].median_cpu_seconds) for t,k in parts);np.testing.assert_allclose([row.estimated_seconds,row.estimated_cpu_seconds],[expected_wall,expected_cpu],rtol=1e-13,atol=1e-15);require(row.measurement_type==kind and row.max_standalone_component_peak_bytes==max(peaks[t] for t,k in parts) and set(row.components)=={t for t,k in parts} and row.query_rows==len(X),'Cost attribution differs');values_checked+=1
    for r in summary.itertuples():
        q=cost[cost.minimum_native.eq(r.minimum_native)&cost.candidate_id.eq(r.candidate_id)&cost.measurement_type.eq(r.measurement_type)];require(len(q)==r.cases==3,'Case summary coverage');np.testing.assert_allclose(q.estimated_seconds.mean(),r.mean_case_seconds,rtol=1e-13,atol=1e-15);require(q.max_standalone_component_peak_bytes.max()==r.max_component_process_peak_rss_bytes,'Component peak summary differs')
    files=[x for x in root.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json'] and 'quarantine' not in x.parts];before={str(x.relative_to(root)):sha256_file(x) for x in files};subprocess.run([sys.executable,str(PROJECT/'scripts/run_controlled_cost.py'),'--out-dir',str(root)],cwd=PROJECT,check=True,capture_output=True);require(before=={str(x.relative_to(root)):sha256_file(x) for x in files},'Resume changed timing results');check(p)
    proof=dict(state='passed',signature=p['signature'],verifier_sha256=sha256_file(Path(__file__)),candidate_case_cost_rows_checked=values_checked,blend_prediction_values_checked=predictions_checked,direct_prediction_values_checked=direct_checks,unchanged_resume_files=len(files),checks={k:True for k in ['all_frozen_cost_identities','complete_repeat_measurements','direct_and_component_estimate_distinct','component_sums_and_peak_labels','direct_full_prediction_parity','completed_resume_unchanged']},production_model_selected=False,scientific_closure=False,verified_utc=now());atomic_json(root/'independent_verification.json',proof);print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
