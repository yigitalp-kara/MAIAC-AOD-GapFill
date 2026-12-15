#!/usr/bin/env python3
"""Controlled isolated timing of the frozen primary production candidate family."""
import argparse,fcntl,json,os,sys,subprocess,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.fusion_family import KERNELS
from src.revision.aeronet_fragment_scores import forest_id
from scripts.prepare_controlled_cost_cases import read,require,check as check_cases
from src.revision.fusion_evaluation import recipe_prediction

def make_plan(case_root):
    root=case_root.resolve();p=read(root/'plan.json');a=read(root/'completion_audit.json');s=read(root/'summary.json');require(s['state']=='complete' and a['state']=='passed' and all(a['checks'].values()) and s['signature']==p['signature']==a['signature'],'Prepared cases required');check_cases(p)
    for f,h in a['output_sha256'].items():require(sha256_file(root/f)==h,'Case output changed')
    case_hashes={};paths=[Path(__file__),PROJECT/'scripts/controlled_cost_worker.py',root/'plan.json',root/'summary.json',root/'completion_audit.json']
    for c in p['cases']:
        f=root/'cases'/c['date'];m=read(f/'manifest.json');case_hashes[c['date']]=sha256_file(f/'manifest.json');paths.append(f/'manifest.json')
        for k,h in m['output_sha256'].items():require(sha256_file(f/k)==h,'Case data changed');paths.append(f/k)
    tasks=[dict(id='baseline',kind='baseline')];rf_tasks={};dispersion={};kernel={};model_lookup={}
    for i,m in enumerate(p['models']):
        k='rf_'+str(i).zfill(2);tasks.append(dict(id=k,kind='rf',model_id=m['result_id']));rf_tasks[m['result_id']]=k
        if m['save_tree_dispersion']:model_lookup[m['architecture']+'__'+m['sampling_arm']]=m['result_id']
    for i,m in enumerate([m for m in p['models'] if m['save_tree_dispersion']]):
        k='dispersion_'+str(i);tasks.append(dict(id=k,kind='dispersion',model_id=m['result_id']));dispersion[m['result_id']]=k
    for n in [1,5]:
        for L,a in KERNELS:
            k=f'kernel_n{n}_L{L}_a{a}';tasks.append(dict(id=k,kind='kernel',minimum_native=n,L=L,aspect=a));kernel[f'{n}_{L}_{a}']=k
    for n in [1,5]:tasks.append(dict(id='blend_n'+str(n),kind='blend',minimum_native=n))
    direct_ids=['CAMS__spatial_only_L20_a1_t1.75_d1','residual_derived_with_coordinates__natural__fusion_L40_a1_t1.75_d0.35','residual_derived_with_coordinates__natural__gate_fusion_g0.45_L40_a1_t1.75_d0.35','residual_derived_with_coordinates__natural__fusion_L40_a2_t1.75_d0.35','residual_derived_without_coordinates__natural__fusion_L40_a1_t1.75_d0.35']
    recipes={r['recipe']:r for r in p['recipes']}
    for n in [1,5]:
        for i,r in enumerate(direct_ids):tasks.append(dict(id=f'direct_n{n}_{i}',kind='direct',recipe=r,minimum_native=n,model_id=model_lookup.get(recipes[r]['base'])))
    allowed=sorted(os.sched_getaffinity(0));cpu=4 if 4 in allowed else allowed[0];
    # Record the observed machine condition, not a claim of exclusive system access.
    host={'hostname':os.uname().nodename,'cpu_affinity_available':allowed,'cpu':cpu,'load_average_at_registration':list(os.getloadavg()),'cpu_model':next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None)}
    plan=dict(version='controlled_cost_measurements_v1',case_root=str(root.relative_to(PROJECT)),case_signature=p['signature'],cases=p['cases'],case_manifest_sha256=case_hashes,models=p['models'],recipes=p['recipes'],feature_names=p['feature_names'],development_bias=p['development_bias'],cpu=cpu,host=host,threads=1,repetitions=p['repetitions'],warmups=p['warmups'],tasks=tasks,rf_tasks=rf_tasks,dispersion_tasks=dispersion,kernel_tasks=kernel,direct_ids=direct_ids,model_lookup=model_lookup,source_sha256={**p['source_sha256'],**{str(f.resolve()):sha256_file(f) for f in paths}},registered_utc=now(),production_model_selected=False,scientific_closure=False)
    plan['signature']=identity_hash(plan);return plan

def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Source/code changed '+f)

def task_checked(folder,p,task):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'] and m['task']==task['id'],'Task identity differs')
    for f,h in m['output_sha256'].items():require(sha256_file(folder/f)==h,'Task output changed '+f)
    t=read(folder/'timings.json');require(t['task']==task and t['cpu']==p['cpu'],'Measurement task differs')
    for r in t['rows']:
        require(len(r['wall_seconds'])==len(r['cpu_seconds'])==p['repetitions'] and np.isfinite(r['wall_seconds']).all() and np.isfinite(r['cpu_seconds']).all() and min(r['wall_seconds'])>0 and min(r['cpu_seconds'])>=0,'Invalid measured times')
        require(r['median_wall_seconds']==np.median(r['wall_seconds']) and r['median_cpu_seconds']==np.median(r['cpu_seconds']) and r['process_peak_rss_bytes']>=r['input_ready_rss_bytes'],'Median or memory differs')
    return t

def summarize(p,out):
    records=[];peak={}
    for task in p['tasks']:
        t=task_checked(out/'tasks'/task['id'],p,task);records+=t['rows'];peak[task['id']]=t['process_peak_rss_bytes']
    frame=pd.DataFrame(records);frame.to_parquet(out/'measured_components.parquet',index=False);lookup=frame.set_index(['task','date','method']);require(not lookup.index.has_duplicates,'Duplicate cost measurement');rows=[];direct_rows=[]
    for case in p['cases']:
        date=case['date'];model_map={m['result_id']:m for m in p['models']};casef=PROJECT/p['case_root']/'cases'/date;q=pd.read_parquet(casef/'queries.parquet');cams=np.load(casef/'X.npy')[:,p['feature_names'].index('cams_aod550')].astype(float)
        for n in [1,5]:
            for model in p['models']:
                t=p['rf_tasks'][model['result_id']];r=lookup.loc[(t,date,model['result_id'])];rows.append(dict(date=date,minimum_native=n,candidate_id=forest_id(model),measurement_type='direct_isolated_RF',query_rows=len(q),estimated_seconds=float(r.median_wall_seconds),estimated_cpu_seconds=float(r.median_cpu_seconds),max_standalone_component_peak_bytes=peak[t],components=[t]))
            for method in ['cams','cams_development_bias']:
                r=lookup.loc[('baseline',date,method)];rows.append(dict(date=date,minimum_native=n,candidate_id=method,measurement_type='direct_isolated_baseline',query_rows=len(q),estimated_seconds=float(r.median_wall_seconds),estimated_cpu_seconds=float(r.median_cpu_seconds),max_standalone_component_peak_bytes=peak['baseline'],components=['baseline']))
            for recipe in p['recipes']:
                k='fusion::'+recipe['recipe'];parts=[('blend_n'+str(n),k)]
                if recipe['base'] is not None:
                    mid=p['model_lookup'][recipe['base']];parts.insert(0,(p['rf_tasks'][mid],mid))
                    if recipe['gate'] is not None:parts.append((p['dispersion_tasks'][mid],mid))
                else:parts.insert(0,('baseline','cams'))
                if recipe['kernel'] is not None:parts.append((p['kernel_tasks'][f"{n}_{recipe['L']}_{recipe['aspect']}"],f"kernel_L{recipe['L']}_a{recipe['aspect']}"))
                vals=[lookup.loc[(a,date,b)] for a,b in parts];rows.append(dict(date=date,minimum_native=n,candidate_id=k,measurement_type='component_sum_not_direct',query_rows=len(q),estimated_seconds=sum(float(r.median_wall_seconds) for r in vals),estimated_cpu_seconds=sum(float(r.median_cpu_seconds) for r in vals),max_standalone_component_peak_bytes=max(peak[a] for a,b in parts),components=[a for a,b in parts]))
                if recipe['recipe'] in p['direct_ids']:
                    task=f"direct_n{n}_{p['direct_ids'].index(recipe['recipe'])}";actual=lookup.loc[(task,date,k)];direct_rows.append(dict(date=date,minimum_native=n,candidate_id=k,direct_wall_seconds=float(actual.median_wall_seconds),direct_cpu_seconds=float(actual.median_cpu_seconds),direct_process_peak_rss_bytes=peak[task],component_sum_seconds=rows[-1]['estimated_seconds'],query_rows=len(q),measurement_type='direct_full_candidate'))
                    # Direct full prediction must equal the cached independently timed components.
                    b={};sd={};moment={}
                    if recipe['base'] is not None:
                        mid=p['model_lookup'][recipe['base']];b[recipe['base']]=np.load(out/'tasks'/p['rf_tasks'][mid]/(date+'.npy'))
                        if recipe['gate'] is not None:sd[recipe['base']]=np.load(out/'tasks'/p['dispersion_tasks'][mid]/(date+'.npy'))
                    t=p['kernel_tasks'][f"{n}_{recipe['L']}_{recipe['aspect']}"]
                    with np.load(out/'tasks'/t/(date+'.npz')) as z:
                        for field in z.files:v=z[field];moment[field]=np.zeros((12,len(v)),dtype=v.dtype);moment[field][recipe['kernel']]=v
                    expected=recipe_prediction(recipe,b,sd,cams,moment)[0];np.testing.assert_allclose(np.load(out/'tasks'/task/(date+'.npy')),expected,rtol=2e-12,atol=2e-13)
    costs=pd.DataFrame(rows);direct=pd.DataFrame(direct_rows);require(len(costs)==3*2*920 and not costs.duplicated(['date','minimum_native','candidate_id']).any() and len(direct)==30,'Cost catalogue differs');costs.to_parquet(out/'candidate_component_costs.parquet',index=False);direct.to_parquet(out/'direct_comparator_costs.parquet',index=False)
    summary=costs.groupby(['minimum_native','candidate_id','measurement_type'],sort=True).agg(mean_case_seconds=('estimated_seconds','mean'),max_component_process_peak_rss_bytes=('max_standalone_component_peak_bytes','max'),cases=('date','nunique')).reset_index();summary.to_parquet(out/'candidate_cost_summary.parquet',index=False)
    return len(records),len(costs),len(direct)

def main():
    a=argparse.ArgumentParser();a.add_argument('--case-root',type=Path,default=PROJECT/'results/rebuild_2026_12_08/controlled_cost_cases_v1');a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');check(p)
        else:require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty unregistered output');p=make_plan(args.case_root);atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Completed cost changed')
            for task in p['tasks']:task_checked(out/'tasks'/task['id'],p,task)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        (out/'tasks').mkdir(exist_ok=True);status=dict(state='running',tasks_total=len(p['tasks']),tasks_completed=0,cpu=p['cpu'],threads=1,started_utc=now());atomic_json(out/'status.json',status)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        try:
            for i,task in enumerate(p['tasks']):
                folder=out/'tasks'/task['id'];tmp=folder.with_name('.'+task['id']+'.partial')
                if folder.exists():task_checked(folder,p,task)
                else:
                    if tmp.exists():q=out/'quarantine';q.mkdir(exist_ok=True);os.replace(tmp,q/(task['id']+'_'+str(time.time_ns())))
                    status.update(active_task=task['id'],active_kind=task['kind'],updated_utc=now());atomic_json(out/'status.json',status)
                    subprocess.run([sys.executable,str(PROJECT/'scripts/controlled_cost_worker.py'),'--plan',str(out/'plan.json'),'--task',task['id'],'--out-dir',str(tmp)],cwd=PROJECT,env=env,check=True);task_checked(tmp,p,task);os.replace(tmp,folder)
                status.update(tasks_completed=i+1,updated_utc=now());atomic_json(out/'status.json',status);print('TASK',i+1,len(p['tasks']),task['id'],flush=True)
            status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status);measurements,costs,direct=summarize(p,out);check(p)
            s=dict(state='complete',signature=p['signature'],tasks=len(p['tasks']),measurements=measurements,candidate_case_rows=costs,direct_comparator_case_rows=direct,dates=3,repetitions=3,cpu=p['cpu'],component_estimates_are_not_direct=True,production_model_selected=False,scientific_closure=False,completed_utc=now());atomic_json(out/'summary.json',s)
            files=['summary.json','measured_components.parquet','candidate_component_costs.parquet','candidate_cost_summary.parquet','direct_comparator_costs.parquet'];atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],checks={k:True for k in ['complete_fixed_candidate_costs','identical_cases_and_cpu','repeat_prediction_parity','separate_direct_and_sum_labels','direct_vs_component_prediction_parity','no_selection']},output_sha256={n:sha256_file(out/n) for n in files}));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps(s),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
