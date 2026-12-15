#!/usr/bin/env python3
"""One isolated timed component or direct comparator on identical dense cases."""
import argparse,json,sys,os,time,resource,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.rf_stage_b import predict_factorial
from src.revision.fusion_gate_inputs import dispersion_chunks
from src.revision.fusion_numerics import support_rows,collapse_support,kernel_moments,support_weight,blend
from src.revision.fusion_family import KERNELS,kernel_family
from src.revision.fusion_evaluation import recipe_prediction
from src.revision.build_daily_features import LAT,LON,atomic_json,sha256_file
from src.revision.tuning_masks import now

def read(p):return json.loads(p.read_text())
def require(v,m):
    if not v:raise ValueError(m)
OBSERVED_PEAK=0
def rss():
    global OBSERVED_PEAK
    with open('/proc/self/status') as f:
        current=next(int(x.split()[1])*1024 for x in f if x.startswith('VmRSS:'))
    OBSERVED_PEAK=max(OBSERVED_PEAK,current);return current
def peak():
    # Kernel counters can differ slightly due to asynchronous per-CPU RSS accounting.
    # Preserve the largest observed process high-water/snapshot rather than a negative memory increment.
    with open('/proc/self/status') as f:
        v={x.split(':',1)[0]:int(x.split()[1])*1024 for x in f if x.startswith(('VmRSS:','VmHWM:'))}
    global OBSERVED_PEAK
    OBSERVED_PEAK=max(OBSERVED_PEAK,int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,v['VmHWM'],v['VmRSS'])
    return OBSERVED_PEAK

def compare(a,b):
    if isinstance(a,dict):
        require(set(a)==set(b),'Moment schema changed')
        for k in a:np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-12,equal_nan=True)
    else:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True)

def repeat(fn,reps):
    baseline=fn();times=[];cpus=[]
    for _ in range(reps):
        t=time.perf_counter();c=time.process_time();x=fn();cpus.append(time.process_time()-c);times.append(time.perf_counter()-t);compare(x,baseline)
    return x,times,cpus

def model_loader(m):
    f=PROJECT/m['source_root']/'models'/m['source_model_id']/'bundle.joblib';require(sha256_file(f)==m['bundle_sha256'],'Forest changed');t=time.perf_counter();obj=joblib.load(f);elapsed=time.perf_counter()-t;model,meta=obj['model'],obj['metadata'];model.n_jobs=1
    require(meta['plan_signature']==m['source_signature'] and meta['minimum_native']==m['training_minimum_native'] and meta['pool']=='primary' and meta['architecture']==m['architecture'] and meta['sampling_arm']==m['sampling_arm'],'Forest identity changed')
    return model,meta,elapsed

def kernel_args(q,s):
    ids=s.flat_grid_index.to_numpy(int)
    return (q.lat.to_numpy(float),q.lon.to_numpy(float),q.era5_u10.to_numpy(float),q.era5_v10.to_numpy(float),LAT[ids//len(LON)],LON[ids%len(LON)],s.innovation.to_numpy(float),s.maiac_aod.to_numpy(float),s.retrieval_fraction.to_numpy(float))

def task_run(plan,task,out):
    os.sched_setaffinity(0,{plan['cpu']});require(os.sched_getaffinity(0)=={plan['cpu']},'Affinity not applied')
    out.mkdir(parents=True);kind=task['kind'];root=PROJECT/plan['case_root'];base=out.parent;model=meta=None;load_time=0.;start_rss=rss();model_rss=start_rss;records=[];models={m['result_id']:m for m in plan['models']};recipes={r['recipe']:r for r in plan['recipes']}
    if task.get('model_id'):
        model,meta,load_time=model_loader(models[task['model_id']]);model_rss=rss()
    for case in plan['cases']:
        date=case['date'];f=root/'cases'/date;m=read(f/'manifest.json');require(sha256_file(f/'manifest.json')==plan['case_manifest_sha256'][date],'Case manifest changed');t=time.perf_counter();X=np.load(f/'X.npy',allow_pickle=False);q=pd.read_parquet(f/'queries.parquet');cams=X[:,plan['feature_names'].index('cams_aod550')].astype('f8');require(len(X)==m['query_rows'],'Query size changed')
        if model is not None:require(meta['input_feature_names']==plan['feature_names'],'Feature schema differs')
        support=None;mask=allowed=None
        if kind in ['kernel','direct']:
            support=pd.read_parquet(f/'support_source.parquet');mask=np.load(f/'mask.npy',allow_pickle=False);allowed=np.load(f/'allowed.npy',allow_pickle=False)
        input_seconds=time.perf_counter()-t;ready_rss=rss();checks=0
        def rf():return predict_factorial(model,X,cams,meta['input_feature_indices'],meta['target_definition'])
        def sd(reference):
            a=np.empty(len(X),float);dispersion_chunks(model,X,cams,meta['input_feature_indices'],meta['target_definition']=='residual',reference,a,threads=1);return a
        def kern(L,aspect,n):
            s=collapse_support(support_rows(support,m['source_tokens'],m['token'],mask,allowed,30,n));return kernel_moments(*kernel_args(q,s),L,aspect)
        def exact_recipe(recipe,b,sdv,mm):
            if recipe['kernel'] is None:w=np.zeros(len(cams));mm={'innovation':np.zeros(len(cams))}
            else:w=support_weight(mm,recipe['L'],recipe['taper_end'],recipe['density_constant'])
            return blend(b,cams,mm,w,sdv,recipe['gate'],recipe['branch']=='spatial_only')
        def row(method,times,cpus,**kw):
            return dict(task=task['id'],kind=kind,date=date,method=method,minimum_native=task.get('minimum_native',0),query_rows=len(X),wall_seconds=times,cpu_seconds=cpus,median_wall_seconds=float(np.median(times)),median_cpu_seconds=float(np.median(cpus)),input_load_seconds=input_seconds,model_load_seconds=load_time,initial_rss_bytes=start_rss,model_loaded_rss_bytes=model_rss,input_ready_rss_bytes=ready_rss,process_peak_rss_bytes=peak(),oracle_values=checks,**kw)
        if kind=='baseline':
            for name,d in [('cams',0.),('cams_development_bias',plan['development_bias'])]:
                val,tt,cc=repeat(lambda:cams+d,plan['repetitions']);np.save(out/(date+'_'+name+'.npy'),val);records.append(row(name,tt,cc))
        elif kind=='rf':
            val,tt,cc=repeat(rf,plan['repetitions']);ix=np.unique(np.linspace(0,len(X)-1,16,dtype=int));x=X[ix][:,meta['input_feature_indices']];a=np.stack([tree.predict(x) for tree in model.estimators_]).mean(axis=0)
            if meta['target_definition']=='residual':a+=cams[ix]
            np.testing.assert_allclose(val[ix],a,rtol=1e-12,atol=1e-12);checks=len(ix);np.save(out/(date+'.npy'),val);records.append(row(task['model_id'],tt,cc))
        elif kind=='dispersion':
            ref=np.load(base/plan['rf_tasks'][task['model_id']]/(date+'.npy'));val,tt,cc=repeat(lambda:sd(ref),plan['repetitions']);ix=np.unique(np.linspace(0,len(X)-1,16,dtype=int));a=np.stack([tree.predict(X[ix][:,meta['input_feature_indices']]) for tree in model.estimators_]).std(axis=0,ddof=0);np.testing.assert_allclose(val[ix],a,rtol=1e-12,atol=1e-12);checks=len(ix);np.save(out/(date+'.npy'),val);records.append(row(task['model_id'],tt,cc))
        elif kind=='kernel':
            L,aspect=task['L'],task['aspect'];n=task['minimum_native'];val,tt,cc=repeat(lambda:kern(L,aspect,n),plan['repetitions']);s=collapse_support(support_rows(support,m['source_tokens'],m['token'],mask,allowed,30,n));ix=np.unique(np.linspace(0,len(q)-1,3,dtype=int));oracle=kernel_family(*kernel_args(q.iloc[ix],s));k=KERNELS.index((L,aspect))
            for field,a in val.items():np.testing.assert_allclose(a[ix],oracle[field][k],rtol=2e-12,atol=2e-11);checks+=len(ix)
            np.savez(out/(date+'.npz'),**val);records.append(row('kernel_L'+str(L)+'_a'+str(aspect),tt,cc,L=L,aspect=aspect,support_cells=len(s),kernel_active_rows=int((~val['skipped_beyond_taper']).sum())))
        elif kind=='blend':
            n=task['minimum_native'];bg={};ds={};mom={}
            for m0 in plan['models']:
                if m0['save_tree_dispersion']:
                    key=m0['architecture']+'__'+m0['sampling_arm'];mid=m0['result_id'];bg[key]=np.load(base/plan['rf_tasks'][mid]/(date+'.npy'));ds[key]=np.load(base/plan['dispersion_tasks'][mid]/(date+'.npy'))
            allmom=[]
            for L,a in KERNELS:
                with np.load(base/plan['kernel_tasks'][str(n)+'_'+str(L)+'_'+str(a)]/(date+'.npz')) as z:allmom.append({k:z[k] for k in z.files})
            mom={k:np.stack([x[k] for x in allmom]) for k in allmom[0]}
            for r in plan['recipes']:
                val,tt,cc=repeat(lambda:recipe_prediction(r,bg,ds,cams,mom)[0],plan['repetitions']);records.append(row('fusion::'+r['recipe'],tt,cc,prediction_sha256=hashlib.sha256(val.tobytes()).hexdigest()))
        elif kind=='direct':
            recipe=recipes[task['recipe']];n=task['minimum_native']
            def action():
                b=rf() if model is not None else cams.copy();dv=sd(b) if recipe['gate'] is not None else None;mm=kern(recipe['L'],recipe['aspect'],n) if recipe['kernel'] is not None else None;return exact_recipe(recipe,b,dv,mm)
            val,tt,cc=repeat(action,plan['repetitions']);pred=rf() if model is not None else cams.copy();dv=sd(pred) if recipe['gate'] is not None else None;mm=kern(recipe['L'],recipe['aspect'],n);stack={k:np.zeros((12,len(v)),dtype=v.dtype) for k,v in mm.items()}
            for k,v in mm.items():stack[k][recipe['kernel']]=v
            oracle=recipe_prediction(recipe,{recipe['base']:pred} if recipe['base'] else {},{recipe['base']:dv} if dv is not None else {},cams,stack)[0];np.testing.assert_allclose(val,oracle,rtol=2e-12,atol=2e-13);checks=len(val);np.save(out/(date+'.npy'),val);records.append(row('fusion::'+recipe['recipe'],tt,cc))
        else:raise ValueError('Unknown component')
    atomic_json(out/'timings.json',{'task':task,'rows':records,'cpu':plan['cpu'],'process_peak_rss_bytes':peak(),'completed_utc':now()});atomic_json(out/'manifest.json',{'signature':plan['signature'],'task':task['id'],'output_sha256':{x.name:sha256_file(x) for x in out.iterdir()}})

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',type=Path,required=True);a.add_argument('--task',required=True);a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();p=read(args.plan);task=next(t for t in p['tasks'] if t['id']==args.task);task_run(p,task,args.out_dir)
if __name__=='__main__':main()
