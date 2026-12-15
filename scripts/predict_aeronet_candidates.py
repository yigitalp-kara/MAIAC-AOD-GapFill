#!/usr/bin/env python3
"""Apply unchanged RF/CAMS candidates to independently prepared station cells."""
import argparse,fcntl,json,os,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.rf_stage_b import predict_factorial
from src.revision.fusion_gate_inputs import dispersion_chunks
from src.revision.tuning_masks import now
STATE={}


def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)


def make_plan(config,integration):
    d=read(config);root=PROJECT/d['integration_inputs' if integration else 'inputs']
    ip=read(root/'plan.json');proof=read(root/'independent_verification.json');ia=read(root/'completion_audit.json')
    expected=d['integration_input_signature' if integration else 'input_signature']
    require(ip['signature']==expected==proof['signature'] and proof['state']=='passed','Verified station inputs required')
    require(ip['verification_subset']==integration and len(ip['dates'])==(3 if integration else 1067),'Wrong input calendar')
    for n,h in ia['output_sha256'].items():require(sha256_file(root/n)==h,'Changed input output')
    registry=PROJECT/d['model_registry'];rp=read(registry/'plan.json');ra=read(registry/'completion_audit.json');rv=read(registry/'independent_verification.json')
    require(rp['signature']==d['model_registry_signature']==rv['plan_signature'] and rv['state']=='passed' and ra['state']=='passed','Unverified model registry')
    require(len(rp['models'])==72 and sum(x['save_tree_dispersion'] for x in rp['models'])==12,'Candidate scope changed')
    require(rp['pools']==d['pools'] and len(rp['development_dates'])==5100,'Training/calendar scope differs')
    require(not set(ip['dates'])&set(rp['development_dates']),'Training overlaps station validation dates')
    paths=[config,Path(__file__),PROJECT/'scripts/verify_aeronet_predictions.py',
        PROJECT/'src/revision/build_daily_features.py',PROJECT/'src/revision/rf_stage_b.py',
        PROJECT/'src/revision/fusion_gate_inputs.py',PROJECT/'src/revision/tuning_masks.py',
        PROJECT/'config/expanded_tuning_protocol_v1.json',PROJECT/d['calendar_design']/'spatial_masks.npz']
    paths += [root/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json']]
    paths += [registry/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json']]
    models=rp['models']
    for item in models:
        folder=PROJECT/item['source_root']/'models'/item['source_model_id']
        require(sha256_file(folder/'manifest.json')==item['source_manifest_sha256'],'Forest manifest changed')
        require(sha256_file(folder/'bundle.joblib')==item['bundle_sha256'],'Forest bundle changed')
        paths += [folder/'manifest.json',folder/'bundle.joblib']
    days={}
    for day in ip['dates']:
        folder=root/'days'/day;m=read(folder/'manifest.json')
        require(m['signature']==ip['signature'],'Input day plan differs')
        days[day]={'manifest_sha256':sha256_file(folder/'manifest.json'),'features_sha256':m['output_sha256']['features.parquet']}
    p={**d,'active_inputs':str(root.relative_to(PROJECT)),'active_input_signature':ip['signature'],'dates':ip['dates'],
        'integration_dates':ip['integration_dates'],'verification_subset':bool(integration),'models':models,
        'feature_names':rp['feature_names'],'development_dates':rp['development_dates'],'development_bias':rp['development_bias'],
        'day_sources':days,'source_sha256':{str(x.resolve()):sha256_file(x) for x in paths},'registered_utc':now()}
    p['signature']=identity_hash(p);return p


def check_identity(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for name,h in p['source_sha256'].items():require(sha256_file(Path(name))==h,'Source/code changed: '+name)


def checked_folder(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Output plan differs')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed')
    return m


def finish(temp,folder,p,details):
    m=dict(signature=p['signature'],**details,output_sha256={x.name:sha256_file(x) for x in temp.iterdir()},completed_utc=now())
    atomic_json(temp/'manifest.json',m);os.replace(temp,folder);return m


def prepare_matrices(p,out):
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        masks={'primary':~z['primary_excluded'].ravel(),**{pool:(z[pool+'_validation']&~z['primary_excluded']).ravel() for pool in p['pools'][1:]}}
    frames=[]
    for day in p['dates']:
        folder=PROJECT/p['active_inputs']/'days'/day;r=p['day_sources'][day]
        require(sha256_file(folder/'manifest.json')==r['manifest_sha256'] and sha256_file(folder/'features.parquet')==r['features_sha256'],'Feature day changed')
        f=pd.read_parquet(folder/'features.parquet');require(f.date.eq(day).all(),'Feature date differs');frames.append(f)
    all_features=pd.concat(frames,ignore_index=True)
    require(not all_features.duplicated(['date','target_id']).any(),'Repeated feature identity')
    require(masks['primary'][all_features.flat_grid_index.to_numpy(int)].all(),'Reserved primary cell')
    (out/'matrices').mkdir(exist_ok=True)
    for pool in p['pools']:
        folder=out/'matrices'/pool
        if folder.exists():checked_folder(folder,p);continue
        temp=folder.with_name('.'+pool+'.partial');temp.mkdir(parents=True,exist_ok=True)
        f=all_features.loc[masks[pool][all_features.flat_grid_index.to_numpy(int)]].reset_index(drop=True)
        X=f[p['feature_names']].to_numpy(dtype='f4');require(len(X)>0 and np.isfinite(X).all(),'Empty/nonfinite matrix')
        np.save(temp/'X.npy',X)
        ids=f[['date','target_id','orbit_token','flat_grid_index','observed_native_pixels','geometry_native_pixels']].copy()
        ids.insert(0,'matrix_row',np.arange(len(ids),dtype='i8'));ids.to_parquet(temp/'identity.parquet',index=False)
        finish(temp,folder,p,dict(pool=pool,rows=len(X),features=len(p['feature_names'])))


def init(p,out,threads):
    global STATE
    STATE=dict(plan=p,out=Path(out),threads=threads)


def work(item):
    p=STATE['plan'];out=STATE['out'];folder=out/'models'/item['result_id'];start=time.monotonic()
    if folder.exists():return checked_folder(folder,p)
    source=PROJECT/item['source_root']/'models'/item['source_model_id'];matrix=out/'matrices'/item['pool']
    require(sha256_file(source/'bundle.joblib')==item['bundle_sha256'],'Forest changed')
    checked_folder(matrix,p);bundle=joblib.load(source/'bundle.joblib');model,meta=bundle['model'],bundle['metadata']
    require((meta['plan_signature'],meta['minimum_native'],meta['architecture'],meta['sampling_arm'],meta['pool'],meta['sampling_cap'])==
        (item['source_signature'],item['training_minimum_native'],item['architecture'],item['sampling_arm'],item['pool'],1024),'Fixed bundle metadata differs')
    require(meta['training_dates']==p['development_dates'] and meta['input_feature_names']==p['feature_names'] and meta['model_parameters']['random_state']==42,'Training/schema/seed differs')
    indices=meta['input_feature_indices'];require([p['feature_names'][i] for i in indices]==meta['feature_names'],'Feature order differs')
    X=np.load(matrix/'X.npy',mmap_mode='r');cams=X[:,p['feature_names'].index('cams_aod550')];model.n_jobs=STATE['threads']
    temp=folder.with_name('.'+item['result_id']+'.partial');temp.mkdir(parents=True,exist_ok=True)
    pred=np.lib.format.open_memmap(temp/'predictions.npy',mode='w+',dtype='f8',shape=(len(X),))
    for lo in range(0,len(X),p['batch_rows']):
        hi=min(lo+p['batch_rows'],len(X));pred[lo:hi]=predict_factorial(model,X[lo:hi],cams[lo:hi],indices,meta['target_definition'])
    pred.flush();details={}
    if item['save_tree_dispersion']:
        sd=np.lib.format.open_memmap(temp/'tree_sd.npy',mode='w+',dtype='f8',shape=(len(X),))
        details=dispersion_chunks(model,X,cams,indices,meta['target_definition']=='residual',pred,sd,p['batch_rows'],STATE['threads']);sd.flush()
    require(np.isfinite(pred).all(),'Nonfinite prediction');require(sha256_file(source/'bundle.joblib')==item['bundle_sha256'],'Forest changed during inference')
    summary=dict(**item,rows=len(X),seconds=time.monotonic()-start,threads=STATE['threads'],dispersion=details,
                 model_fit_performed=False,performance_metrics_computed=False,production_model_selected=False)
    atomic_json(temp/'summary.json',summary);return finish(temp,folder,p,summary)


def baselines(p,out):
    (out/'baselines').mkdir(exist_ok=True)
    for pool in p['pools']:
        X=np.load(out/'matrices'/pool/'X.npy',mmap_mode='r');cams=X[:,p['feature_names'].index('cams_aod550')].astype('f8')
        for name,bias in [('cams',0.),('cams_development_bias',p['development_bias'][pool])]:
            folder=out/'baselines'/(pool+'__'+name)
            if folder.exists():checked_folder(folder,p);continue
            temp=folder.with_name('.'+folder.name+'.partial');temp.mkdir(exist_ok=True)
            np.save(temp/'predictions.npy',cams+bias);finish(temp,folder,p,dict(pool=pool,baseline=name,development_bias=bias,rows=len(X)))


def summarize(p,out):
    folders=[out/'models'/x['result_id'] for x in p['models']]
    folders += [out/'baselines'/(pool+'__'+name) for pool in p['pools'] for name in ['cams','cams_development_bias']]
    folders += [out/'matrices'/pool for pool in p['pools']]
    records={str(folder.relative_to(out)):checked_folder(folder,p) for folder in folders}
    summary=dict(state='complete',signature=p['signature'],dates=len(p['dates']),verification_subset=p['verification_subset'],
        forests=72,baselines=8,tree_dispersion_fields=12,matrix_rows={pool:records['matrices/'+pool]['rows'] for pool in p['pools']},
        model_fit_performed=False,performance_metrics_computed=False,production_model_selected=False,scientific_closure=False,
        calibration_or_final_values_opened=False,completed_utc=now())
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],
        output_sha256={'summary.json':sha256_file(out/'summary.json'),**{str((folder/'manifest.json').relative_to(out)):sha256_file(folder/'manifest.json') for folder in folders}},
        checks={k:True for k in ['same_candidate_catalogue','all_prediction_and_matrix_hashes','source_identity','no_refit_or_scoring','finite_signed_outputs']},completed_utc=now()))
    return summary


def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_prediction_v1.json')
    a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=4);a.add_argument('--threads',type=int,default=4)
    a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);a.add_argument('--verify-after',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Run scope differs');check_identity(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty unregistered output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Verified integration required');ip=read(args.integration_dir/'plan.json');proof=read(args.integration_dir/'independent_verification.json')
                require(proof['state']=='passed' and proof['signature']==ip['signature'],'Unverified integration')
                for k in ['models','feature_names','development_dates','development_bias']:require(p[k]==ip[k],'Integration candidate controls differ')
                for key in ['config/aeronet_prediction_v1.json','scripts/predict_aeronet_candidates.py','scripts/verify_aeronet_predictions.py','src/revision/rf_stage_b.py','src/revision/fusion_gate_inputs.py']:
                    absolute=str(PROJECT/key);require(p['source_sha256'][absolute]==ip['source_sha256'][absolute],'Integration numerical code differs')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Completed output changed')
            for parent in ['matrices','models','baselines']:
                for folder in (out/parent).iterdir():checked_folder(folder,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',models_total=72,models_completed=0,workers=args.workers,threads=args.threads,started_utc=now())
        atomic_json(out/'status.json',status)
        try:
            prepare_matrices(p,out);baselines(p,out);(out/'models').mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out),args.threads)) as pool:
                futures={pool.submit(work,m):m['result_id'] for m in p['models']}
                for f in as_completed(futures):
                    r=f.result();status.update(models_completed=status['models_completed']+1,last_model=r['result_id'],updated_utc=now())
                    atomic_json(out/'status.json',status);print('PREDICTED',status['models_completed'],r['result_id'],flush=True)
            check_identity(p);s=summarize(p,out);status.update(state='complete',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps(s,indent=2),flush=True)
            if args.verify_after:
                fcntl.flock(lock,fcntl.LOCK_UN);subprocess.run([sys.executable,str(PROJECT/'scripts/verify_aeronet_predictions.py'),'--out-dir',str(out)],check=True)
                status.update(state='complete_and_independently_verified',verified_utc=now());atomic_json(out/'status.json',status)
        except Exception as exc:status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(out/'status.json',status);raise


if __name__=='__main__':main()
