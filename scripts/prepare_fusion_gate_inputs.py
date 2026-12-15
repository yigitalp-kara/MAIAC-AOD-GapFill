#!/usr/bin/env python3
"""Extract cached-forest tree dispersion for the registered spatial ablations."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time
import joblib
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from src.revision.fusion_gate_inputs import base_candidates,dispersion_chunks
from scripts.run_rf_stage_a import identity,finish_folder,verify_folder
from scripts.run_rf_seed_confirmation import signature
STATE={}


def make_plan(config):
    design=json.loads(config.read_text());contract=json.loads((PROJECT/design['numerical_contract']).read_text())
    if design['training_cap']!=1024 or design['seed']!=42 or any(design[k]!=contract[k] for k in ['rf_source','evaluation_source']):raise ValueError('Numerical contract differs')
    root=PROJECT/design['rf_source'];rp=json.loads((root/'plan.json').read_text());identity(rp)
    s=json.loads((root/'summary.json').read_text());a=json.loads((root/'completion_audit.json').read_text())
    if s['state']!='complete' or s['fits']!=64 or rp['verification_subset'] or a['state']!='passed' or not all(a['checks'].values()) or a['summary_sha256']!=sha256_file(root/'summary.json'):raise ValueError('Full completed refinement required')
    if len(rp['development_dates'])!=5100 or len(rp['tuning_dates'])!=1067:raise ValueError('Full calendars required')
    paths=[config,Path(__file__),PROJECT/design['numerical_contract'],PROJECT/'src/revision/fusion_gate_inputs.py',
        PROJECT/'tests/test_fusion_gate_inputs.py',PROJECT/'scripts/verify_fusion_gate_inputs.py']
    paths.extend(root/n for n in ['plan.json','summary.json','completion_audit.json','candidate_ranking.parquet'])
    if sha256_file(root/'candidate_ranking.parquet')!=s['output_sha256']['candidate_ranking.parquet']:raise ValueError('Ranking changed')
    selected=base_candidates(pd.read_parquet(root/'candidate_ranking.parquet'));models=[]
    for pool in ['primary','west','central','east']:
        ef=PROJECT/design['evaluation_source']/'matrices'/pool
        if sha256_file(ef/'manifest.json')!=rp['stage_a_matrix_sha256'][pool]:raise ValueError('Evaluation matrix differs')
        em=json.loads((ef/'manifest.json').read_text());paths.append(ef/'manifest.json')
        for name in ['eval_X.npy','evaluation_identity.parquet']:
            if sha256_file(ef/name)!=em['output_sha256'][name]:raise ValueError('Consumed evaluation file changed')
            paths.append(ef/name)
        for candidate in selected:
            mid=pool+'__'+candidate['architecture']+'__'+candidate['sampling_arm'];mf=root/'models'/mid
            if sha256_file(mf/'manifest.json')!=s['model_manifest_sha256'][mid]:raise ValueError('Forest manifest changed')
            mm=json.loads((mf/'manifest.json').read_text());paths.append(mf/'manifest.json')
            for name in ['bundle.joblib','predictions.npy','summary.json','audit.json']:
                if sha256_file(mf/name)!=mm['output_sha256'][name]:raise ValueError('Consumed forest file changed')
                paths.append(mf/name)
            models.append({'model_id':mid,'pool':pool,**candidate,'model_manifest_sha256':s['model_manifest_sha256'][mid]})
    plan={**design,'candidates':selected,'models':models,'tuning_dates':rp['tuning_dates'],'feature_names':rp['feature_names'],
        'rf_signature':rp['signature'],'input_and_code_sha256':{**rp['input_and_code_sha256'],**{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    plan['signature']=signature(plan);return plan


def init(plan,out,threads):
    global STATE
    STATE={'plan':plan,'out':Path(out),'threads':threads}


def work(item):
    plan=STATE['plan'];mid=item['model_id'];source=PROJECT/plan['rf_source']/'models'/mid;evaluation=PROJECT/plan['evaluation_source']/'matrices'/item['pool']
    folder=STATE['out']/'models'/mid;temp=folder.with_name('.'+mid+'.partial')
    if folder.exists() or temp.exists():raise FileExistsError('Output exists')
    start=time.monotonic();bundle=joblib.load(source/'bundle.joblib');meta=bundle['metadata'];model=bundle['model']
    if meta['plan_signature']!=plan['rf_signature'] or meta['model_parameters']['random_state']!=42 or meta['sampling_cap']!=1024 or meta['architecture']!=item['architecture']:raise ValueError('Fixed model metadata differs')
    X=np.load(evaluation/'eval_X.npy',mmap_mode='r');reference=np.load(source/'predictions.npy',mmap_mode='r');cams=X[:,plan['feature_names'].index('cams_aod550')]
    temp.mkdir(parents=True);output=np.lib.format.open_memmap(temp/'tree_sd.npy',mode='w+',dtype='f8',shape=(len(X),))
    details=dispersion_chunks(model,X,cams,meta['input_feature_indices'],meta['target_definition']=='residual',reference,output,plan['batch_rows'],STATE['threads']);output.flush()
    summary={**item,**details,'seconds':time.monotonic()-start,'gate_scores_computed':False,'model_fit_performed':False,'prediction_intervals':False}
    atomic_json(temp/'summary.json',summary);atomic_json(temp/'audit.json',{'state':'passed','checks':{'fixed_registered_bundle':True,'all_cached_means_equal':True,'finite_nonnegative_population_sd':True,'no_refit_or_scoring':True}})
    return finish_folder(temp,folder,{'signature':plan['signature'],**summary})


def run(config,out,workers=4,threads=4,register_only=False):
    if not 1<=workers<=4 or not 1<=threads<=8:raise ValueError('Use <=4 workers and <=8 tree threads')
    plan=make_plan(config);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan changed')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Unrelated output directory')
        else:atomic_json(out/'plan.json',plan)
        if register_only:print(json.dumps({'registered':True,'signature':plan['signature'],'models':len(plan['models'])}));return
        records={i['model_id']:verify_folder(out/'models'/i['model_id'],plan['signature']) for i in plan['models'] if (out/'models'/i['model_id']).exists()}
        if (out/'completion_audit.json').exists():
            a=json.loads((out/'completion_audit.json').read_text());s=json.loads((out/'summary.json').read_text())
            if len(records)!=len(plan['models']) or a['state']!='passed' or not all(a['checks'].values()) or a['summary_sha256']!=sha256_file(out/'summary.json'):raise ValueError('Completed gate-input audit differs')
            for mid,h in s['model_manifest_sha256'].items():
                if sha256_file(out/'models'/mid/'manifest.json')!=h:raise ValueError('Completed gate inputs changed')
            print('Completed gate inputs verified; outputs unchanged.');return
        for path in (out/'models').glob('.*.partial'):
            dest=out/'incomplete'/(path.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(path),dest)
        status={'state':'running','started_utc':now(),'models_completed':len(records),'models_total':len(plan['models']),
            'workers':workers,'threads':threads,'gate_scores_computed':False,'calibration_or_final_values_opened':False,'model_fit_performed':False}
        def update(**kw):status.update(kw,updated_utc=now());atomic_json(out/'status.json',status)
        update()
        try:
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out),threads)) as pool:
                pending={pool.submit(work,i):i['model_id'] for i in plan['models'] if i['model_id'] not in records}
                for future in as_completed(pending):
                    mid=pending[future];records[mid]=future.result();update(models_completed=len(records),last_model=mid)
                    print(f'COMPLETE {mid} ({len(records)}/{len(plan["models"])})',flush=True)
            identity(plan)
            for mid in records:verify_folder(out/'models'/mid,plan['signature'])
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'models':len(records),'candidates':plan['candidates'],
                'completed_utc':now(),'model_manifest_sha256':{mid:sha256_file(out/'models'/mid/'manifest.json') for mid in records},
                'rows':sum(r['rows'] for r in records.values()),'gate_scores_computed':False,'model_fit_performed':False,'scientific_closure':False})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'full_registered_candidate_by_pool_scope':True,'all_tree_means_match_cached_background':True,
                    'all_finite_ddof0_tree_dispersion':True,'all_output_and_input_identities':True,'no_model_fit_or_scoring':True},'completed_utc':now()})
            update(state='complete_and_audited',completed_utc=now())
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=4);p.add_argument('--register-only',action='store_true');a=p.parse_args()
    run(a.config.resolve(),a.out_dir.resolve(),a.workers,a.threads,a.register_only)
