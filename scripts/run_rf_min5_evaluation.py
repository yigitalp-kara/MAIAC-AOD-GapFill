#!/usr/bin/env python3
"""Re-evaluate fixed forests on independently sampled min5 targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import joblib
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_stage_b import predict_factorial
from src.revision.rf_stage_a import case_statistics, score_cases
from src.revision.fusion_gate_inputs import dispersion_chunks
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.prepare_tuning_min5_inputs import completed as inputs_completed
STATE = {}


def audited(root):
    plan = json.loads((root/'plan.json').read_text()); summary = json.loads((root/'summary.json').read_text()); audit = json.loads((root/'completion_audit.json').read_text())
    if audit['state'] != 'passed' or not all(audit['checks'].values()) or sha256_file(root/'summary.json') != audit['summary_sha256'] or summary['signature'] != plan['signature']:
        raise ValueError('Unaudited source '+str(root))
    return plan, summary


def make_plan(config, integration=False):
    design = json.loads(config.read_text()); er = PROJECT/design['integration_evaluation_source' if integration else 'evaluation_source']
    ep, es = audited(er); identity(ep); inputs_completed(er, ep)
    ev = json.loads((er/'independent_verification.json').read_text())
    if ev['state'] != 'passed' or ev['plan_signature'] != ep['signature'] or not all(ev['checks'].values()) or ep['verification_subset'] != integration:
        raise ValueError('Verified full/integration min5 inputs required')
    if design['pools'] != ep['pools'] or (design['evaluation_minimum_native'], design['evaluation_cap']) != (5, 256): raise ValueError('Evaluation design differs')
    if len(ep['dates']) != (3 if integration else 1067): raise ValueError('Calendar differs')
    paths = [config, Path(__file__), PROJECT/'scripts/verify_rf_min5_evaluation.py',
        PROJECT/'src/revision/rf_stage_b.py', PROJECT/'src/revision/rf_stage_a.py', PROJECT/'src/revision/balanced_statistics.py',
        PROJECT/'src/revision/fusion_gate_inputs.py', PROJECT/'scripts/run_rf_stage_a.py',
        PROJECT/'scripts/prepare_tuning_min5_inputs.py', PROJECT/'src/revision/build_daily_features.py', PROJECT/'src/revision/tuning_masks.py']
    paths += [er/n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'independent_verification.json')]
    for pool, digest in es['matrix_manifest_sha256'].items():
        mf = er/'matrices'/pool
        if sha256_file(mf/'manifest.json') != digest: raise ValueError('Matrix identity differs')
        paths.append(mf/'manifest.json')
    gr = PROJECT/design['gate_source']; gp, gs = audited(gr)
    paths += [gr/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
    gate_ids = {i['model_id'] for i in gp['models']}
    if len(gate_ids) != 12: raise ValueError('Gate background scope differs')
    models = []; signatures = {}; development = None
    for label, key, native, count in [('n1', 'refinement_source', 1, 64), ('n5', 'native5_source', 5, 8)]:
        root = PROJECT/design[key]; rp, rs = audited(root)
        expected = design['expected_refinement_signature' if native == 1 else 'expected_native5_signature']
        if rp['signature'] != expected or rs['fits'] != count or len(rs['model_manifest_sha256']) != count or rp['feature_names'] != ep['feature_names'] or len(rp['development_dates']) != 5100:
            raise ValueError('Fixed forest source scope differs')
        if development is None: development = rp['development_dates']
        elif rp['development_dates'] != development: raise ValueError('Training dates differ')
        if rp['seed'] != 42 or rp['training_cap'] != 1024: raise ValueError('Fixed forest training controls differ')
        signatures[label] = rp['signature']; paths += [root/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
        for mid, digest in sorted(rs['model_manifest_sha256'].items()):
            mf = root/'models'/mid
            if sha256_file(mf/'manifest.json') != digest: raise ValueError('Forest manifest differs')
            record = json.loads((mf/'manifest.json').read_text())
            for name in ('bundle.joblib', 'summary.json', 'audit.json'):
                if sha256_file(mf/name) != record['output_sha256'][name]: raise ValueError('Forest input differs')
                paths.append(mf/name)
            paths.append(mf/'manifest.json'); meta = json.loads((mf/'summary.json').read_text())
            pool, architecture, arm = mid.split('__')
            if (meta['pool'], meta['architecture'], meta['sampling_arm']) != (pool, architecture, arm): raise ValueError('Forest identity differs')
            models.append({'result_id': label+'__'+mid, 'source_model_id': mid, 'source_root': design[key],
                'source_signature': rp['signature'], 'pool': pool, 'architecture': architecture, 'sampling_arm': arm,
                'training_minimum_native': native, 'save_tree_dispersion': native == 1 and mid in gate_ids,
                'source_manifest_sha256': digest, 'bundle_sha256': record['output_sha256']['bundle.joblib']})
    if len(models) != design['forest_evaluations'] or sum(m['save_tree_dispersion'] for m in models) != 12: raise ValueError('Incomplete forest scope')
    baseline = PROJECT/design['baseline_source']; bp, bs = audited(baseline); biases = {}
    paths += [baseline/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
    cache_audit = json.loads((baseline/'cache_audit.json').read_text()); paths.append(baseline/'cache_audit.json')
    for pool in design['pools']:
        mf = baseline/'matrices'/pool
        if sha256_file(mf/'manifest.json') != cache_audit['matrix_manifest_sha256'][pool]: raise ValueError('Baseline matrix identity differs')
        mr = json.loads((mf/'manifest.json').read_text())
        if sha256_file(mf/'audit.json') != mr['output_sha256']['audit.json']: raise ValueError('Baseline bias record differs')
        biases[pool] = json.loads((mf/'audit.json').read_text())['development_bias']; paths += [mf/'manifest.json', mf/'audit.json']
    if not np.isfinite(list(biases.values())).all(): raise ValueError('Invalid frozen development bias')
    if not integration:
        pre = PROJECT/design['integration_source']; pp, ps = audited(pre); pv = json.loads((pre/'independent_verification.json').read_text())
        if not pp['verification_subset'] or pv['state'] != 'passed' or pv['plan_signature'] != pp['signature'] or not all(pv['checks'].values()) or pp['models'] != models:
            raise ValueError('Independent all-model integration required')
        identity(pp); paths += [pre/n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'independent_verification.json')]
    plan = {**design, 'active_evaluation_source': str(er.relative_to(PROJECT)), 'evaluation_signature': ep['signature'],
        'evaluation_matrix_sha256': es['matrix_manifest_sha256'], 'dates': ep['dates'], 'integration_dates': ep['integration_dates'],
        'models': models, 'development_dates': development, 'feature_names': ep['feature_names'], 'development_bias': biases,
        'verification_subset': integration, 'model_scores_computed': not integration,
        'input_and_code_sha256': {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(); return plan


def init(plan, out, threads):
    global STATE
    STATE = {'plan': plan, 'out': Path(out), 'threads': threads}


def work(item):
    plan = STATE['plan']; rid = item['result_id']; start = time.monotonic()
    folder = STATE['out']/'models'/rid; temp = folder.with_name('.'+rid+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Result exists')
    source = PROJECT/item['source_root']/'models'/item['source_model_id']; matrix = PROJECT/plan['active_evaluation_source']/'matrices'/item['pool']
    if sha256_file(source/'bundle.joblib') != item['bundle_sha256']: raise ValueError('Forest changed')
    verify_folder(matrix, plan['evaluation_signature']); bundle = joblib.load(source/'bundle.joblib'); model, meta = bundle['model'], bundle['metadata']
    if (meta['plan_signature'], meta['minimum_native'], meta['architecture'], meta['sampling_arm'], meta['pool'], meta['sampling_cap']) != (item['source_signature'], item['training_minimum_native'], item['architecture'], item['sampling_arm'], item['pool'], 1024):
        raise ValueError('Bundle metadata differs')
    if meta['training_dates'] != plan['development_dates'] or meta['input_feature_names'] != plan['feature_names'] or meta['model_parameters']['random_state'] != 42:
        raise ValueError('Training/feature identity differs')
    indices = meta['input_feature_indices']
    if [plan['feature_names'][i] for i in indices] != meta['feature_names']: raise ValueError('Selected predictor order differs')
    model.n_jobs = STATE['threads']; X = np.load(matrix/'eval_X.npy', mmap_mode='r'); y = np.load(matrix/'eval_y.npy', mmap_mode='r')
    cams = X[:, plan['feature_names'].index('cams_aod550')]; temp.mkdir(parents=True)
    prediction = np.lib.format.open_memmap(temp/'predictions.npy', mode='w+', dtype='f8', shape=(len(y),))
    for lo in range(0, len(y), plan['batch_rows']):
        hi = min(lo+plan['batch_rows'], len(y)); prediction[lo:hi] = predict_factorial(model, X[lo:hi], cams[lo:hi], indices, meta['target_definition'])
    prediction.flush(); details = {}
    if item['save_tree_dispersion']:
        sd = np.lib.format.open_memmap(temp/'tree_sd.npy', mode='w+', dtype='f8', shape=(len(y),))
        details['dispersion'] = dispersion_chunks(model, X, cams, indices, meta['target_definition']=='residual', prediction, sd, plan['batch_rows'], STATE['threads']); sd.flush()
    if not plan['verification_subset']:
        links = pd.read_parquet(matrix/'links.parquet'); cases = pd.read_parquet(matrix/'cases.parquet')
        stats = case_statistics(y, prediction, links, cases, rid); score, risks, coverage = score_cases(stats, rid)
        if risks.index.tolist() != plan['dates']: raise ValueError('Incomplete date risks')
        for name, data in [('case_metrics', stats), ('date_mse', risks), ('coverage', coverage)]: data.to_parquet(temp/(name+'.parquet'), index=name!='case_metrics')
        details.update(score)
    if sha256_file(source/'bundle.joblib') != item['bundle_sha256'] or sha256_file(matrix/'manifest.json') != plan['evaluation_matrix_sha256'][item['pool']]:
        raise ValueError('Input changed during inference')
    summary = {**item, **details, 'eval_rows': len(y), 'inference_and_scoring_seconds': time.monotonic()-start,
        'threads': STATE['threads'], 'model_fit_performed': False, 'evaluation_minimum_native': 5,
        'model_scores_computed': not plan['verification_subset'], 'exploratory_tuning': True, 'production_selection': False}
    atomic_json(temp/'summary.json', summary); atomic_json(temp/'audit.json', {'state':'passed', 'checks':{
        'unchanged_fixed_forest':True, 'correct_features_and_training_identity':True, 'finite_signed_all_target_predictions':True,
        'identical_min5_evaluation_and_case_weights':True, 'gate_tree_means_if_required':True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], **summary})


def baselines(plan, out):
    records = {}
    for pool in plan['pools']:
        matrix = PROJECT/plan['active_evaluation_source']/'matrices'/pool; X = np.load(matrix/'eval_X.npy', mmap_mode='r'); y = np.load(matrix/'eval_y.npy', mmap_mode='r')
        cams = X[:,plan['feature_names'].index('cams_aod550')].astype('f8'); links = pd.read_parquet(matrix/'links.parquet'); cases = pd.read_parquet(matrix/'cases.parquet')
        for label, correction in [('cams',0.), ('cams_development_bias',plan['development_bias'][pool])]:
            rid = pool+'__'+label; folder = out/'baselines'/rid; temp = folder.with_name('.'+rid+'.partial')
            if folder.exists(): records[rid] = verify_folder(folder,plan['signature']); continue
            temp.mkdir(parents=True); pred = cams+correction; np.save(temp/'predictions.npy',pred)
            stats = case_statistics(y,pred,links,cases,rid); score,risks,coverage = score_cases(stats,rid)
            for name, data in [('case_metrics',stats), ('date_mse',risks), ('coverage',coverage)]: data.to_parquet(temp/(name+'.parquet'),index=name!='case_metrics')
            summary = {'result_id':rid,'pool':pool,'baseline':label,'development_bias':correction,**score,'model_fit_performed':False,'production_selection':False}
            atomic_json(temp/'summary.json',summary); records[rid] = finish_folder(temp,folder,{'signature':plan['signature'],**summary})
    return records


def completed(out, plan):
    _, summary = audited(out)
    if summary['signature'] != plan['signature'] or len(summary['model_manifest_sha256']) != 72: raise ValueError('Completion scope differs')
    for kind in ('model','baseline'):
        records = summary[kind+'_manifest_sha256']
        if len(records) != (72 if kind=='model' else 0 if plan['verification_subset'] else 8): raise ValueError('Incomplete result set')
        for rid,digest in records.items():
            folder = out/('models' if kind=='model' else 'baselines')/rid
            if sha256_file(folder/'manifest.json') != digest: raise ValueError('Result manifest changed')
            verify_folder(folder,plan['signature'])
    for name,digest in summary['output_sha256'].items():
        if sha256_file(out/name)!=digest: raise ValueError('Summary table changed')
    return summary


def main(config,out,workers=4,threads=4,integration=False,register_only=False,verify_after=False):
    if not 1<=workers<=4 or not 1<=threads<=4: raise ValueError('Use at most four workers and four threads')
    plan = make_plan(config,integration); out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan: raise ValueError('Resume plan changed')
        elif any(p.name!='.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output')
        else: atomic_json(out/'plan.json',plan)
        identity(plan)
        if register_only: print('Registered '+plan['signature'],flush=True); return
        if (out/'completion_audit.json').exists(): completed(out,plan); print('Completed inference verified unchanged.',flush=True); return
        for name in ('models','baselines'):
            for folder in (out/name).glob('.*.partial'):
                archive=out/'incomplete'/(folder.name+'.'+str(time.time_ns()));archive.parent.mkdir(exist_ok=True);shutil.move(str(folder),archive)
        done = {i['result_id']:verify_folder(out/'models'/i['result_id'],plan['signature']) for i in plan['models'] if (out/'models'/i['result_id']).exists()}
        status={'state':'running','models_completed':len(done),'models_total':72,'workers':workers,'threads':threads,'started_utc':now(),
            'model_fit_performed':False,'model_scores_computed':not integration,'calibration_or_final_values_opened':False,'production_model_selected':False}
        def update(**kw): status.update(kw,updated_utc=now());atomic_json(out/'status.json',status)
        update()
        try:
            todo=iter(i for i in plan['models'] if i['result_id'] not in done)
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out),threads)) as executor:
                pending={}
                def fill():
                    while len(pending)<workers:
                        try:item=next(todo)
                        except StopIteration:break
                        pending[executor.submit(work,item)]=item['result_id']
                fill()
                while pending:
                    ready,_=wait(pending,return_when=FIRST_COMPLETED)
                    for f in ready:
                        rid=pending.pop(f);done[rid]=f.result();update(models_completed=len(done),last_model=rid);print(f'MODEL {len(done)}/72 {rid}',flush=True)
                    fill()
            base = {} if integration else baselines(plan,out); outputs=[]
            if not integration:
                scores=pd.DataFrame([{k:v for k,v in r.items() if k in ['result_id','pool','architecture','sampling_arm','training_minimum_native','baseline','balanced_mse','balanced_rmse']} for r in [*done.values(),*base.values()]])
                scores.to_parquet(out/'scores.parquet',index=False);outputs.append('scores.parquet')
                tables=[]
                for i in plan['models']:
                    if i['training_minimum_native']!=5: continue
                    new=pd.read_parquet(out/'models'/i['result_id']/'date_mse.parquet');old_id='n1__'+i['source_model_id'];old=pd.read_parquet(out/'models'/old_id/'date_mse.parquet')
                    if not new.index.equals(old.index):raise ValueError('Paired date identity differs')
                    tables.append(pd.DataFrame({'date':new.index,'pool':i['pool'],'architecture':i['architecture'],'native1_training_mse':old[old_id].to_numpy(),'native5_training_mse':new[i['result_id']].to_numpy()}))
                pd.concat(tables,ignore_index=True).to_parquet(out/'matched_training_eligibility_date_mse.parquet',index=False);outputs.append('matched_training_eligibility_date_mse.parquet')
            identity(plan)
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'models':72,'baselines':len(base),'dates':len(plan['dates']),
                'model_manifest_sha256':{rid:sha256_file(out/'models'/rid/'manifest.json') for rid in done},
                'baseline_manifest_sha256':{rid:sha256_file(out/'baselines'/rid/'manifest.json') for rid in base},
                'output_sha256':{n:sha256_file(out/n) for n in outputs},'completed_utc':now(),'tree_dispersion_models':12,
                'model_fit_performed':False,'model_scores_computed':not integration,'production_model_selected':False,'scientific_closure':False})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),'checks':{
                'all_72_registered_forests':True,'identical_min5_inputs_within_each_pool':True,'unchanged_development_training':True,
                'all_12_required_tree_dispersions':True,'full_scoring_or_score_free_integration':True,'frozen_source_code_and_inputs':True},'completed_utc':now()})
            update(state='complete_and_audited')
        except Exception as exc:update(state='failed',error=str(exc));raise
    if verify_after:
        try:subprocess.run([sys.executable,str(PROJECT/'scripts/verify_rf_min5_evaluation.py'),'--out-dir',str(out)],check=True)
        except Exception as exc:update(state='independent_verification_failed',error=str(exc));raise
        update(state='complete_and_independently_verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=4);p.add_argument('--integration',action='store_true');p.add_argument('--register-only',action='store_true');p.add_argument('--verify-after',action='store_true')
    a=p.parse_args();main(a.config.resolve(),a.out_dir.resolve(),a.workers,a.threads,a.integration,a.register_only,a.verify_after)
