#!/usr/bin/env python3
"""Prepare nested 2048-row samples and run the registered primary learning curve."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_stage_a import POOLS, ANCHORS, case_statistics, score_cases, select_common_setting
from src.revision.rf_stage_b import architectures, fit_factorial, predict_factorial, rank_factorial
from src.revision.rf_refinement import verify_nested_rows
from src.revision.rf_learning_curve import learning_blocks, compare_caps, validate_curve_scores
from scripts import run_rf_seed_confirmation as seeds
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.prepare_tuning_target_samples import checked_input

STATE = {}



def make_plan(config, dates=None):
    design = json.loads(config.read_text()); croot = PROJECT / design['refinement_source']
    cp = json.loads((croot / 'plan.json').read_text()); identity(cp)
    if cp['signature'] != design['expected_refinement_signature'] or cp['verification_subset']:
        raise ValueError('Unexpected refinement source')
    if seeds.signature({k:v for k,v in cp.items() if k != 'signature'}) != cp['signature']:
        raise ValueError('Refinement plan content changed')
    if (design['training_cap'], design['reused_training_caps'], design['evaluation_cap'], design['minimum_native'],
            design['pools'], design['seed'], design['sampling_stage']) != (2048, [256,1024],256,1,['primary'],42,'final_training'):
        raise ValueError('Unregistered learning-curve scope')
    protocol = json.loads((PROJECT / design['protocol']).read_text())
    if cp['protocol'] != design['protocol'] or protocol['training_sampling']['daily_caps']['learning_curve'] != 2048:
        raise ValueError('Learning-curve protocol differs')
    if cp['seed'] != 42 or cp['training_cap'] != 1024 or cp['evaluation_cap'] != 256:
        raise ValueError('Refinement sampling or seed differs')
    cache = json.loads((croot / 'cache_audit.json').read_text())
    if (cache['state'] != 'passed' or not all(cache['checks'].values()) or cache['signature'] != cp['signature']
            or cache['training_days'] != 5100 or cache['verification_subset']):
        raise ValueError('Complete refinement training preparation required')
    registration_path = PROJECT / design['seed_confirmation_source'] / 'registration.json'
    registration = json.loads(registration_path.read_text()); identity(registration)
    if registration['source_signature'] != cp['signature'] or registration['design']['refinement_source'] != design['refinement_source']:
        raise ValueError('Seed continuation references a different refinement')
    development = cp['development_dates']
    if len(development) != 5100 or len(cp['tuning_dates']) != 1067:
        raise ValueError('Full phase calendars required')
    if dates is not None:
        if not dates or len(dates) != len(set(dates)) or not set(dates) <= set(development):
            raise ValueError('Invalid integration development dates')
        development = sorted(dates)
    source_plan = json.loads((PROJECT / cp['development_source'] / 'plan.json').read_text())
    if source_plan['enriched_sampling']['stage_budgets']['final_training'] != 2048:
        raise ValueError('Source 2048-row quotas differ')
    environment = {'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,
                   'sklearn':sklearn.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__}
    if environment != cp['environment']:
        raise ValueError('Refinement execution environment changed')
    paths = [config, Path(__file__), PROJECT/'src/revision/rf_learning_curve.py', PROJECT/'tests/test_rf_learning_curve.py',
             PROJECT/'scripts/verify_rf_learning_curve_integration.py', croot/'plan.json', croot/'cache_audit.json', registration_path]
    plan = {**design, **{k:cp[k] for k in ('stage_a_source','stage_b_source','development_source','calendar_design',
            'feature_names','architectures','common_setting','rf_defaults_explicit','quota_weights','stage_a_signature',
            'stage_b_signature','stage_a_matrix_sha256','stage_b_model_sha256','tuning_dates')},
            'development_dates':development,'verification_subset':dates is not None,'environment':environment,
            'refinement_signature':cp['signature'],'seed_registration_signature':registration['signature'],
            'input_and_code_sha256':{**registration['input_and_code_sha256'],
                **{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    plan['signature'] = seeds.signature(plan)
    return plan


def init(plan, output):
    global STATE
    with np.load(PROJECT / plan['calendar_design'] / 'spatial_masks.npz', allow_pickle=False) as z:
        allowed = ~z['primary_excluded'].ravel()
    source = PROJECT / plan['development_source']
    STATE = {'plan':plan,'out':Path(output),'allowed':allowed,'source':source,
             'source_summary':json.loads((source/'summary.json').read_text()),
             'a':PROJECT/plan['stage_a_source'],'b':PROJECT/plan['stage_b_source'],'c':PROJECT/plan['refinement_source']}


def prepare_day(day):
    s=STATE; plan=s['plan']; folder=s['out']/'cache'/day; temp=folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Day already exists')
    src,record,digest=checked_input(s['source'],s['source_summary'],day,['samples.parquet','sampling.json'])
    if not record['phase_eligible']:
        raise ValueError('Purged development date')
    prior=s['c']/'cache'/day; previous=verify_folder(prior,plan['refinement_signature'])
    if previous['development_manifest_sha256'] != digest:
        raise ValueError('Learning-curve source identity differs')
    source=pd.read_parquet(src/'samples.parquet'); sampling=json.loads((src/'sampling.json').read_text())
    natural,enriched,nmeta,emeta=learning_blocks(source,sampling,s['allowed'],plan['feature_names'],day,plan['quota_weights'])
    verify_nested_rows(natural,enriched,pd.read_parquet(prior/'primary__natural.parquet'),
                       pd.read_parquet(prior/'primary__enriched.parquet'),'primary',plan['feature_names'])
    temp.mkdir(parents=True)
    natural.to_parquet(temp/'primary__natural.parquet',index=False); enriched.to_parquet(temp/'primary__enriched.parquet',index=False)
    _,_,after=checked_input(s['source'],s['source_summary'],day,['samples.parquet','sampling.json'])
    if after != digest:
        raise ValueError('Development source changed during caching')
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'registered_2048_quotas':True,'nested_1024_rows':True,
                'matched_daily_budgets':True,'equal_date_and_population_weights':True,'geography_phase_and_source_identity':True}})
    return finish_folder(temp,folder,{'signature':plan['signature'],'date':day,
        'counts':{'primary':{'natural':nmeta,'enriched':emeta}},'development_manifest_sha256':digest,
        'refinement_cache_manifest_sha256':sha256_file(prior/'manifest.json')})


def pool_matrix(task):
    pool, kind = task; s = STATE; plan = s['plan']; key = pool + '__' + kind
    if pool != 'primary' or kind not in ('natural', 'enriched'):
        raise ValueError('Unknown training matrix type')
    folder = s['out'] / 'matrices' / key; temp = folder.with_name('.' + key + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Matrix already exists')
    temp.mkdir(parents=True); counts = []; manifests = {}
    for day in plan['development_dates']:
        r = verify_folder(s['out'] / 'cache' / day, plan['signature'])
        counts.append(r['counts'][pool][kind]); manifests[day] = sha256_file(s['out'] / 'cache' / day / 'manifest.json')
    total = sum(r['n'] for r in counts); features = plan['feature_names']
    weight_columns = {'train_weight': 'weight'} if kind == 'natural' else {'weight_enriched': 'weight_enriched', 'weight_ipw': 'weight_ipw'}
    specs = [('train_X', 'f4', (total, len(features))), ('train_y', 'f8', (total,))]
    specs += [(name, 'f8', (total,)) for name in weight_columns]
    arrays = {name: np.lib.format.open_memmap(temp / (name + '.npy'), mode='w+', dtype=dtype, shape=shape) for name, dtype, shape in specs}
    offset = 0; identities = []
    for day, meta in zip(plan['development_dates'], counts):
        block = pd.read_parquet(s['out'] / 'cache' / day / (key + '.parquet')); n = len(block)
        if n != meta['n']:
            raise ValueError('Cached row count differs')
        arrays['train_X'][offset:offset+n] = block[features].to_numpy('f4')
        arrays['train_y'][offset:offset+n] = block.maiac_aod.to_numpy('f8')
        for name, column in weight_columns.items():
            arrays[name][offset:offset+n] = block[column].to_numpy('f8')
        columns = ['date', 'orbit_token', 'flat_grid_index', 'observed_native_pixels']
        if kind == 'enriched':
            columns += ['aod_stratum']
        ids = block[columns].copy(); ids['matrix_row'] = np.arange(offset, offset+n); identities.append(ids); offset += n
    pd.concat(identities, ignore_index=True).to_parquet(temp / 'training_identity.parquet', index=False)
    pd.DataFrame(counts).to_parquet(temp / 'training_dates.parquet', index=False)
    for arr in arrays.values():
        arr.flush()
    del arrays
    # Check the persisted date weights and, for enrichment, all stratum masses.
    weights = {name: np.load(temp / (name + '.npy'), mmap_mode='r') for name in weight_columns}
    ids = pd.read_parquet(temp / 'training_identity.parquet', columns=['aod_stratum']) if kind == 'enriched' else None
    offset = 0
    for meta in counts:
        n = meta['n']; end = offset+n
        if n:
            for name, values in weights.items():
                if not np.isclose(values[offset:end].sum(), 1., rtol=0, atol=1e-14):
                    raise ValueError('Persisted date weight total differs')
                if name != 'weight_ipw' and not np.allclose(values[offset:end], 1/n, rtol=0, atol=1e-15):
                    raise ValueError('Persisted uniform date weights differ')
            if kind == 'enriched':
                h = ids.aod_stratum.iloc[offset:end].to_numpy(dtype=int)
                mass = np.bincount(h, weights=weights['weight_ipw'][offset:end], minlength=8)
                if not np.allclose(mass, np.asarray(meta['N_h'])/meta['N'], rtol=1e-13, atol=1e-15):
                    raise ValueError('Persisted IPW stratum mass differs')
        offset = end
    if offset != total:
        raise ValueError('Matrix total differs')
    atomic_json(temp / 'source_manifests.json', manifests)
    atomic_json(temp / 'audit.json', {'state': 'passed', 'checks': {'all_registered_dates': True,
                'verified_daily_sources_and_nested_samples': True, 'persisted_equal_date_weights': True,
                'applicable_population_stratum_mass': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'pool': pool, 'kind': kind,
                                       'training_cap': 2048, 'train_rows': total, 'training_days': len(counts)})


def model_work(task):
    pool, architecture_name, arm, threads = task
    s = STATE; plan = s['plan']; architecture = plan['architectures'][architecture_name]
    if pool != 'primary' or {'architecture':architecture_name,'sampling_arm':arm} not in plan['candidates']:
        raise ValueError('Unregistered learning-curve model')
    model_id = pool + '__' + architecture_name + '__' + arm
    folder = s['out'] / 'models' / model_id; temp = folder.with_name('.' + model_id + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Model already exists')
    evaluation = s['a'] / 'matrices' / pool
    if sha256_file(evaluation / 'manifest.json') != plan['stage_a_matrix_sha256'][pool]:
        raise ValueError('Evaluation matrix identity changed')
    kind = 'natural' if arm == 'natural' else 'enriched'
    training = s['out'] / 'matrices' / (pool + '__' + kind)
    verify_folder(training, plan['preparation_signature'])
    if sha256_file(training / 'manifest.json') != plan['learning_matrix_sha256'][pool + '__' + kind]:
        raise ValueError('2048-row matrix manifest changed')
    training_hash = sha256_file(training / 'manifest.json')
    weight_file = {'natural': 'train_weight.npy', 'enriched': 'weight_enriched.npy', 'enriched_ipw': 'weight_ipw.npy'}[arm]
    X = np.load(training / 'train_X.npy', mmap_mode='r'); y = np.load(training / 'train_y.npy', mmap_mode='r')
    weights = np.load(training / weight_file, mmap_mode='r'); features = plan['feature_names']; cams = features.index('cams_aod550')
    temp.mkdir(parents=True); start = time.monotonic()
    model, indices = fit_factorial(X, y, X[:, cams], weights, features, architecture, plan['common_setting'],
                                   plan['rf_defaults_explicit'], plan['seed'], threads)
    fit_seconds = time.monotonic() - start
    tx = np.load(evaluation / 'eval_X.npy', mmap_mode='r'); ty = np.load(evaluation / 'eval_y.npy', mmap_mode='r')
    prediction = np.lib.format.open_memmap(temp / 'predictions.npy', mode='w+', dtype='f8', shape=(len(ty),))
    start = time.monotonic()
    for i in range(0, len(ty), 65536):
        prediction[i:i+65536] = predict_factorial(model, tx[i:i+65536], tx[i:i+65536, cams], indices, architecture['target'])
    prediction.flush(); inference_seconds = time.monotonic() - start
    links = pd.read_parquet(evaluation / 'links.parquet'); cases = pd.read_parquet(evaluation / 'cases.parquet')
    stats = case_statistics(ty, prediction, links, cases, model_id); score, risks, coverage = score_cases(stats, model_id)

    cases_by_cap={2048:stats}; risks_by_cap={2048:risks}; prior_summaries={}
    for cap,root,signature,hashes in [(256,s['b'],plan['stage_b_signature'],plan['stage_b_model_sha256']),
                                    (1024,s['c'],plan['refinement_signature'],plan['refinement_model_sha256'])]:
        reference=root/'models'/model_id
        if sha256_file(reference/'manifest.json') != hashes[model_id]:
            raise ValueError('Learning-curve reference manifest changed')
        verify_folder(reference,signature); prior=json.loads((reference/'summary.json').read_text())
        if prior['evaluation_manifest_sha256'] != plan['stage_a_matrix_sha256'][pool]:
            raise ValueError('Learning-curve evaluation identity differs')
        parameters={**plan['rf_defaults_explicit'],**{k:v for k,v in plan['common_setting'].items() if k != 'id'},'random_state':42}
        if any(prior['model_parameters'][k] != v for k,v in parameters.items()):
            raise ValueError('Learning-curve reference RF parameters differ')
        if prior['feature_names'] != architecture['features'] or prior['target_definition'] != architecture['target']:
            raise ValueError('Learning-curve reference features or target differ')
        prior_summaries[cap]=prior
        cases_by_cap[cap]=pd.read_parquet(reference/'case_metrics.parquet')
        risks_by_cap[cap]=pd.read_parquet(reference/'date_mse.parquet')
    paired,comparison=compare_caps(cases_by_cap,risks_by_cap,model_id,list(cases.columns))
    for cap,prior in prior_summaries.items():
        if not np.isclose(comparison['rmse_'+str(cap)],prior['balanced_rmse'],rtol=1e-13,atol=1e-15):
            raise ValueError('Previous training-size point risk differs')
    paired.to_parquet(temp/'learning_curve_date_mse.parquet')
    stats.to_parquet(temp / 'case_metrics.parquet', index=False); risks.to_parquet(temp / 'date_mse.parquet'); coverage.to_parquet(temp / 'coverage.parquet')
    calendar = pd.to_datetime(risks.index); risk = risks[model_id]; season = (calendar.month % 12)//3
    summary = {'model_id': model_id, 'pool': pool, 'architecture': architecture_name, 'sampling_arm': arm,
               'setting': plan['common_setting']['id'], **score,
               'year_rmse': {str(y): float(np.sqrt(risk[calendar.year == y].mean())) for y in sorted(set(calendar.year))},
               'season_rmse': {name: float(np.sqrt(risk[season == i].mean())) for i, name in enumerate(['DJF', 'MAM', 'JJA', 'SON']) if (season == i).any()},
               'fit_seconds': fit_seconds, 'inference_seconds': inference_seconds, 'fit_threads': threads,
               'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'train_rows': len(y), 'eval_rows': len(ty), 'model_parameters': model.get_params(),
               'feature_names': architecture['features'], 'target_definition': architecture['target'],
               'training_manifest_sha256': training_hash, 'evaluation_manifest_sha256': plan['stage_a_matrix_sha256'][pool],
               'training_cap': 2048, 'seed': 42, 'learning_curve': comparison,
               'stage_b_reference_manifest_sha256': plan['stage_b_model_sha256'][model_id],
               'refinement_reference_manifest_sha256': plan['refinement_model_sha256'][model_id], 'exploratory_tuning': True,
               'production_selection': False, 'scientific_closure': False}
    bundle = {'model': model, 'metadata': {**summary, 'plan_signature': plan['signature'],
              'training_dates': plan['development_dates'], 'sampling_cap': 2048, 'minimum_native': 1,
              'training_weight': '(N_h/n_h)/N_date' if arm == 'enriched_ipw' else '1/n_date',
              'input_feature_indices': indices, 'input_feature_names': features, 'prediction_field': 'signed_orbit_grid_AOD550',
              'nominal_time_matching': True, 'environment': plan['environment']}}
    joblib.dump(bundle, temp / 'bundle.joblib', compress=3)
    restored = joblib.load(temp / 'bundle.joblib'); probe = np.unique(np.linspace(0, len(ty)-1, min(64, len(ty)), dtype=int))
    check = predict_factorial(restored['model'], tx[probe], tx[probe, cams], restored['metadata']['input_feature_indices'], restored['metadata']['target_definition'])
    if not np.allclose(check, prediction[probe], rtol=1e-12, atol=1e-12):
        raise ValueError('Saved bundle prediction differs')
    if sha256_file(training / 'manifest.json') != training_hash or sha256_file(evaluation / 'manifest.json') != plan['stage_a_matrix_sha256'][pool]:
        raise ValueError('Matrix manifest changed during fit')
    atomic_json(temp / 'summary.json', summary)
    atomic_json(temp / 'audit.json', {'state': 'passed', 'checks': {'training_source_verified': True,
                'same_evaluation_targets_all_arms': True, 'finite_signed_predictions_all_targets': True,
                'saved_bundle_matches': True, 'identical_case_and_date_populations_all_three_caps': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'model_id': model_id,
                                       'balanced_mse': score['balanced_mse']})


def bounded_jobs(function, tasks, workers, plan, out, callback):
    iterator = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, str(out))) as executor:
        pending = {}
        def refill():
            while len(pending) < workers:
                try:
                    task = next(iterator)
                except StopIteration:
                    return
                pending[executor.submit(function, task)] = task
        refill()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            try:
                for future in ready:
                    task = pending.pop(future); callback(task, future.result()); identity(plan)
            except Exception:
                for future in pending:
                    future.cancel()
                raise
            refill()



def seed_ready(plan):
    for name in ('refinement_source','seed_confirmation_source'):
        state=json.loads((PROJECT/plan[name]/'status.json').read_text())
        if state['state']=='failed':
            raise RuntimeError(name+' failed: '+state.get('error','unknown failure'))
    return state['state']=='complete_and_audited'


def freeze_fit_plan(plan,out):
    if plan['verification_subset'] or not seed_ready(plan):
        raise RuntimeError('Full audited seed confirmation required before learning-curve fits')
    identity(plan); seedroot=PROJECT/plan['seed_confirmation_source']
    registration=json.loads((seedroot/'registration.json').read_text())
    selected_plan=seeds.make_plan(registration)
    if selected_plan != json.loads((seedroot/'plan.json').read_text()):
        raise ValueError('Seed plan differs from completed-refinement selection')
    identity(selected_plan)
    summary=json.loads((seedroot/'summary.json').read_text()); audit=json.loads((seedroot/'completion_audit.json').read_text())
    if (audit['state']!='passed' or not all(audit['checks'].values()) or audit['summary_sha256']!=sha256_file(seedroot/'summary.json')
            or summary['state']!='complete' or summary['signature']!=selected_plan['signature']
            or summary['fits']!=selected_plan['fit_budget'] or summary['production_model_selected']):
        raise ValueError('Seed confirmation completion audit differs')
    candidates=selected_plan['candidates']; expected={p+'__'+c['architecture']+'__'+c['sampling_arm']+'__seed_'+str(seed)
        for c in candidates for p in POOLS for seed in selected_plan['pending_seeds']}
    if set(summary['model_manifest_sha256'])!=expected:
        raise ValueError('Seed model coverage differs')
    paths=[seedroot/n for n in ('plan.json','summary.json','completion_audit.json')]
    for name,digest in summary['output_sha256'].items():
        path=seedroot/name
        if sha256_file(path)!=digest:raise ValueError('Completed seed result changed')
        paths.append(path)
    for mid,digest in summary['model_manifest_sha256'].items():
        folder=seedroot/'models'/mid
        if sha256_file(folder/'manifest.json')!=digest:raise ValueError('Seed model manifest changed')
        verify_folder(folder,selected_plan['signature']); paths.append(folder/'manifest.json')
    cache=json.loads((out/'cache_audit.json').read_text())
    if cache['state']!='passed' or not all(cache['checks'].values()) or cache['training_days']!=5100 or cache['signature']!=plan['signature']:
        raise ValueError('Full 2048-row preparation required')
    for key,digest in cache['matrix_manifest_sha256'].items():
        folder=out/'matrices'/key
        if sha256_file(folder/'manifest.json')!=digest:raise ValueError('Learning matrix manifest changed')
        verify_folder(folder,plan['signature']); paths.append(folder/'manifest.json')
    paths.append(out/'cache_audit.json')
    final={**plan,'preparation_signature':plan['signature'],'candidates':candidates,'fit_budget':len(candidates),
           'refinement_model_sha256':selected_plan['refinement_model_sha256'],
           'learning_matrix_sha256':cache['matrix_manifest_sha256'],'seed_confirmation_plan_signature':selected_plan['signature'],
           'input_and_code_sha256':{**plan['input_and_code_sha256'],**selected_plan['input_and_code_sha256'],
               **{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    final.pop('signature'); final['signature']=seeds.signature(final)
    return final


def verify_completed(out):
    plan=json.loads((out/'fit_plan.json').read_text()); identity(plan)
    audit=json.loads((out/'completion_audit.json').read_text()); summary=json.loads((out/'summary.json').read_text())
    if audit['state']!='passed' or not all(audit['checks'].values()) or audit['summary_sha256']!=sha256_file(out/'summary.json'):
        raise ValueError('Learning-curve completion audit differs')
    for name,digest in summary['output_sha256'].items():
        if sha256_file(out/name)!=digest:raise ValueError('Completed learning-curve result changed')
    for mid,digest in summary['model_manifest_sha256'].items():
        if sha256_file(out/'models'/mid/'manifest.json')!=digest:raise ValueError('Completed learning-curve model changed')
        verify_folder(out/'models'/mid,plan['signature'])


def main(config,out,cache_workers=4,fit_workers=4,threads=8,prepare_only=False,dates=None):
    if not 1<=cache_workers<=4 or not 1<=fit_workers<=4 or not 1<=threads<=8:
        raise ValueError('Invalid concurrency')
    plan=make_plan(config,dates)
    if plan['verification_subset'] and not prepare_only:
        raise ValueError('Integration subsets cannot fit research models')
    out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Resume plan changed')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Unrelated output directory')
        else:atomic_json(out/'plan.json',plan)
        identity(plan)
        if (out/'completion_audit.json').exists():
            verify_completed(out); print('Completed learning curve verified.',flush=True); return
        for name in ('cache','matrices','models'):
            for path in (out/name).glob('.*.partial'):
                target=out/'incomplete'/(path.name+'.'+str(time.time_ns())); target.parent.mkdir(exist_ok=True); shutil.move(str(path),target)
        status={'state':'running','started_utc':now(),'training_days':len(plan['development_dates']),'tuning_days':len(plan['tuning_dates']),
                'training_cap':2048,'evaluation_cap':256,'fit_budget':None,'cache_workers':cache_workers,'fit_workers':fit_workers,
                'threads_per_fit':threads,'model_fits_completed':0,'model_fit_performed':False,
                'calibration_or_final_values_opened':False,'production_model_selected':False,'scientific_closure':False}
        def update(**kwargs):
            status.update(kwargs,updated_utc=now()); atomic_json(out/'status.json',status)
        update(stage='source_verification')
        try:
            evaluation=PROJECT/plan['stage_a_source']/'matrices/primary'; verify_folder(evaluation,plan['stage_a_signature'])
            complete={}
            for day in plan['development_dates']:
                if (out/'cache'/day).exists():complete[day]=verify_folder(out/'cache'/day,plan['signature'])
            update(stage='learning_curve_training_cache',cache_days_completed=len(complete),cache_days_total=len(plan['development_dates']))
            def day_done(day,record):
                complete[day]=record; update(cache_days_completed=len(complete),last_cache_day=day)
                if len(complete)%100==0 or len(complete)==len(plan['development_dates']):print(f'CACHE {len(complete)}/{len(plan["development_dates"])}',flush=True)
            bounded_jobs(prepare_day,[d for d in plan['development_dates'] if d not in complete],cache_workers,plan,out,day_done)
            update(stage='matrices'); matrices={}; tasks=[('primary',kind) for kind in ('natural','enriched')]
            for pool,kind in tasks:
                key=pool+'__'+kind
                if (out/'matrices'/key).exists():matrices[key]=verify_folder(out/'matrices'/key,plan['signature'])
            def matrix_done(task,record):
                key=task[0]+'__'+task[1]; matrices[key]=record; update(matrix_pools_completed=sorted(matrices)); print('MATRIX '+key+' ready',flush=True)
            bounded_jobs(pool_matrix,[t for t in tasks if t[0]+'__'+t[1] not in matrices],min(cache_workers,2),plan,out,matrix_done)
            cache={'state':'passed','signature':plan['signature'],'verification_subset':plan['verification_subset'],'training_days':len(complete),
                   'matrix_manifest_sha256':{key:sha256_file(out/'matrices'/key/'manifest.json') for key in matrices},
                   'checks':{'all_registered_dates':True,'matched_2048_budgets':True,'nested_1024_samples':True,
                             'equal_date_and_stratum_weights':True,'same_evaluation':True},'completed_utc':now()}
            if (out/'cache_audit.json').exists():
                if json.loads((out/'cache_audit.json').read_text())['matrix_manifest_sha256']!=cache['matrix_manifest_sha256']:raise ValueError('Cache audit changed')
            else:atomic_json(out/'cache_audit.json',cache)
            if prepare_only:update(state='prepared_and_audited',stage=None); return
            update(stage='waiting_for_completed_seed_confirmation'); deadline=time.monotonic()+86400
            while not seed_ready(plan):
                if time.monotonic()>=deadline:raise TimeoutError('Seed confirmation did not complete within 24 hours')
                time.sleep(30)
            fitted=freeze_fit_plan(plan,out)
            if (out/'fit_plan.json').exists():
                if json.loads((out/'fit_plan.json').read_text())!=fitted:raise ValueError('Fit plan changed')
            else:atomic_json(out/'fit_plan.json',fitted)
            tasks=[('primary',c['architecture'],c['sampling_arm'],threads) for c in fitted['candidates']]; models={}; remaining=[]
            for task in tasks:
                mid='__'.join(task[:3])
                if (out/'models'/mid).exists():models[mid]=verify_folder(out/'models'/mid,fitted['signature'])
                else:remaining.append(task)
            update(stage='learning_curve_fitting_and_tuning',fit_budget=len(tasks),model_fits_completed=len(models),model_fit_performed=True)
            def model_done(task,record):
                models[record['model_id']]=record; update(model_fits_completed=len(models),last_model=record['model_id'])
                print('MODEL '+record['model_id']+f' complete ({len(models)}/{len(tasks)})',flush=True)
            bounded_jobs(model_work,remaining,fit_workers,fitted,out,model_done)
            update(stage='completion_audit'); rows=[]; comparisons=[]; references={}
            for mid in sorted(models):
                verify_folder(out/'models'/mid,fitted['signature']); current=json.loads((out/'models'/mid/'summary.json').read_text())
                comparisons.append({'model_id':mid,'architecture':current['architecture'],'sampling_arm':current['sampling_arm'],**current['learning_curve']})
                rows.append({**current,'reused':False})
                for cap,name,sig in [(256,'stage_b_source',plan['stage_b_signature']),(1024,'refinement_source',plan['refinement_signature'])]:
                    folder=PROJECT/plan[name]/'models'/mid; verify_folder(folder,sig)
                    prior=json.loads((folder/'summary.json').read_text()); rows.append({**prior,'training_cap':cap,'seed':42,'reused':True})
                    references[mid+'__cap_'+str(cap)]={'path':str(folder.relative_to(PROJECT)),'manifest_sha256':sha256_file(folder/'manifest.json')}
            columns=['model_id','pool','architecture','sampling_arm','seed','training_cap','reused','balanced_mse','balanced_rmse','train_rows','eval_rows','fit_seconds','inference_seconds']
            scores=pd.DataFrame([{k:r[k] for k in columns} for r in rows]); validate_curve_scores(scores,fitted['candidates'])
            scores.to_parquet(out/'model_scores.parquet',index=False)
            pd.DataFrame(comparisons).to_parquet(out/'training_size_comparisons.parquet',index=False)
            atomic_json(out/'reused_models.json',references)
            verify_folder(evaluation,plan['stage_a_signature'])
            for key in matrices:verify_folder(out/'matrices'/key,plan['signature'])
            identity(fitted)
            outputs=['model_scores.parquet','training_size_comparisons.parquet','reused_models.json']
            atomic_json(out/'summary.json',{'state':'complete','signature':fitted['signature'],'preparation_signature':plan['signature'],
                'fits':len(models),'reused_models':len(references),'candidates':len(fitted['candidates']),'training_caps':[256,1024,2048],
                'model_manifest_sha256':{mid:sha256_file(out/'models'/mid/'manifest.json') for mid in sorted(models)},
                'output_sha256':{name:sha256_file(out/name) for name in outputs},'completed_utc':now(),
                'next_stage':'Minimum-five-native sensitivity and remaining registered experiments; not automatically launched.',
                'production_model_selected':False,'scientific_closure':False})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'complete_three_cap_scope':True,'same_targets_cases_and_dates':True,'nested_1024_rows':True,
                          'source_code_and_matrix_identity':True,'reused_existing_fits':True,'bundles_verified':True,
                          'candidate_selection_from_complete_refinement':True},'completed_utc':now(),'scientific_closure':False})
            update(state='complete_and_audited',stage=None,completed_utc=now())
        except Exception as exc:
            update(state='failed',error=str(exc)); raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True); parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--cache-workers',type=int,default=4); parser.add_argument('--fit-workers',type=int,default=4)
    parser.add_argument('--threads-per-fit',type=int,default=8); parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--development-dates',nargs='+'); args=parser.parse_args()
    main(args.config.resolve(),args.out_dir.resolve(),args.cache_workers,args.fit_workers,args.threads_per_fit,args.prepare_only,args.development_dates)
