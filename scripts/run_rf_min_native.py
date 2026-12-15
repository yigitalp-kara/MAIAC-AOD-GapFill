#!/usr/bin/env python3
"""Run the registered eight-fit minimum-five-native training sensitivity."""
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
from src.revision.rf_min_native import training_block, compare_native, validate_scores
from scripts import run_rf_learning_curve as curve
from scripts.run_rf_seed_confirmation import signature
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.prepare_tuning_target_samples import checked_input

STATE = {}



def make_plan(config, dates=None):
    design = json.loads(config.read_text())
    if (design['training_cap'], design['evaluation_cap'], design['training_minimum_native'],
            design['evaluation_minimum_native'], design['seed'], design['fit_budget'], design['sampling_arm']) != (1024,256,5,1,42,8,'natural'):
        raise ValueError('Unregistered minimum-native scope')
    if design['pools'] != list(POOLS) or design['anchors'] != list(ANCHORS):
        raise ValueError('Unregistered anchors or pools')
    # Reuse the independently verified source/environment admission of the queued curve.
    base = curve.make_plan(PROJECT/'config/rf_learning_curve_v1.json')
    croot = PROJECT/design['refinement_source']; lroot = PROJECT/design['learning_curve_source']
    if (base['refinement_source'] != design['refinement_source'] or base['protocol'] != design['protocol']
            or base['refinement_signature'] != design['expected_refinement_signature']):
        raise ValueError('Refinement source differs')
    if json.loads((lroot/'plan.json').read_text()) != base:
        raise ValueError('Queued learning-curve plan differs')
    protocol = json.loads((PROJECT/design['protocol']).read_text())
    if protocol['rf_search']['anchors'] != list(ANCHORS) or protocol['evaluation_sampling']['minimum_native_sensitivity'] != 5:
        raise ValueError('Registered sensitivity differs')
    summary = json.loads((croot/'summary.json').read_text()); audit = json.loads((croot/'completion_audit.json').read_text())
    if (summary['state'] != 'complete' or summary['fits'] != 64 or summary['signature'] != base['refinement_signature']
            or audit['state'] != 'passed' or not audit['checks'] or not all(audit['checks'].values())
            or audit['summary_sha256'] != sha256_file(croot/'summary.json')):
        raise ValueError('Complete audited refinement required')
    paths = [config, Path(__file__), PROJECT/'src/revision/rf_min_native.py', PROJECT/'tests/test_rf_min_native.py',
             PROJECT/'scripts/verify_rf_min_native_integration.py', lroot/'plan.json', croot/'summary.json', croot/'completion_audit.json']
    for name, digest in summary['output_sha256'].items():
        path = croot/name
        if sha256_file(path) != digest: raise ValueError('Refinement result changed')
        paths.append(path)
    refs = {}
    for pool in POOLS:
        for anchor in ANCHORS:
            mid = pool+'__'+anchor+'__natural'; path = croot/'models'/mid/'manifest.json'
            refs[mid] = summary['model_manifest_sha256'][mid]
            if sha256_file(path) != refs[mid]: raise ValueError('Natural anchor reference changed')
            paths.append(path)
    development = base['development_dates']
    if dates is not None:
        if not dates or len(dates) != len(set(dates)) or not set(dates) <= set(development):
            raise ValueError('Invalid integration development dates')
        development = sorted(dates)
    keys = ('stage_a_source','development_source','calendar_design','feature_names','architectures','common_setting',
            'rf_defaults_explicit','stage_a_signature','stage_a_matrix_sha256','tuning_dates','environment','refinement_signature')
    plan = {**design, **{k:base[k] for k in keys}, 'development_dates':development, 'verification_subset':dates is not None,
            'refinement_model_sha256':refs, 'learning_preparation_signature':base['signature'],
            'input_and_code_sha256':{**base['input_and_code_sha256'],
                **{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    plan['signature'] = signature(plan)
    return plan
def init(plan, output):
    global STATE
    with np.load(PROJECT / plan['calendar_design'] / 'spatial_masks.npz', allow_pickle=False) as z:
        primary = ~z['primary_excluded'].ravel()
        allowed = {'primary': primary, **{p: primary & ~z[p + '_excluded'].ravel() for p in POOLS[1:]}}
    source = PROJECT / plan['development_source']
    STATE = {'plan': plan, 'out': Path(output), 'allowed': allowed, 'source': source,
             'source_summary': json.loads((source / 'summary.json').read_text()),
             'a': PROJECT / plan['stage_a_source'], 'c': PROJECT / plan['refinement_source']}



def prepare_day(day):
    s = STATE; plan = s['plan']; folder = s['out']/'cache'/day; temp = folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Day already exists')
    src, record, digest = checked_input(s['source'], s['source_summary'], day, ['samples.parquet','sampling.json'])
    if not record['phase_eligible']: raise ValueError('Purged development date')
    prior = s['c']/'cache'/day; previous = verify_folder(prior, plan['refinement_signature'])
    if previous['development_manifest_sha256'] != digest: raise ValueError('Native sensitivity source differs')
    source = pd.read_parquet(src/'samples.parquet'); sampling = json.loads((src/'sampling.json').read_text())
    temp.mkdir(parents=True); counts = {}
    for pool in POOLS:
        block, meta = training_block(source, sampling, pool, s['allowed'][pool], plan['feature_names'], day)
        block.to_parquet(temp/(pool+'__natural.parquet'), index=False)
        meta['reference_n1_N'] = int(sampling['natural'][pool+'_n1']['N'])
        meta['reference_n1_n'] = min(1024, meta['reference_n1_N'])
        if meta['N'] > meta['reference_n1_N']: raise ValueError('N5 exceeds N1 population')
        counts[pool] = {'natural':meta}
    _, _, after = checked_input(s['source'], s['source_summary'], day, ['samples.parquet','sampling.json'])
    if after != digest: raise ValueError('Development source changed during preparation')
    atomic_json(temp/'audit.json', {'state':'passed','checks':{'source_identity':True,'original_n5_prefixes':True,
        'minimum_five_native_pixels':True,'geography_and_phase':True,'equal_date_weights':True}})
    return finish_folder(temp, folder, {'signature':plan['signature'],'date':day,'counts':counts,
        'development_manifest_sha256':digest,'refinement_cache_manifest_sha256':sha256_file(prior/'manifest.json')})
def pool_matrix(task):
    pool, kind = task; s = STATE; plan = s['plan']; key = pool + '__' + kind
    if pool not in POOLS or kind != 'natural':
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
                'verified_original_n5_reservoir_prefixes': True, 'persisted_equal_date_weights': True,
                'applicable_population_stratum_mass': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'pool': pool, 'kind': kind,
                                       'minimum_native': 5, 'training_cap': 1024, 'train_rows': total, 'training_days': len(counts)})


def model_work(task):
    pool, architecture_name, arm, threads = task
    s = STATE; plan = s['plan']
    if pool not in POOLS or architecture_name not in ANCHORS or arm != 'natural':
        raise ValueError('Unregistered native-sensitivity model')
    architecture = plan['architectures'][architecture_name]
    model_id = pool + '__' + architecture_name + '__' + arm
    folder = s['out'] / 'models' / model_id; temp = folder.with_name('.' + model_id + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Model already exists')
    evaluation = s['a'] / 'matrices' / pool
    if sha256_file(evaluation / 'manifest.json') != plan['stage_a_matrix_sha256'][pool]:
        raise ValueError('Evaluation matrix identity changed')
    kind = 'natural' if arm == 'natural' else 'enriched'
    training = s['out'] / 'matrices' / (pool + '__' + kind)
    verify_folder(training, plan['signature'])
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
    reference = s['c'] / 'models' / model_id
    if sha256_file(reference / 'manifest.json') != plan['refinement_model_sha256'][model_id]:
        raise ValueError('Refinement reference manifest changed')
    verify_folder(reference, plan['refinement_signature'])
    old_summary = json.loads((reference / 'summary.json').read_text())
    if old_summary['evaluation_manifest_sha256'] != plan['stage_a_matrix_sha256'][pool]:
        raise ValueError('Native-sensitivity comparison evaluation identity differs')
    parameters = {**plan['rf_defaults_explicit'], **{k:v for k,v in plan['common_setting'].items() if k != 'id'}, 'random_state':42}
    if any(old_summary['model_parameters'][k] != v for k,v in parameters.items()):
        raise ValueError('Reference RF parameters differ')
    if old_summary['feature_names'] != architecture['features'] or old_summary['target_definition'] != architecture['target'] or old_summary['training_cap'] != 1024:
        raise ValueError('Reference features/target/cap differ')
    paired, comparison = compare_native(stats, risks, pd.read_parquet(reference / 'case_metrics.parquet'),
                                               pd.read_parquet(reference / 'date_mse.parquet'), model_id, list(cases.columns))
    if not np.isclose(comparison['native_1_balanced_rmse'], old_summary['balanced_rmse'], rtol=1e-13, atol=1e-15):
        raise ValueError('Refinement point risk differs')
    paired.to_parquet(temp / 'native_sensitivity_date_mse.parquet')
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
               'training_cap': 1024, 'seed': 42, 'training_minimum_native': 5, 'evaluation_minimum_native': 1, 'native_comparison': comparison,
               'refinement_reference_manifest_sha256': plan['refinement_model_sha256'][model_id], 'exploratory_tuning': True,
               'production_selection': False, 'scientific_closure': False}
    bundle = {'model': model, 'metadata': {**summary, 'plan_signature': plan['signature'],
              'training_dates': plan['development_dates'], 'sampling_cap': 1024, 'minimum_native': 5,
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
                'saved_bundle_matches': True, 'identical_case_and_date_populations_to_n1_reference': True}})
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



def dependency_ready(plan):
    status = json.loads((PROJECT/plan['learning_curve_source']/'status.json').read_text())
    if status['state'] == 'failed': raise RuntimeError('Learning curve failed: '+status.get('error','unknown'))
    return status['state'] == 'complete_and_audited'


def admit_fits(plan, out):
    if plan['verification_subset'] or len(plan['development_dates']) != 5100 or not dependency_ready(plan):
        raise RuntimeError('Full preparation and audited learning curve required before fits')
    identity(plan); lroot = PROJECT/plan['learning_curve_source']; curve.verify_completed(lroot)
    summary = json.loads((lroot/'summary.json').read_text())
    fitted = json.loads((lroot/'fit_plan.json').read_text())
    expected = {'primary__'+c['architecture']+'__'+c['sampling_arm'] for c in fitted['candidates']}
    if (summary['state'] != 'complete' or summary['preparation_signature'] != plan['learning_preparation_signature']
            or fitted['preparation_signature'] != plan['learning_preparation_signature']
            or signature({k:v for k,v in fitted.items() if k != 'signature'}) != fitted['signature']
            or summary['signature'] != fitted['signature'] or not 2 <= len(expected) <= 4
            or summary['fits'] != len(expected) or set(summary['model_manifest_sha256']) != expected
            or summary['production_model_selected']):
        raise ValueError('Learning-curve dependency differs')
    cache = json.loads((out/'cache_audit.json').read_text())
    if (cache['state'] != 'passed' or not cache['checks'] or not all(cache['checks'].values())
            or cache['signature'] != plan['signature'] or cache['training_days'] != 5100 or cache['verification_subset']
            or set(cache['matrix_manifest_sha256']) != {p+'__natural' for p in POOLS}):
        raise ValueError('Full four-pool n5 preparation required')
    for key, digest in cache['matrix_manifest_sha256'].items():
        folder = out/'matrices'/key
        if sha256_file(folder/'manifest.json') != digest: raise ValueError('N5 matrix identity changed')
        verify_folder(folder, plan['signature'])
    for pool in POOLS:
        verify_folder(PROJECT/plan['stage_a_source']/'matrices'/pool, plan['stage_a_signature'])
    return {'state':'passed', 'plan_signature':plan['signature'], 'cache_audit_sha256':sha256_file(out/'cache_audit.json'),
            'learning_completion_audit_sha256':sha256_file(lroot/'completion_audit.json'),
            'learning_fit_plan_sha256':sha256_file(lroot/'fit_plan.json'),
            'dependency_used_for_resource_ordering_only':True}


def verify_completed(out):
    plan = json.loads((out/'plan.json').read_text()); identity(plan)
    audit = json.loads((out/'completion_audit.json').read_text()); summary = json.loads((out/'summary.json').read_text())
    if (audit['state'] != 'passed' or not audit['checks'] or not all(audit['checks'].values())
            or audit['summary_sha256'] != sha256_file(out/'summary.json') or summary['signature'] != plan['signature']
            or summary['state'] != 'complete' or summary['fits'] != 8 or summary['reused_models'] != 8):
        raise ValueError('Native sensitivity completion audit differs')
    expected = {p+'__'+a+'__natural' for p in POOLS for a in ANCHORS}
    if set(summary['model_manifest_sha256']) != expected: raise ValueError('Completed model scope differs')
    for name, digest in summary['output_sha256'].items():
        if sha256_file(out/name) != digest: raise ValueError('Completed native result changed')
    for mid, digest in summary['model_manifest_sha256'].items():
        if sha256_file(out/'models'/mid/'manifest.json') != digest: raise ValueError('Completed native model changed')
        verify_folder(out/'models'/mid, plan['signature'])
    validate_scores(pd.read_parquet(out/'model_scores.parquet'))


def main(config, out, cache_workers=4, fit_workers=4, threads=8, prepare_only=False, dates=None):
    if not 1 <= cache_workers <= 4 or not 1 <= fit_workers <= 4 or not 1 <= threads <= 8:
        raise ValueError('Invalid concurrency')
    plan = make_plan(config, dates)
    if plan['verification_subset'] and not prepare_only: raise ValueError('Integration subsets cannot fit research models')
    out.mkdir(parents=True, exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Resume plan changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json', plan)
        identity(plan)
        if (out/'completion_audit.json').exists(): verify_completed(out); return
        for name in ('cache','matrices','models'):
            for path in (out/name).glob('.*.partial'):
                dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path),dest)
        status = {'state':'running','started_utc':now(),'training_days':len(plan['development_dates']),
            'tuning_days':len(plan['tuning_dates']),'training_cap':1024,'evaluation_cap':256,
            'training_minimum_native':5,'evaluation_minimum_native':1,'fit_budget':8,'cache_workers':cache_workers,
            'fit_workers':fit_workers,'threads_per_fit':threads,'model_fits_completed':0,'model_fit_performed':False,
            'calibration_or_final_values_opened':False,'production_model_selected':False,'scientific_closure':False}
        def update(**kwargs):
            status.update(kwargs,updated_utc=now()); atomic_json(out/'status.json',status)
        update(stage='source_verification')
        try:
            for pool in POOLS: verify_folder(PROJECT/plan['stage_a_source']/'matrices'/pool,plan['stage_a_signature'])
            complete = {}
            for day in plan['development_dates']:
                if (out/'cache'/day).exists(): complete[day] = verify_folder(out/'cache'/day,plan['signature'])
            update(stage='minimum_native_training_cache',cache_days_completed=len(complete),cache_days_total=len(plan['development_dates']))
            def day_done(day, record):
                complete[day] = record; update(cache_days_completed=len(complete),last_cache_day=day)
                if len(complete)%100 == 0 or len(complete) == len(plan['development_dates']):
                    print(f'CACHE {len(complete)}/{len(plan["development_dates"])}',flush=True)
            bounded_jobs(prepare_day,[d for d in plan['development_dates'] if d not in complete],cache_workers,plan,out,day_done)
            update(stage='matrices'); matrices = {}; tasks = [(p,'natural') for p in POOLS]
            for pool,kind in tasks:
                key = pool+'__'+kind
                if (out/'matrices'/key).exists(): matrices[key] = verify_folder(out/'matrices'/key,plan['signature'])
            def matrix_done(task, record):
                key = task[0]+'__'+task[1]; matrices[key] = record; update(matrix_pools_completed=sorted(matrices))
                print('MATRIX '+key+' ready',flush=True)
            bounded_jobs(pool_matrix,[t for t in tasks if t[0]+'__'+t[1] not in matrices],cache_workers,plan,out,matrix_done)
            cache = {'state':'passed','signature':plan['signature'],'verification_subset':plan['verification_subset'],
                'training_days':len(complete),'matrix_manifest_sha256':{k:sha256_file(out/'matrices'/k/'manifest.json') for k in matrices},
                'checks':{'all_registered_dates':True,'original_n5_reservoirs':True,'minimum_five_native':True,
                    'equal_date_weights':True,'same_n1_evaluation':True},'completed_utc':now()}
            if (out/'cache_audit.json').exists():
                if json.loads((out/'cache_audit.json').read_text())['matrix_manifest_sha256'] != cache['matrix_manifest_sha256']:
                    raise ValueError('Cache audit changed')
            else: atomic_json(out/'cache_audit.json',cache)
            if prepare_only: update(state='prepared_and_audited',stage=None); return
            update(stage='waiting_for_completed_learning_curve'); deadline = time.monotonic()+86400
            while not dependency_ready(plan):
                if time.monotonic() >= deadline: raise TimeoutError('Learning curve did not complete within 24 hours')
                time.sleep(30)
            receipt = admit_fits(plan,out)
            if (out/'fit_admission.json').exists():
                if json.loads((out/'fit_admission.json').read_text()) != receipt: raise ValueError('Fit admission changed')
            else: atomic_json(out/'fit_admission.json',receipt)
            tasks = [(p,a,'natural',threads) for a in ANCHORS for p in POOLS]; models = {}; remaining = []
            for task in tasks:
                mid = '__'.join(task[:3])
                if (out/'models'/mid).exists(): models[mid] = verify_folder(out/'models'/mid,plan['signature'])
                else: remaining.append(task)
            update(stage='minimum_native_fitting_and_tuning',model_fits_completed=len(models),model_fit_performed=True)
            def model_done(task, record):
                models[record['model_id']] = record; update(model_fits_completed=len(models),last_model=record['model_id'])
                print('MODEL '+record['model_id']+f' complete ({len(models)}/8)',flush=True)
            bounded_jobs(model_work,remaining,fit_workers,plan,out,model_done)
            update(stage='completion_audit'); rows = []; comparisons = []; references = {}
            for mid in sorted(models):
                verify_folder(out/'models'/mid,plan['signature']); current = json.loads((out/'models'/mid/'summary.json').read_text())
                rows.append({**current,'reused':False})
                comparisons.append({'model_id':mid,'pool':current['pool'],'architecture':current['architecture'],**current['native_comparison']})
                folder = PROJECT/plan['refinement_source']/'models'/mid; verify_folder(folder,plan['refinement_signature'])
                prior = json.loads((folder/'summary.json').read_text())
                rows.append({**prior,'seed':42,'training_minimum_native':1,'evaluation_minimum_native':1,'reused':True})
                references[mid] = {'path':str(folder.relative_to(PROJECT)),'manifest_sha256':sha256_file(folder/'manifest.json')}
            columns = ['model_id','pool','architecture','sampling_arm','seed','training_cap','training_minimum_native',
                'evaluation_minimum_native','reused','balanced_mse','balanced_rmse','train_rows','eval_rows','fit_seconds','inference_seconds']
            scores = pd.DataFrame([{k:r[k] for k in columns} for r in rows]); validate_scores(scores)
            scores.to_parquet(out/'model_scores.parquet',index=False)
            pd.DataFrame(comparisons).to_parquet(out/'native_sensitivity_comparisons.parquet',index=False)
            atomic_json(out/'reused_models.json',references)
            for pool in POOLS: verify_folder(PROJECT/plan['stage_a_source']/'matrices'/pool,plan['stage_a_signature'])
            for key in matrices: verify_folder(out/'matrices'/key,plan['signature'])
            identity(plan)
            outputs = ['model_scores.parquet','native_sensitivity_comparisons.parquet','reused_models.json','fit_admission.json']
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'fits':8,'reused_models':8,
                'training_cap':1024,'training_minimum_native':[1,5],'evaluation_minimum_native':1,
                'model_manifest_sha256':{mid:sha256_file(out/'models'/mid/'manifest.json') for mid in models},
                'output_sha256':{name:sha256_file(out/name) for name in outputs},'completed_utc':now(),
                'production_model_selected':False,'scientific_closure':False,
                'next_stage':'Separate min5 evaluation populations, paired uncertainty and remaining registered experiments.'})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'both_anchors_four_pools':True,'same_evaluation_cases_and_dates':True,'own_n5_training_prefixes':True,
                    'reused_n1_references':True,'source_code_and_matrix_identity':True,'bundles_verified':True},
                'completed_utc':now(),'scientific_closure':False})
            verify_completed(out); update(state='complete_and_audited',stage=None,completed_utc=now())
        except Exception as exc:
            update(state='failed',error=str(exc)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True); parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--cache-workers',type=int,default=4); parser.add_argument('--fit-workers',type=int,default=4)
    parser.add_argument('--threads-per-fit',type=int,default=8); parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--development-dates',nargs='+'); args = parser.parse_args()
    main(args.config.resolve(),args.out_dir.resolve(),args.cache_workers,args.fit_workers,args.threads_per_fit,args.prepare_only,args.development_dates)
