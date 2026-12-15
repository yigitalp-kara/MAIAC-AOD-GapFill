#!/usr/bin/env python3
"""One-shot RF seed confirmation, gated on the completed 64-fit refinement."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_stage_a import POOLS, case_statistics, score_cases
from src.revision.rf_stage_b import fit_factorial, predict_factorial
from src.revision.rf_seed_confirmation import verified_candidates, paired_seed_risk, summarize_seeds
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder

STATE = {}


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def register(config):
    design = json.loads(config.read_text()); source = PROJECT / design['refinement_source']
    cp = json.loads((source / 'plan.json').read_text()); identity(cp)
    if cp['signature'] != design['expected_refinement_signature'] or cp['verification_subset']:
        raise ValueError('Unexpected refinement source')
    if signature({k: v for k, v in cp.items() if k != 'signature'}) != cp['signature']:
        raise ValueError('Refinement plan content differs from its signature')
    if (design['training_cap'], design['evaluation_cap'], design['minimum_native'], design['pools'],
            design['seeds'], design['existing_seed'], design['pending_seeds']) != (
                1024, 256, 1, list(POOLS), [42, 1729, 20261206], 42, [1729, 20261206]):
        raise ValueError('Unregistered seed experiment')
    protocol = json.loads((PROJECT / design['protocol']).read_text())
    if (cp['protocol'] != design['protocol'] or cp['seed'] != 42 or
            cp['confirmation_seeds'] != design['seeds'] or protocol['rf_search']['confirmation_seeds'] != design['seeds']):
        raise ValueError('Registered seed protocol differs')
    paths = [config, Path(__file__), PROJECT / 'src/revision/rf_seed_confirmation.py',
             PROJECT / 'tests/test_rf_seed_confirmation.py', source / 'plan.json']
    record = {'design': design, 'source_signature': cp['signature'],
              'input_and_code_sha256': {**cp['input_and_code_sha256'],
                  **{str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}}
    record['signature'] = signature(record)
    return record


def source_ready(source):
    status = json.loads((source / 'status.json').read_text())
    if status['state'] == 'failed':
        raise RuntimeError('Refinement failed: ' + status.get('error', 'unknown failure'))
    # The source writes the completion audit before changing its status. Both
    # are required, so no partially written ranking can activate this stage.
    if status['state'] == 'complete_and_audited' and not (source / 'completion_audit.json').is_file():
        raise ValueError('Completed refinement has no completion audit')
    return status['state'] == 'complete_and_audited'


def make_plan(registration):
    identity(registration); design = registration['design']; source = PROJECT / design['refinement_source']
    if not source_ready(source):
        raise RuntimeError('Complete audited refinement is required; partial results cannot select candidates')
    cp = json.loads((source / 'plan.json').read_text())
    audit = json.loads((source / 'completion_audit.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    cache = json.loads((source / 'cache_audit.json').read_text())
    if (audit['state'] != 'passed' or not audit['checks'] or not all(audit['checks'].values())
            or audit['summary_sha256'] != sha256_file(source / 'summary.json')):
        raise ValueError('Refinement completion audit invalid')
    if (summary['state'], summary['fits'], summary['candidates'], summary['signature'],
            summary['training_cap'], summary['evaluation_cap'], summary['production_model_selected']) != (
                'complete', 64, 16, cp['signature'], 1024, 256, False):
        raise ValueError('Refinement completion scope differs')
    if len(cp['development_dates']) != 5100 or len(cp['tuning_dates']) != 1067:
        raise ValueError('Full development and tuning calendars required')
    if summary['common_rf_setting'] != cp['common_setting']:
        raise ValueError('Common RF setting differs')
    if cache['state'] != 'passed' or not all(cache['checks'].values()) or cache['signature'] != cp['signature']:
        raise ValueError('Refinement matrices unaudited')
    environment = {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
                   'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'joblib': joblib.__version__}
    if environment != cp['environment']:
        raise ValueError('Refinement execution environment changed')
    paths = [source / n for n in ('summary.json', 'completion_audit.json', 'cache_audit.json')]
    for name, digest in summary['output_sha256'].items():
        path = source / name
        if sha256_file(path) != digest:
            raise ValueError('Refinement output changed: ' + name)
        paths.append(path)
    selected = verified_candidates(pd.read_parquet(source / 'model_scores.parquet'), cp['candidates'],
                                   json.loads((source / 'confirmation_candidates.json').read_text()))
    expected = {p + '__' + c['architecture'] + '__' + c['sampling_arm'] for c in cp['candidates'] for p in POOLS}
    if set(summary['model_manifest_sha256']) != expected:
        raise ValueError('Refinement model coverage differs')
    for mid, digest in summary['model_manifest_sha256'].items():
        path = source / 'models' / mid / 'manifest.json'
        if sha256_file(path) != digest:
            raise ValueError('Refinement model manifest changed')
        paths.append(path)
    expected_matrices = {p + '__' + k for p in POOLS for k in ('natural', 'enriched')}
    if set(cache['matrix_manifest_sha256']) != expected_matrices:
        raise ValueError('Refinement matrix coverage differs')
    for key, digest in cache['matrix_manifest_sha256'].items():
        path = source / 'matrices' / key / 'manifest.json'
        if sha256_file(path) != digest:
            raise ValueError('Training matrix manifest changed')
        paths.append(path)
    plan = {**design, 'registration_signature': registration['signature'], 'candidates': selected,
            'fit_budget': len(selected) * 4 * 2, 'reused_seed_42_models': len(selected) * 4,
            'refinement_signature': cp['signature'], 'refinement_model_sha256': summary['model_manifest_sha256'],
            'training_matrix_sha256': cache['matrix_manifest_sha256'], 'environment': environment,
            **{k: cp[k] for k in ('stage_a_source', 'stage_a_signature', 'stage_a_matrix_sha256', 'feature_names',
                 'architectures', 'common_setting', 'rf_defaults_explicit', 'development_dates', 'tuning_dates')},
            'input_and_code_sha256': {**registration['input_and_code_sha256'],
                 **{str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}}
    plan['signature'] = signature(plan)
    return plan


def init(plan, output):
    global STATE
    STATE = {'plan': plan, 'out': Path(output), 'source': PROJECT / plan['refinement_source'],
             'a': PROJECT / plan['stage_a_source']}


def verify_sources(plan):
    source = PROJECT / plan['refinement_source']; a = PROJECT / plan['stage_a_source']
    for pool in POOLS:
        verify_folder(a / 'matrices' / pool, plan['stage_a_signature'])
    for key in plan['training_matrix_sha256']:
        verify_folder(source / 'matrices' / key, plan['refinement_signature'])
    for c in plan['candidates']:
        for pool in POOLS:
            mid = pool + '__' + c['architecture'] + '__' + c['sampling_arm']
            verify_folder(source / 'models' / mid, plan['refinement_signature'])
            row = json.loads((source / 'models' / mid / 'summary.json').read_text())
            kind = 'natural' if c['sampling_arm'] == 'natural' else 'enriched'
            if (row['model_parameters']['random_state'] != 42 or row['training_cap'] != 1024 or
                    row['training_manifest_sha256'] != plan['training_matrix_sha256'][pool + '__' + kind] or
                    row['evaluation_manifest_sha256'] != plan['stage_a_matrix_sha256'][pool]):
                raise ValueError('Reused seed 42 model sources differ')
            params = {**plan['rf_defaults_explicit'],
                      **{k: v for k, v in plan['common_setting'].items() if k != 'id'}, 'random_state': 42}
            if any(row['model_parameters'][k] != v for k, v in params.items()):
                raise ValueError('Reused seed 42 RF parameters differ')
            spec = plan['architectures'][c['architecture']]
            if row['feature_names'] != spec['features'] or row['target_definition'] != spec['target']:
                raise ValueError('Reused seed 42 feature/target specification differs')
    identity(plan)


def model_work(task):
    pool, name, arm, seed, threads = task; s = STATE; plan = s['plan']
    if seed not in plan['pending_seeds']:
        raise ValueError('Unregistered new seed')
    architecture = plan['architectures'][name]; base_id = pool + '__' + name + '__' + arm
    mid = base_id + '__seed_' + str(seed); folder = s['out'] / 'models' / mid
    temp = folder.with_name('.' + mid + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Model already exists')
    kind = 'natural' if arm == 'natural' else 'enriched'; key = pool + '__' + kind
    training = s['source'] / 'matrices' / key; evaluation = s['a'] / 'matrices' / pool
    reference = s['source'] / 'models' / base_id
    expected_hashes = {training: plan['training_matrix_sha256'][key],
                       evaluation: plan['stage_a_matrix_sha256'][pool], reference: plan['refinement_model_sha256'][base_id]}
    for path, digest in expected_hashes.items():
        if sha256_file(path / 'manifest.json') != digest:
            raise ValueError('Model input manifest changed')
    verify_folder(training, plan['refinement_signature']); verify_folder(reference, plan['refinement_signature'])
    features = plan['feature_names']; cams = features.index('cams_aod550')
    weight_file = {'natural': 'train_weight.npy', 'enriched': 'weight_enriched.npy', 'enriched_ipw': 'weight_ipw.npy'}[arm]
    X = np.load(training / 'train_X.npy', mmap_mode='r'); y = np.load(training / 'train_y.npy', mmap_mode='r')
    weights = np.load(training / weight_file, mmap_mode='r')
    temp.mkdir(parents=True); start = time.monotonic()
    model, indices = fit_factorial(X, y, X[:, cams], weights, features, architecture, plan['common_setting'],
                                  plan['rf_defaults_explicit'], seed, threads)
    fit_seconds = time.monotonic() - start
    tx = np.load(evaluation / 'eval_X.npy', mmap_mode='r'); ty = np.load(evaluation / 'eval_y.npy', mmap_mode='r')
    prediction = np.lib.format.open_memmap(temp / 'predictions.npy', mode='w+', dtype='f8', shape=(len(ty),))
    start = time.monotonic()
    for i in range(0, len(ty), 65536):
        prediction[i:i+65536] = predict_factorial(model, tx[i:i+65536], tx[i:i+65536, cams], indices, architecture['target'])
    prediction.flush(); inference_seconds = time.monotonic() - start
    cases = pd.read_parquet(evaluation / 'cases.parquet'); links = pd.read_parquet(evaluation / 'links.parquet')
    stats = case_statistics(ty, prediction, links, cases, mid); score, risks, coverage = score_cases(stats, mid)
    paired, comparison = paired_seed_risk(stats, risks, pd.read_parquet(reference / 'case_metrics.parquet'),
        pd.read_parquet(reference / 'date_mse.parquet'), mid, base_id, seed, list(cases.columns))
    old = json.loads((reference / 'summary.json').read_text())
    if not np.isclose(comparison['seed_42_balanced_rmse'], old['balanced_rmse'], rtol=1e-13, atol=1e-15):
        raise ValueError('Seed 42 point risk differs')
    if old['evaluation_manifest_sha256'] != expected_hashes[evaluation] or old['training_manifest_sha256'] != expected_hashes[training]:
        raise ValueError('Seed 42 comparison matrices differ')
    paired.to_parquet(temp / 'paired_seed_date_mse.parquet')
    stats.to_parquet(temp / 'case_metrics.parquet', index=False); risks.to_parquet(temp / 'date_mse.parquet')
    coverage.to_parquet(temp / 'coverage.parquet')
    summary = {'model_id': mid, 'reference_model_id': base_id, 'pool': pool, 'architecture': name, 'sampling_arm': arm,
               'seed': seed, 'setting': plan['common_setting']['id'], **score, 'seed_comparison': comparison,
               'fit_seconds': fit_seconds, 'inference_seconds': inference_seconds, 'fit_threads': threads,
               'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'train_rows': len(y), 'eval_rows': len(ty), 'model_parameters': model.get_params(),
               'feature_names': architecture['features'], 'target_definition': architecture['target'],
               'training_manifest_sha256': expected_hashes[training], 'evaluation_manifest_sha256': expected_hashes[evaluation],
               'seed_42_manifest_sha256': expected_hashes[reference], 'training_cap': 1024,
               'exploratory_tuning': True, 'production_selection': False, 'scientific_closure': False}
    bundle = {'model': model, 'metadata': {**summary, 'plan_signature': plan['signature'],
              'training_dates': plan['development_dates'], 'sampling_cap': 1024, 'minimum_native': 1,
              'training_weight': '(N_h/n_h)/N_date' if arm == 'enriched_ipw' else '1/n_date',
              'input_feature_indices': indices, 'input_feature_names': features, 'prediction_field': 'signed_orbit_grid_AOD550',
              'nominal_time_matching': True, 'environment': plan['environment']}}
    joblib.dump(bundle, temp / 'bundle.joblib', compress=3); restored = joblib.load(temp / 'bundle.joblib')
    probe = np.unique(np.linspace(0, len(ty)-1, min(64, len(ty)), dtype=int))
    check = predict_factorial(restored['model'], tx[probe], tx[probe, cams], indices, architecture['target'])
    if not np.allclose(check, prediction[probe], rtol=1e-12, atol=1e-12):
        raise ValueError('Saved bundle prediction differs')
    for path, digest in expected_hashes.items():
        if sha256_file(path / 'manifest.json') != digest:
            raise ValueError('Source manifest changed during fit')
    atomic_json(temp / 'summary.json', summary)
    atomic_json(temp / 'audit.json', {'state': 'passed', 'checks': {'same_training_rows_and_weights': True,
        'same_evaluation_cases_and_dates': True, 'finite_signed_predictions': True, 'saved_bundle_matches': True,
        'registered_seed_only_change': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'model_id': mid, 'balanced_mse': score['balanced_mse']})


def run_models(tasks, workers, plan, out, callback):
    iterator = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, str(out))) as executor:
        pending = {}
        def fill():
            while len(pending) < workers:
                try:
                    task = next(iterator)
                except StopIteration:
                    return
                pending[executor.submit(model_work, task)] = task
        fill()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            try:
                for future in ready:
                    task = pending.pop(future); callback(task, future.result()); identity(plan)
            except Exception:
                for future in pending:
                    future.cancel()
                raise
            fill()


def main(config, out, workers=4, threads=8, wait_for_refinement=False, prepare_only=False):
    if not 1 <= workers <= 4 or not 1 <= threads <= 8:
        raise ValueError('Invalid concurrency')
    registration = register(config); out.mkdir(parents=True, exist_ok=True)
    with open(out / '.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'registration.json').exists():
            if json.loads((out / 'registration.json').read_text()) != registration:
                raise ValueError('Registered continuation changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()):
            raise FileExistsError('Unrelated output directory')
        else:
            atomic_json(out / 'registration.json', registration)
        status = {'state': 'running', 'started_utc': now(), 'fit_workers': workers, 'threads_per_fit': threads,
                  'model_fits_completed': 0, 'model_fit_performed': False, 'calibration_or_final_values_opened': False,
                  'production_model_selected': False, 'scientific_closure': False}
        def update(**kwargs):
            status.update(kwargs, updated_utc=now()); atomic_json(out / 'status.json', status)
        try:
            source = PROJECT / registration['design']['refinement_source']; deadline = time.monotonic() + 86400
            update(stage='waiting_for_completed_refinement')
            while not source_ready(source):
                if not wait_for_refinement:
                    raise RuntimeError('Complete audited refinement is required; partial results cannot select candidates')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Refinement did not complete within the 24-hour continuation window')
                # This is a background batch dependency wait, not a recurring task.
                time.sleep(30)
            plan = make_plan(registration); update(stage='source_verification', fit_budget=plan['fit_budget'],
                reused_seed_42_models=plan['reused_seed_42_models'], candidates=plan['candidates'])
            if (out / 'plan.json').exists():
                if json.loads((out / 'plan.json').read_text()) != plan:
                    raise ValueError('Resume plan changed')
            else:
                atomic_json(out / 'plan.json', plan)
            verify_sources(plan)
            if (out / 'completion_audit.json').exists():
                audit = json.loads((out / 'completion_audit.json').read_text())
                if audit['state'] != 'passed' or not all(audit['checks'].values()) or audit['summary_sha256'] != sha256_file(out / 'summary.json'):
                    raise ValueError('Completion audit differs')
                summary = json.loads((out / 'summary.json').read_text())
                for name, digest in summary['output_sha256'].items():
                    if sha256_file(out / name) != digest:
                        raise ValueError('Completed seed table changed')
                for mid, digest in summary['model_manifest_sha256'].items():
                    if sha256_file(out / 'models' / mid / 'manifest.json') != digest:
                        raise ValueError('Completed seed model changed')
                    verify_folder(out / 'models' / mid, plan['signature'])
                update(state='complete_and_audited', stage=None, model_fits_completed=plan['fit_budget'], model_fit_performed=True)
                return
            if prepare_only:
                update(state='prepared_and_audited', stage=None); return
            for partial in (out / 'models').glob('.*.partial'):
                target = out / 'incomplete' / (partial.name + '.' + str(time.time_ns()))
                target.parent.mkdir(exist_ok=True); shutil.move(str(partial), target)
            tasks = [(p, c['architecture'], c['sampling_arm'], seed, threads)
                     for c in plan['candidates'] for seed in plan['pending_seeds'] for p in POOLS]
            models = {}; remaining = []
            for task in tasks:
                pool, name, arm, seed, _ = task; mid = pool + '__' + name + '__' + arm + '__seed_' + str(seed)
                if (out / 'models' / mid).exists():
                    models[mid] = verify_folder(out / 'models' / mid, plan['signature'])
                else:
                    remaining.append(task)
            update(stage='seed_fitting_and_tuning', model_fits_completed=len(models), model_fit_performed=True)
            def done(task, record):
                models[record['model_id']] = record; update(model_fits_completed=len(models), last_model=record['model_id'])
                print('MODEL ' + record['model_id'] + f' complete ({len(models)}/{plan["fit_budget"]})', flush=True)
            run_models(remaining, workers, plan, out, done)
            update(stage='completion_audit'); rows = []; references = {}
            for c in plan['candidates']:
                for p in POOLS:
                    mid = p + '__' + c['architecture'] + '__' + c['sampling_arm']
                    path = source / 'models' / mid; row = json.loads((path / 'summary.json').read_text())
                    rows.append({**row, 'seed': 42, 'reused': True})
                    references[mid] = {'path': str(path.relative_to(PROJECT)), 'manifest_sha256': sha256_file(path / 'manifest.json')}
            for mid in sorted(models):
                verify_folder(out / 'models' / mid, plan['signature'])
                rows.append({**json.loads((out / 'models' / mid / 'summary.json').read_text()), 'reused': False})
            columns = ['model_id', 'pool', 'architecture', 'sampling_arm', 'seed', 'reused', 'balanced_mse', 'balanced_rmse',
                       'fit_seconds', 'inference_seconds', 'train_rows', 'eval_rows']
            scores = pd.DataFrame([{k: row[k] for k in columns} for row in rows])
            contexts, sensitivity = summarize_seeds(scores, plan['candidates'])
            verify_sources(plan)
            scores.to_parquet(out / 'model_scores.parquet', index=False)
            contexts.to_parquet(out / 'seed_context_scores.parquet', index=False)
            sensitivity.to_parquet(out / 'seed_sensitivity.parquet', index=False)
            atomic_json(out / 'reused_seed_42.json', references)
            outputs = ['model_scores.parquet', 'seed_context_scores.parquet', 'seed_sensitivity.parquet', 'reused_seed_42.json']
            atomic_json(out / 'summary.json', {'state': 'complete', 'signature': plan['signature'], 'fits': len(models),
                'reused_seed_42_models': len(references), 'candidates': len(plan['candidates']), 'seeds': plan['seeds'],
                'model_manifest_sha256': {mid: sha256_file(out / 'models' / mid / 'manifest.json') for mid in sorted(models)},
                'output_sha256': {name: sha256_file(out / name) for name in outputs}, 'completed_utc': now(),
                'ensemble_prediction_metric': False, 'production_model_selected': False, 'scientific_closure': False,
                'next_stage': 'Registered learning curves and minimum-five-native sensitivity; not automatically launched.'})
            atomic_json(out / 'completion_audit.json', {'state': 'passed', 'summary_sha256': sha256_file(out / 'summary.json'),
                'checks': {'complete_registered_candidate_seed_pool_scope': True, 'seed_42_reused_by_verified_reference': True,
                    'unchanged_training_and_evaluation_matrices': True, 'saved_bundles_verified': True,
                    'paired_case_and_date_populations': True, 'all_seeds_reported_without_selection': True,
                    'source_and_code_identity': True}, 'completed_utc': now(), 'scientific_closure': False})
            update(state='complete_and_audited', stage=None, completed_utc=now())
        except Exception as exc:
            update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--fit-workers', type=int, default=4); parser.add_argument('--threads-per-fit', type=int, default=8)
    parser.add_argument('--wait-for-refinement', action='store_true'); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    main(args.config.resolve(), args.out_dir.resolve(), args.fit_workers, args.threads_per_fit,
         args.wait_for_refinement, args.prepare_only)
