#!/usr/bin/env python3
"""Run the registered 64-fit refinement with 1024 training rows per date."""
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
from src.revision.rf_refinement import verify_candidate_selection, refinement_blocks, verify_nested_rows, compare_training_sizes, rank_refinement
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.prepare_tuning_target_samples import checked_input

STATE = {}


def make_plan(config, dates=None):
    design = json.loads(config.read_text())
    protocol = json.loads((PROJECT / design['protocol']).read_text())
    if (design['training_cap'], design['evaluation_cap'], design['minimum_native'], design['fit_budget']) != (1024, 256, 1, 64):
        raise ValueError('Unregistered refinement budget')
    if design['pools'] != list(POOLS) or design['sampling_stage'] != 'tuning_refinement':
        raise ValueError('Unregistered refinement scope')
    broot = PROJECT / design['stage_b_source']
    bp = json.loads((broot / 'plan.json').read_text())
    audit = json.loads((broot / 'completion_audit.json').read_text())
    summary = json.loads((broot / 'summary.json').read_text())
    identity(bp)
    if audit['state'] != 'passed' or not all(audit['checks'].values()) or audit['summary_sha256'] != sha256_file(broot / 'summary.json'):
        raise ValueError('Stage B completion audit invalid')
    if summary['fits'] != 96 or summary['production_model_selected'] or bp['verification_subset'] or summary['signature'] != bp['signature']:
        raise ValueError('Stage B scope differs')
    for name in ('development_source', 'calendar_design', 'stage_a_source', 'protocol'):
        if design[name] != bp[name]:
            raise ValueError('Stage B source identity differs: ' + name)
    if bp['architectures'] != architectures(protocol) or bp['common_setting'] != summary['common_rf_setting']:
        raise ValueError('Model specification changed')
    if protocol['training_sampling']['daily_caps']['refinement'] != 1024 or bp['evaluation_cap'] != 256:
        raise ValueError('Protocol sampling size differs')
    for name, digest in summary['output_sha256'].items():
        if sha256_file(broot / name) != digest:
            raise ValueError('Stage B output changed: ' + name)
    _, selected = rank_factorial(pd.read_parquet(broot / 'model_scores.parquet'), bp['architectures'])
    recorded = json.loads((broot / 'refinement_candidates.json').read_text())
    selected = verify_candidate_selection(recorded['candidates'], selected)
    if recorded['training_cap'] != 1024 or recorded['fit_budget'] != 64 or recorded['pools'] != list(POOLS):
        raise ValueError('Registered candidate selection differs')
    development = bp['development_dates']
    if len(development) != 5100 or len(bp['tuning_dates']) != 1067:
        raise ValueError('Full stage B calendar required')
    if dates is not None:
        if not dates or len(dates) != len(set(dates)) or not set(dates) <= set(development):
            raise ValueError('Invalid integration dates')
        development = sorted(dates)
    source_plan = json.loads((PROJECT / design['development_source'] / 'plan.json').read_text())
    if source_plan['enriched_sampling']['stage_budgets']['tuning_refinement'] != 1024:
        raise ValueError('Source enrichment budget differs')
    paths = [config, Path(__file__), PROJECT / 'src/revision/rf_refinement.py']
    paths += [broot / n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'cache_audit.json',
                                 'model_scores.parquet', 'candidate_ranking.parquet', 'refinement_candidates.json')]
    for mid, digest in summary['model_manifest_sha256'].items():
        path = broot / 'models' / mid / 'manifest.json'
        if sha256_file(path) != digest:
            raise ValueError('Stage B model manifest changed')
        paths.append(path)
    environment = {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
                   'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'joblib': joblib.__version__}
    if environment != bp['environment']:
        raise ValueError('Stage B execution environment changed')
    plan = {**design, 'candidates': selected, 'development_dates': development, 'tuning_dates': bp['tuning_dates'],
            'verification_subset': dates is not None, 'feature_names': bp['feature_names'],
            'architectures': bp['architectures'], 'common_setting': bp['common_setting'],
            'rf_defaults_explicit': bp['rf_defaults_explicit'], 'seed': bp['seed'],
            'confirmation_seeds': protocol['rf_search']['confirmation_seeds'],
            'quota_weights': bp['quota_weights'], 'stage_a_signature': bp['stage_a_signature'],
            'stage_a_matrix_sha256': bp['stage_a_matrix_sha256'], 'stage_b_signature': bp['signature'],
            'stage_b_model_sha256': summary['model_manifest_sha256'], 'environment': environment,
            'input_and_code_sha256': {**bp['input_and_code_sha256'],
                                     **{str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def init(plan, output):
    global STATE
    with np.load(PROJECT / plan['calendar_design'] / 'spatial_masks.npz', allow_pickle=False) as z:
        primary = ~z['primary_excluded'].ravel()
        allowed = {'primary': primary, **{p: primary & ~z[p + '_excluded'].ravel() for p in POOLS[1:]}}
    source = PROJECT / plan['development_source']
    STATE = {'plan': plan, 'out': Path(output), 'allowed': allowed, 'source': source,
             'source_summary': json.loads((source / 'summary.json').read_text()),
             'a': PROJECT / plan['stage_a_source'], 'b': PROJECT / plan['stage_b_source']}


def prepare_day(day):
    s = STATE; plan = s['plan']; folder = s['out'] / 'cache' / day
    temp = folder.with_name('.' + day + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError('Day already exists')
    src, record, digest = checked_input(s['source'], s['source_summary'], day, ['samples.parquet', 'sampling.json'])
    if not record['phase_eligible']:
        raise ValueError('Purged development date')
    old_natural = s['a'] / 'cache/training' / day; old_enriched = s['b'] / 'cache' / day
    ar = verify_folder(old_natural, plan['stage_a_signature']); br = verify_folder(old_enriched, plan['stage_b_signature'])
    if ar['inputs']['development_manifest_sha256'] != digest or br['development_manifest_sha256'] != digest:
        raise ValueError('Screening/refinement upstream source differs')
    source = pd.read_parquet(src / 'samples.parquet'); sampling = json.loads((src / 'sampling.json').read_text())
    temp.mkdir(parents=True); counts = {}
    for pool in POOLS:
        natural, enriched, natural_meta, enriched_meta = refinement_blocks(
            source, sampling, pool, s['allowed'][pool], plan['feature_names'], day, plan['quota_weights'])
        verify_nested_rows(natural, enriched, pd.read_parquet(old_natural / (pool + '.parquet')),
                           pd.read_parquet(old_enriched / (pool + '.parquet')), pool, plan['feature_names'])
        natural.to_parquet(temp / (pool + '__natural.parquet'), index=False)
        enriched.to_parquet(temp / (pool + '__enriched.parquet'), index=False)
        counts[pool] = {'natural': natural_meta, 'enriched': enriched_meta}
    _, _, after = checked_input(s['source'], s['source_summary'], day, ['samples.parquet', 'sampling.json'])
    if after != digest:
        raise ValueError('Source changed during caching')
    atomic_json(temp / 'audit.json', {'state': 'passed', 'checks': {'source_identity': True, 'matched_budget_all_pools': True,
                'positive_stratum_inclusion': True, 'geography_and_phase': True, 'within_date_population_weights': True,
                'screening_rows_preserved_within_refinement': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'date': day, 'counts': counts,
                                       'development_manifest_sha256': digest,
                                       'screening_cache_manifest_sha256': {'natural': sha256_file(old_natural / 'manifest.json'),
                                                                         'enriched': sha256_file(old_enriched / 'manifest.json')}})


def pool_matrix(task):
    pool, kind = task; s = STATE; plan = s['plan']; key = pool + '__' + kind
    if kind not in ('natural', 'enriched'):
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
                                       'training_cap': 1024, 'train_rows': total, 'training_days': len(counts)})


def model_work(task):
    pool, architecture_name, arm, threads = task
    s = STATE; plan = s['plan']; architecture = plan['architectures'][architecture_name]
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
    reference = s['b'] / 'models' / model_id
    if sha256_file(reference / 'manifest.json') != plan['stage_b_model_sha256'][model_id]:
        raise ValueError('Stage B reference manifest changed')
    verify_folder(reference, plan['stage_b_signature'])
    old_summary = json.loads((reference / 'summary.json').read_text())
    if old_summary['evaluation_manifest_sha256'] != plan['stage_a_matrix_sha256'][pool]:
        raise ValueError('Training-size comparison evaluation identity differs')
    paired, comparison = compare_training_sizes(stats, risks, pd.read_parquet(reference / 'case_metrics.parquet'),
                                               pd.read_parquet(reference / 'date_mse.parquet'), model_id, list(cases.columns))
    if not np.isclose(comparison['stage_b_256_balanced_rmse'], old_summary['balanced_rmse'], rtol=1e-13, atol=1e-15):
        raise ValueError('Stage B point risk differs')
    paired.to_parquet(temp / 'training_size_date_mse.parquet')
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
               'training_cap': 1024, 'training_size_comparison': comparison,
               'stage_b_reference_manifest_sha256': plan['stage_b_model_sha256'][model_id], 'exploratory_tuning': True,
               'production_selection': False, 'scientific_closure': False}
    bundle = {'model': model, 'metadata': {**summary, 'plan_signature': plan['signature'],
              'training_dates': plan['development_dates'], 'sampling_cap': 1024, 'minimum_native': 1,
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
                'saved_bundle_matches': True, 'identical_case_and_date_populations_to_stage_b': True}})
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


def main(config, out, cache_workers, fit_workers, threads, prepare_only=False, dates=None):
    if not 1 <= cache_workers <= 8 or not 1 <= fit_workers <= 4 or not 1 <= threads <= 8:
        raise ValueError('Invalid concurrency')
    plan = make_plan(config, dates)
    if plan['verification_subset'] and not prepare_only:
        raise ValueError('Integration subsets cannot fit research models')
    out.mkdir(parents=True, exist_ok=True)
    with open(out / '.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'plan.json').exists():
            if json.loads((out / 'plan.json').read_text()) != plan:
                raise ValueError('Resume plan changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()):
            raise FileExistsError('Unrelated output directory')
        else:
            atomic_json(out / 'plan.json', plan)
        identity(plan)
        for root in ('cache', 'matrices', 'models'):
            for p in (out / root).glob('.*.partial'):
                destination = out / 'incomplete' / (p.name + '.' + str(time.time_ns()))
                destination.parent.mkdir(exist_ok=True); shutil.move(str(p), destination)
        if (out / 'completion_audit.json').exists():
            audit = json.loads((out / 'completion_audit.json').read_text())
            if audit['state'] != 'passed' or audit['summary_sha256'] != sha256_file(out / 'summary.json'):
                raise ValueError('Completion audit differs')
            summary = json.loads((out / 'summary.json').read_text())
            for name, digest in summary['output_sha256'].items():
                if sha256_file(out / name) != digest:
                    raise ValueError('Completed score table changed')
            for mid, digest in summary['model_manifest_sha256'].items():
                if sha256_file(out / 'models' / mid / 'manifest.json') != digest:
                    raise ValueError('Completed model manifest changed')
                verify_folder(out / 'models' / mid, plan['signature'])
            print('Completed refinement verified.', flush=True); return
        status = {'state': 'running', 'stage': 'source_verification', 'started_utc': now(), 'training_days': len(plan['development_dates']),
                  'tuning_days': len(plan['tuning_dates']), 'cache_workers': cache_workers, 'fit_workers': fit_workers,
                  'threads_per_fit': threads, 'fit_budget': 64, 'model_fits_completed': 0, 'model_fit_performed': False,
                  'common_rf_setting': plan['common_setting']['id'], 'calibration_or_final_values_opened': False, 'scientific_closure': False}
        def update(**kwargs):
            status.update(kwargs, updated_utc=now()); atomic_json(out / 'status.json', status)
        update()
        try:
            aroot = PROJECT / plan['stage_a_source']
            for pool in POOLS:
                verify_folder(aroot / 'matrices' / pool, plan['stage_a_signature'])
            complete = {}
            for day in plan['development_dates']:
                if (out / 'cache' / day).exists():
                    complete[day] = verify_folder(out / 'cache' / day, plan['signature'])
            update(stage='refinement_training_cache', cache_days_completed=len(complete), cache_days_total=len(plan['development_dates']))
            def day_done(day, record):
                complete[day] = record; update(cache_days_completed=len(complete), last_cache_day=day)
                if len(complete) % 50 == 0 or len(complete) == len(plan['development_dates']):
                    print(f'CACHE {len(complete)}/{len(plan["development_dates"])}', flush=True)
            bounded_jobs(prepare_day, [d for d in plan['development_dates'] if d not in complete], cache_workers, plan, out, day_done)

            update(stage='matrices'); matrices = {}
            matrix_tasks = [(p, k) for p in POOLS for k in ('natural', 'enriched')]
            for pool, kind in matrix_tasks:
                key = pool + '__' + kind
                if (out / 'matrices' / key).exists():
                    matrices[key] = verify_folder(out / 'matrices' / key, plan['signature'])
            def matrix_done(task, record):
                key = task[0] + '__' + task[1]
                matrices[key] = record; update(matrix_pools_completed=sorted(matrices)); print('MATRIX ' + key + ' ready', flush=True)
            bounded_jobs(pool_matrix, [task for task in matrix_tasks if task[0] + '__' + task[1] not in matrices],
                         min(cache_workers, 4), plan, out, matrix_done)
            cache_audit = {'state': 'passed', 'signature': plan['signature'], 'verification_subset': plan['verification_subset'],
                           'training_days': len(complete), 'matrix_manifest_sha256': {key: sha256_file(out / 'matrices' / key / 'manifest.json') for key in matrices},
                           'checks': {'all_registered_dates': True, 'equal_date_and_population_weights': True,
                                      'matched_natural_enriched_budgets': True, 'nested_screening_samples': True,
                                      'stage_a_evaluation_unchanged': True}, 'completed_utc': now()}
            if (out / 'cache_audit.json').exists():
                if json.loads((out / 'cache_audit.json').read_text())['matrix_manifest_sha256'] != cache_audit['matrix_manifest_sha256']:
                    raise ValueError('Cache audit changed')
            else:
                atomic_json(out / 'cache_audit.json', cache_audit)
            if prepare_only:
                update(state='prepared_and_audited', stage=None); return
            update(stage='rf_fitting_and_tuning', model_fit_performed=True); models = {}; remaining = []
            tasks = [(pool, c['architecture'], c['sampling_arm'], threads) for c in plan['candidates'] for pool in POOLS]
            for task in tasks:
                pool, name, arm, _ = task; mid = pool + '__' + name + '__' + arm
                if (out / 'models' / mid).exists():
                    models[mid] = verify_folder(out / 'models' / mid, plan['signature'])
                else:
                    remaining.append(task)
            update(model_fits_completed=len(models))
            def model_done(task, record):
                models[record['model_id']] = record; update(model_fits_completed=len(models), last_model=record['model_id'])
                print('MODEL ' + record['model_id'] + f' complete ({len(models)}/64)', flush=True)
            bounded_jobs(model_work, remaining, fit_workers, plan, out, model_done)
            update(stage='comparison_and_completion_audit'); summaries = []
            for mid in sorted(models):
                verify_folder(out / 'models' / mid, plan['signature'])
                summaries.append(json.loads((out / 'models' / mid / 'summary.json').read_text()))
            columns = ['model_id', 'pool', 'architecture', 'sampling_arm', 'setting', 'balanced_mse', 'balanced_rmse',
                       'fit_seconds', 'inference_seconds', 'train_rows', 'eval_rows']
            scores = pd.DataFrame([{k: row[k] for k in columns} for row in summaries])

            ranking, confirmation = rank_refinement(scores, plan['candidates'])
            old_ranking = pd.read_parquet(PROJECT / plan['stage_b_source'] / 'candidate_ranking.parquet').set_index(['architecture', 'sampling_arm'])
            ranking['stage_b_256_mean_four_context_mse'] = [float(old_ranking.loc[(r.architecture, r.sampling_arm), 'mean_four_context_mse']) for _, r in ranking.iterrows()]
            ranking['rmse_difference_1024_minus_256'] = ranking.balanced_rmse_four_contexts - np.sqrt(ranking.stage_b_256_mean_four_context_mse)
            for pool in POOLS:
                verify_folder(aroot / 'matrices' / pool, plan['stage_a_signature'])
            for key in matrices:
                verify_folder(out / 'matrices' / key, plan['signature'])
            scores.to_parquet(out / 'model_scores.parquet', index=False); ranking.to_parquet(out / 'candidate_ranking.parquet', index=False)
            comparisons = pd.DataFrame([{'model_id': row['model_id'], 'pool': row['pool'], 'architecture': row['architecture'],
                                        'sampling_arm': row['sampling_arm'], **row['training_size_comparison']} for row in summaries])
            if len(comparisons) != 64:
                raise ValueError('Incomplete training-size comparisons')
            comparisons.to_parquet(out / 'training_size_comparisons.parquet', index=False)
            atomic_json(out / 'confirmation_candidates.json', {'candidates': confirmation, 'training_cap': 1024,
                        'pools': list(POOLS), 'seeds': plan['confirmation_seeds'], 'existing_seed': plan['seed'],
                        'pending_seeds': [seed for seed in plan['confirmation_seeds'] if seed != plan['seed']],
                        'launched': False, 'production_selection': False})
            identity(plan)
            outputs = ['model_scores.parquet', 'candidate_ranking.parquet', 'training_size_comparisons.parquet', 'confirmation_candidates.json']
            atomic_json(out / 'summary.json', {'state': 'complete', 'signature': plan['signature'], 'fits': 64, 'candidates': 16,
                        'training_cap': 1024, 'evaluation_cap': 256, 'common_rf_setting': plan['common_setting'],
                        'model_manifest_sha256': {mid: sha256_file(out / 'models' / mid / 'manifest.json') for mid in sorted(models)},
                        'output_sha256': {f: sha256_file(out / f) for f in outputs}, 'completed_utc': now(),
                        'next_stage': 'Registered seed confirmation and learning curves; not automatically launched.',
                        'production_model_selected': False, 'scientific_closure': False})
            atomic_json(out / 'completion_audit.json', {'state': 'passed', 'summary_sha256': sha256_file(out / 'summary.json'),
                        'checks': {'all_64_models_and_bundles': True, 'all_16_registered_candidates_four_contexts': True,
                                   'nested_training_samples': True, 'shared_evaluation_unchanged': True,
                                   'persisted_weight_audits': True, 'all_64_paired_training_size_comparisons': True,
                                   'registered_confirmation_rule': True, 'source_code_identity': True},
                        'completed_utc': now(), 'scientific_closure': False})
            update(state='complete_and_audited', stage=None, completed_utc=now())
        except Exception as exc:
            update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cache-workers', type=int, default=8); parser.add_argument('--fit-workers', type=int, default=4)
    parser.add_argument('--threads-per-fit', type=int, default=8); parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--development-dates', nargs='+')
    args = parser.parse_args()
    main(args.config.resolve(), args.out_dir.resolve(), args.cache_workers, args.fit_workers, args.threads_per_fit,
         args.prepare_only, args.development_dates)
