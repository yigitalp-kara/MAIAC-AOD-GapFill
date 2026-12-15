#!/usr/bin/env python3
"""Prepare and audit the registered full min5 evaluation population."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.tuning_min5_inputs import evaluation_block
from scripts.prepare_tuning_target_samples import checked_input
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder

STATE = {}
POOLS = ['primary', 'west', 'central', 'east']
SOURCES = {'sample_source': ['memberships.parquet', 'populations.parquet'],
           'feature_source': ['features.parquet'], 'distance_source': ['distances.parquet'],
           'mask_source': ['cases.parquet', 'masks.npz']}
ID_COLUMNS = ['date', 'target_id', 'orbit_token', 'flat_grid_index', 'observed_native_pixels',
              'geometry_native_pixels', 'cloudy_native_pixels', 'possible_cloud_native_pixels', 'platform_terra']


def make_plan(config, integration=False):
    design = json.loads(config.read_text()); protocol = json.loads((PROJECT/design['protocol']).read_text())
    if (design['minimum_native'], design['evaluation_cap'], design['pools'], design['support_windows_minutes']) != (5, 256, POOLS, [0, 10, 30]):
        raise ValueError('Unregistered min5 design')
    p = protocol['evaluation_sampling']
    if p['minimum_native_sensitivity'] != 5 or p['nested_caps_per_case'] != [256, 1024]: raise ValueError('Protocol differs')
    base = PROJECT/design['calendar_design']; calendar = pd.read_csv(base/'calendar.csv')
    dates = calendar.loc[calendar.phase.eq('tuning') & calendar.phase_eligible, 'date'].tolist()
    if len(dates) != 1067: raise ValueError('Full tuning calendar differs')
    if not set(design['integration_dates']) <= set(dates): raise ValueError('Invalid integration dates')
    reference = PROJECT/design['reference_source']; rp = json.loads((reference/'plan.json').read_text())
    ra = json.loads((reference/'completion_audit.json').read_text())
    if rp['signature'] != design['expected_reference_signature'] or ra['state'] != 'passed' or not all(ra['checks'].values()) or sha256_file(reference/'summary.json') != ra['summary_sha256']:
        raise ValueError('Reference not complete')
    paths = [config, Path(__file__), PROJECT/'scripts/verify_tuning_min5_inputs.py',
             PROJECT/'src/revision/tuning_min5_inputs.py', PROJECT/'tests/test_tuning_min5_inputs.py',
             PROJECT/'scripts/prepare_tuning_target_samples.py', PROJECT/'scripts/run_rf_stage_a.py',
             PROJECT/'src/revision/rf_stage_a.py', PROJECT/'src/revision/balanced_statistics.py',
             PROJECT/'src/revision/build_daily_features.py', PROJECT/'src/revision/tuning_masks.py',
             PROJECT/design['protocol'], base/'calendar.csv', base/'spatial_masks.npz']
    paths += [reference/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
    for key in SOURCES:
        root = PROJECT/design[key]; audit = json.loads((root/'completion_audit.json').read_text()); summary = json.loads((root/'summary.json').read_text())
        if audit['state'] != 'passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar'] or sha256_file(root/'summary.json') != audit['summary_sha256']:
            raise ValueError('Source not fully audited: '+key)
        if sorted(summary['day_manifest_sha256']) != dates: raise ValueError('Source calendar differs')
        if rp[key] != design[key]: raise ValueError('Source not identical to registered reference')
        paths += [root/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
    features = protocol['feature_sets']['derived_with_coordinates']
    if features != rp['feature_names'] or len(features) != 42: raise ValueError('Feature identity differs')
    if not integration:
        root = PROJECT/design['integration_source']; audit = json.loads((root/'independent_verification.json').read_text())
        ip = json.loads((root/'plan.json').read_text())
        if audit['state'] != 'passed' or not all(audit['checks'].values()) or audit['plan_signature'] != ip['signature'] or not ip['verification_subset'] or ip['dates'] != design['integration_dates']:
            raise ValueError('Independent integration verification required')
        identity(ip); completed(root, ip)
        paths += [root/n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'independent_verification.json')]
    plan = {**design, 'dates': design['integration_dates'] if integration else dates,
            'verification_subset': integration, 'feature_names': features,
            'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__},
            'input_and_code_sha256': {str(f.resolve().relative_to(PROJECT)): sha256_file(f) for f in paths}}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def init(plan, out):
    global STATE
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z:
        primary = ~z['primary_excluded'].ravel()
        allowed = {'primary': primary, **{p: primary & z[p+'_validation'].ravel() for p in POOLS[1:]}}
    STATE = {'plan': plan, 'out': Path(out), 'allowed': allowed,
             'sources': {k: (PROJECT/plan[k], json.loads((PROJECT/plan[k]/'summary.json').read_text())) for k in SOURCES}}


def checked_sources(day):
    folders = {}; records = {}; hashes = {}
    for key, names in SOURCES.items(): folders[key], records[key], hashes[key] = checked_input(*STATE['sources'][key], day, names)
    sample, feat, dist = [records[k] for k in ('sample_source', 'feature_source', 'distance_source')]
    if (feat['sample_manifest_sha256'] != hashes['sample_source'] or dist['sample_manifest_sha256'] != hashes['sample_source']
        or dist['membership_sha256'] != sample['output_sha256']['memberships.parquet']
        or sample['mask_manifest_sha256'] != hashes['mask_source'] or dist['mask_manifest_sha256'] != hashes['mask_source']
        or feat['source_manifest_sha256'] != sample['source_manifest_sha256'] or dist['source_manifest_sha256'] != sample['source_manifest_sha256']):
        raise ValueError('Source relational identity differs')
    return folders, records, hashes


def prepare_day(day):
    plan, out = STATE['plan'], STATE['out']; start = time.monotonic()
    folder = out/'cache/evaluation'/day; temp = folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Existing date')
    src, records, hashes = checked_sources(day); tables = {}
    for key, names in SOURCES.items():
        for name in names:
            if name.endswith('.parquet'): tables[name] = pd.read_parquet(src[key]/name)
    with np.load(src['mask_source']/'masks.npz', allow_pickle=False) as z:
        masks = {c: np.unpackbits(v, count=len(STATE['allowed']['primary']), bitorder='little').astype(bool) for c, v in zip(z['case_ids'].tolist(), z['masks'])}
    temp.mkdir(parents=True); counts = {}
    for pool in POOLS:
        targets, links, cases = evaluation_block(tables['features.parquet'], tables['memberships.parquet'],
            tables['populations.parquet'], tables['cases.parquet'], tables['distances.parquet'], pool,
            STATE['allowed'][pool], day, masks, plan['feature_names'])
        cases['source_complete'] = records['sample_source']['source_complete']
        for name, data in [('targets', targets), ('links', links), ('cases', cases)]:
            data.to_parquet(temp/f'{pool}_{name}.parquet', index=False)
            pd.testing.assert_frame_equal(data, pd.read_parquet(temp/f'{pool}_{name}.parquet'))
        counts[pool] = {'targets': len(targets), 'memberships': len(links), 'cases': len(cases), 'empty_cases': int(cases.N.eq(0).sum()),
                        'population_memberships': int(cases.N.sum())}
    _, _, after = checked_sources(day)
    if hashes != after: raise ValueError('Sources changed during preparation')
    atomic_json(temp/'audit.json', {'state': 'passed', 'checks': {'registered_min5_rank_population': True,
        'all_empty_cases_retained': True, 'target_geography_date_native_and_mask': True,
        'distance_membership_and_window_identity': True, 'source_identity_before_after': True, 'persisted_readback': True}})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'date': day, 'inputs': hashes,
        'counts': counts, 'seconds': time.monotonic()-start})


def pool_matrix(pool):
    plan, out = STATE['plan'], STATE['out']; folder = out/'matrices'/pool; temp = folder.with_name('.'+pool+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Existing matrix')
    records = {}; hashes = {}
    for day in plan['dates']:
        root = out/'cache/evaluation'/day; records[day] = verify_folder(root, plan['signature'])
        hashes[day] = sha256_file(root/'manifest.json')
    n = sum(r['counts'][pool]['targets'] for r in records.values()); temp.mkdir(parents=True)
    X = np.lib.format.open_memmap(temp/'eval_X.npy', mode='w+', dtype='f4', shape=(n, 42))
    y = np.lib.format.open_memmap(temp/'eval_y.npy', mode='w+', dtype='f8', shape=(n,))
    identities = []; all_links = []; all_cases = []; offsets = {}; position = case_position = 0
    for day in plan['dates']:
        root = out/'cache/evaluation'/day
        targets, links, cases = [pd.read_parquet(root/f'{pool}_{name}.parquet') for name in ('targets', 'links', 'cases')]
        count = len(targets); X[position:position+count] = targets[plan['feature_names']].to_numpy('f4'); y[position:position+count] = targets.maiac_aod.to_numpy('f8')
        ids = targets[ID_COLUMNS].copy(); ids['matrix_row'] = np.arange(position, position+count); identities.append(ids)
        links['date'] = day; links.eval_row += position; links.case_row += case_position
        all_links.append(links); all_cases.append(cases)
        offsets[day] = {'start': position, 'rows': count, 'case_start': case_position, 'cases': len(cases)}
        position += count; case_position += len(cases)
    if position != n: raise ValueError('Matrix row total differs')
    ids = pd.concat(identities, ignore_index=True); links = pd.concat(all_links, ignore_index=True); cases = pd.concat(all_cases, ignore_index=True)
    if ids.duplicated(['date', 'target_id']).any() or cases.duplicated(['date', 'case_id']).any(): raise ValueError('Duplicate matrix identity')
    qi, ci = links.eval_row.to_numpy(int), links.case_row.to_numpy(int)
    if not np.array_equal(np.bincount(ci, minlength=len(cases)), cases.n_256) or not np.array_equal(ids.date.to_numpy()[qi], cases.date.to_numpy()[ci]):
        raise ValueError('Cross-date matrix membership mismatch')
    for name, data in [('evaluation_identity', ids), ('links', links), ('cases', cases)]: data.to_parquet(temp/(name+'.parquet'), index=False)
    X.flush(); y.flush(); del X, y
    X = np.load(temp/'eval_X.npy', mmap_mode='r'); y = np.load(temp/'eval_y.npy', mmap_mode='r')
    for day in plan['dates']:
        o = offsets[day]; root = out/'cache/evaluation'/day
        if sha256_file(root/'manifest.json') != hashes[day]: raise ValueError('Daily cache changed')
        t = pd.read_parquet(root/f'{pool}_targets.parquet'); lo, hi = o['start'], o['start']+o['rows']
        np.testing.assert_array_equal(X[lo:hi], t[plan['feature_names']].to_numpy('f4'))
        np.testing.assert_array_equal(y[lo:hi], t.maiac_aod.to_numpy('f8'))
    atomic_json(temp/'date_offsets.json', offsets); atomic_json(temp/'source_manifests.json', hashes)
    atomic_json(temp/'audit.json', {'state': 'passed', 'checks': {'all_registered_dates': True,
        'all_daily_sources_verified': True, 'persisted_matrix_values': True, 'no_cross_date_links': True,
        'explicit_empty_cases': True, 'native_population_weights_unchanged': True}, 'model_scores_computed': False})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'pool': pool, 'eval_rows': n,
        'memberships': len(links), 'cases': len(cases), 'empty_cases': int(cases.N.eq(0).sum())})


def completed(out, plan):
    audit = json.loads((out/'completion_audit.json').read_text()); summary = json.loads((out/'summary.json').read_text())
    if audit['state'] != 'passed' or not all(audit['checks'].values()) or audit['summary_sha256'] != sha256_file(out/'summary.json') or summary['signature'] != plan['signature']:
        raise ValueError('Completion identity differs')
    if sorted(summary['day_manifest_sha256']) != plan['dates'] or set(summary['matrix_manifest_sha256']) != set(POOLS): raise ValueError('Incomplete calendar/pools')
    for day, digest in summary['day_manifest_sha256'].items():
        root = out/'cache/evaluation'/day
        if sha256_file(root/'manifest.json') != digest: raise ValueError('Day manifest changed')
        verify_folder(root, plan['signature'])
    for pool, digest in summary['matrix_manifest_sha256'].items():
        root = out/'matrices'/pool
        if sha256_file(root/'manifest.json') != digest: raise ValueError('Matrix manifest changed')
        verify_folder(root, plan['signature'])
    return summary


def jobs(fn, tasks, workers, plan, out, callback):
    iterator = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, str(out))) as executor:
        pending = {}
        def fill():
            while len(pending) < workers:
                try: task = next(iterator)
                except StopIteration: break
                pending[executor.submit(fn, task)] = task
        fill()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in ready:
                task = pending.pop(f); callback(task, f.result())
            fill()


def main(config, out, workers, integration=False, register_only=False, verify_after=False):
    if not 1 <= workers <= 16: raise ValueError('Invalid worker count')
    plan = make_plan(config, integration); out.mkdir(parents=True, exist_ok=True)
    with open(out/'.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Resume plan differs')
        elif any(f.name != '.run.lock' for f in out.iterdir()): raise FileExistsError('Unrelated output')
        else: atomic_json(out/'plan.json', plan)
        identity(plan)
        if register_only: print('Registered '+plan['signature'], flush=True); return
        if (out/'completion_audit.json').exists(): completed(out, plan); print('Completed inputs verified unchanged.', flush=True); return
        for stem in ('cache/evaluation', 'matrices'):
            for folder in (out/stem).glob('.*.partial'):
                archive = out/'incomplete'/(folder.name+'.'+str(time.time_ns())); archive.parent.mkdir(exist_ok=True); shutil.move(str(folder), archive)
        status = {'state': 'running', 'started_utc': now(), 'dates_total': len(plan['dates']), 'workers': workers,
            'minimum_native': 5, 'model_fit_performed': False, 'model_scores_computed': False,
            'calibration_or_final_values_opened': False, 'production_model_selected': False}
        def update(**kw): status.update(kw, updated_utc=now()); atomic_json(out/'status.json', status)
        try:
            done = {}
            for day in plan['dates']:
                folder = out/'cache/evaluation'/day
                if folder.exists(): done[day] = verify_folder(folder, plan['signature'])
            update(stage='daily_inputs', dates_completed=len(done))
            def day_done(day, record):
                done[day] = record; update(dates_completed=len(done), last_day=day)
                if len(done) % 25 == 0 or len(done) == len(plan['dates']): print(f'DAY {len(done)}/{len(plan["dates"])}', flush=True)
            jobs(prepare_day, [d for d in plan['dates'] if d not in done], workers, plan, out, day_done)
            identity(plan); matrices = {}; update(stage='matrices')
            for pool in POOLS:
                folder = out/'matrices'/pool
                if folder.exists(): matrices[pool] = verify_folder(folder, plan['signature'])
            def matrix_done(pool, record):
                matrices[pool] = record; update(matrix_pools_completed=sorted(matrices)); print('MATRIX '+pool, flush=True)
            jobs(pool_matrix, [p for p in POOLS if p not in matrices], min(workers, 4), plan, out, matrix_done)
            identity(plan)
            summary = {'state': 'complete', 'signature': plan['signature'], 'days': len(plan['dates']),
                'full_tuning_calendar': not integration, 'minimum_native': 5, 'pools': matrices,
                'day_manifest_sha256': {d: sha256_file(out/'cache/evaluation'/d/'manifest.json') for d in plan['dates']},
                'matrix_manifest_sha256': {p: sha256_file(out/'matrices'/p/'manifest.json') for p in POOLS},
                'model_fit_performed': False, 'model_scores_computed': False, 'scientific_closure': False, 'completed_utc': now()}
            atomic_json(out/'summary.json', summary)
            atomic_json(out/'completion_audit.json', {'state': 'passed', 'full_tuning_calendar': not integration,
                'summary_sha256': sha256_file(out/'summary.json'), 'checks': {'all_registered_dates_and_pools': True,
                'independent_min5_populations': True, 'persisted_features_targets_and_links': True,
                'all_three_support_windows_preserved': True, 'no_fits_or_model_scores': True, 'frozen_inputs_and_code': True}, 'completed_utc': now()})
            update(state='complete_and_audited', stage=None)
        except Exception as exc: update(state='failed', error=str(exc)); raise
    if verify_after:
        try:
            subprocess.run([sys.executable, str(PROJECT/'scripts/verify_tuning_min5_inputs.py'), '--out-dir', str(out)], check=True)
        except Exception as exc:
            status.update(state='independent_verification_failed', error=str(exc), updated_utc=now()); atomic_json(out/'status.json', status); raise
        status.update(state='complete_and_independently_verified', updated_utc=now()); atomic_json(out/'status.json', status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True); p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--integration', action='store_true'); p.add_argument('--register-only', action='store_true'); p.add_argument('--verify-after', action='store_true')
    a = p.parse_args(); main(a.config.resolve(), a.out_dir.resolve(), a.workers, a.integration, a.register_only, a.verify_after)
