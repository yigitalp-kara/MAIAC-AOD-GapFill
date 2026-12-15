#!/usr/bin/env python3
"""Evaluate the complete frozen spatial family on common tuning memberships."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file, LAT, LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_evaluation import (catalogue, identity_digest, IDENTITY_COLUMNS,
    temporal_reductions, membership_moments, score_family)
from scripts.prepare_tuning_target_samples import checked_input
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.run_rf_seed_confirmation import signature

STATE = {}
INTEGRATION = 'results/rebuild_2026_12_07/fusion_tuning_integration_v2'


def completed(root):
    s = json.loads((root/'summary.json').read_text()); a = json.loads((root/'completion_audit.json').read_text())
    if s['state'] != 'complete' or a['state'] != 'passed' or not all(a['checks'].values()) or a['summary_sha256'] != sha256_file(root/'summary.json'):
        raise ValueError('Complete audited source required: ' + str(root))
    return s


def make_plan(config, moments_only=False):
    design = json.loads(config.read_text()); contract = json.loads((PROJECT/design['numerical_contract']).read_text())
    if (design['phase'], design['window_minutes'], design['minimum_native'], design['evaluation_cap']) != ('tuning', 30, 1, 256):
        raise ValueError('Unregistered evaluation population')
    ir, gr = PROJECT/design['innovation_source'], PROJECT/design['gate_source']
    isum, gsum = completed(ir), completed(gr)
    ip, gp = json.loads((ir/'plan.json').read_text()), json.loads((gr/'plan.json').read_text())
    identity(ip); identity(gp)
    if ip['verification_subset'] or not isum['full_tuning_calendar'] or isum['days'] != 1067 or gsum['models'] != 12 or ip['dates'] != gp['tuning_dates']:
        raise ValueError('Full common calendar and models required')
    if any(ip[k] != contract[k] for k in contract) or any(gp[k] != contract[k] for k in ('rf_source', 'evaluation_source')):
        raise ValueError('Numerical contract changed')
    paths = [config, Path(__file__), PROJECT/design['numerical_contract']]
    paths += [PROJECT/p for p in ['src/revision/fusion_family.py', 'src/revision/fusion_evaluation.py',
        'src/revision/fusion_numerics.py', 'src/revision/balanced_statistics.py', 'src/revision/temporal_support.py',
        'tests/test_fusion_evaluation.py', 'scripts/verify_fusion_tuning_v2.py', 'tests/test_fusion_runner_v2.py']]
    for root in (ir, gr): paths += [root/n for n in ('plan.json', 'summary.json', 'completion_audit.json')]
    gate_verification = json.loads((gr/'independent_verification.json').read_text())
    if gate_verification['state'] != 'passed': raise ValueError('Independent gate verification missing')
    paths.append(gr/'independent_verification.json')
    recipes = catalogue(gp['candidates'])
    if len(recipes) != design['expected_recipes_per_pool']: raise ValueError('Recipe count differs')
    offsets = {}; cache_hashes = None
    for pool in design['pools']:
        mr = PROJECT/contract['evaluation_source']/'matrices'/pool
        mm = json.loads((mr/'manifest.json').read_text())
        for name in ('source_manifests.json', 'evaluation_identity.parquet', 'eval_X.npy', 'eval_y.npy'):
            if sha256_file(mr/name) != mm['output_sha256'][name]: raise ValueError('Evaluation matrix changed')
            paths.append(mr/name)
        manifests = json.loads((mr/'source_manifests.json').read_text())
        hashes = {d: manifests['evaluation/'+d] for d in ip['dates']}
        if cache_hashes is not None and hashes != cache_hashes: raise ValueError('Pool cache identities differ')
        cache_hashes = hashes
        frame = pd.read_parquet(mr/'evaluation_identity.parquet', columns=IDENTITY_COLUMNS+['matrix_row'])
        np.testing.assert_array_equal(frame.matrix_row, np.arange(len(frame)))
        if sorted(frame.date.unique()) != ip['dates']: raise ValueError('Matrix date coverage differs')
        offsets[pool] = {}; offset = 0
        for day, part in frame.groupby('date', sort=True):
            np.testing.assert_array_equal(part.matrix_row, np.arange(offset, offset+len(part)))
            offsets[pool][day] = dict(start=offset, rows=len(part), identity_sha256=identity_digest(part))
            offset += len(part)
        for candidate in gp['candidates']:
            mid = pool+'__'+candidate['architecture']+'__'+candidate['sampling_arm']
            for root, names, expected in [
                (gr/'models'/mid, ('tree_sd.npy', 'audit.json'), gsum['model_manifest_sha256'][mid]),
                (PROJECT/contract['rf_source']/'models'/mid, ('case_metrics.parquet', 'date_mse.parquet'),
                 json.loads((PROJECT/contract['rf_source']/'summary.json').read_text())['model_manifest_sha256'][mid])]:
                if sha256_file(root/'manifest.json') != expected: raise ValueError('Model manifest changed')
                manifest = json.loads((root/'manifest.json').read_text()); paths.append(root/'manifest.json')
                for name in names:
                    if sha256_file(root/name) != manifest['output_sha256'][name]: raise ValueError('Model input changed')
                    paths.append(root/name)
    if not moments_only:
        vr = PROJECT/INTEGRATION; vs = completed(vr); verification = json.loads((vr/'independent_verification.json').read_text())
        vp = json.loads((vr/'plan.json').read_text()); identity(vp)
        if not vp['moments_only'] or vs['fusion_scores_computed'] or vs['days'] != 3 or verification['state'] != 'passed' or not all(verification['checks'].values()):
            raise ValueError('Verified moments-only integration required before scoring')
        paths += [vr/n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'independent_verification.json')]
    plan = {**contract, **design, 'stage': 'complete_fusion_tuning', 'implementation_version': 2, 'moments_only': moments_only,
        'dates': design['integration_dates'] if moments_only else ip['dates'], 'verification_subset': moments_only,
        'recipes': recipes, 'candidates': gp['candidates'], 'models': gp['models'], 'feature_names': gp['feature_names'],
        'evaluation_offsets': offsets, 'evaluation_cache_manifest_sha256': cache_hashes,
        'source_signatures': {'innovations': ip['signature'], 'gates': gp['signature']},
        'input_and_code_sha256': {**ip['input_and_code_sha256'], **gp['input_and_code_sha256'],
            **{str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}}
    plan['signature'] = signature(plan)
    return plan


def init(plan, out):
    global STATE
    STATE = {'plan': plan, 'out': Path(out), 'arrays': {}, 'reference_cases': {}, 'reference_risks': {}}
    for key in ('target_source', 'mask_source', 'innovation_source'):
        root = PROJECT/plan[key]; STATE[key] = (root, json.loads((root/'summary.json').read_text()))
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z:
        STATE['allowed'] = support_pools(z)
    for pool in plan['pools']:
        mr = PROJECT/plan['evaluation_source']/'matrices'/pool
        STATE['arrays'][pool] = {'X': np.load(mr/'eval_X.npy', mmap_mode='r'), 'y': np.load(mr/'eval_y.npy', mmap_mode='r'),
                                 'backgrounds': {}, 'dispersions': {}}
        for c in plan['candidates']:
            base = c['architecture']+'__'+c['sampling_arm']; mid = pool+'__'+base; root = PROJECT/plan['rf_source']/'models'/mid
            STATE['arrays'][pool]['backgrounds'][base] = np.load(root/'predictions.npy', mmap_mode='r')
            STATE['arrays'][pool]['dispersions'][base] = np.load(PROJECT/plan['gate_source']/'models'/mid/'tree_sd.npy', mmap_mode='r')
            if not plan['moments_only']:
                STATE['reference_cases'][mid] = pd.read_parquet(root/'case_metrics.parquet').set_index(['date', 'case_id'])
                STATE['reference_risks'][mid] = pd.read_parquet(root/'date_mse.parquet')[mid]


def check_cache(plan, day):
    root = PROJECT/plan['evaluation_source']/'cache/evaluation'/day
    if sha256_file(root/'manifest.json') != plan['evaluation_cache_manifest_sha256'][day]: raise ValueError('Evaluation cache changed')
    manifest = json.loads((root/'manifest.json').read_text())
    for pool in plan['pools']:
        for suffix in ('targets', 'links', 'cases'):
            name = pool+'_'+suffix+'.parquet'
            if sha256_file(root/name) != manifest['output_sha256'][name]: raise ValueError('Evaluation cache data changed')
    return root



def validate_cases(cases, masks, day, pool):
    # Case-row order belongs to the cached membership table. Packed mask order
    # may differ; masks are joined by their unique case_id, never by position.
    if (len(cases) != 31 or cases.case_id.duplicated().any() or len(masks) != 31
            or set(cases.case_id) != set(masks) or not cases.date.eq(day).all()
            or not cases.pool.eq(pool).all()):
        raise ValueError('Case population differs')


def work(day):
    s = STATE; plan = s['plan']; start = time.monotonic(); folder = s['out']/'days'/day; temp = folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Day exists')
    sf, sr, sh = checked_input(*s['target_source'], day, ['targets.parquet', 'fragment_support.npz'])
    ir, im, ih = checked_input(*s['innovation_source'], day, ['innovations.parquet', 'audit.json'])
    mf, mm, mh = checked_input(*s['mask_source'], day, ['masks.npz'])
    if im['source_manifest_sha256'] != sh: raise ValueError('Innovation/source relation differs')
    frame = pd.read_parquet(sf/'targets.parquet', columns=['orbit_token', 'flat_grid_index', 'maiac_aod', 'observed_native_pixels', 'geometry_native_pixels'])
    innovations = pd.read_parquet(ir/'innovations.parquet')
    np.testing.assert_array_equal(innovations.source_row, np.arange(len(frame)))
    np.testing.assert_array_equal(innovations.innovation, frame.maiac_aod.to_numpy('f8')-innovations.cams_aod550.to_numpy('f8'))
    frame['cams_aod550'] = innovations.cams_aod550.to_numpy()
    with np.load(sf/'fragment_support.npz', allow_pickle=False) as z: tokens = z['tokens'].tolist()
    with np.load(mf/'masks.npz', allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(), z['masks']))
    selection, reduced = temporal_reductions(frame, tokens)
    cache = check_cache(plan, day); temp.mkdir(parents=True); details = {}; background_checks = 0
    for pool in plan['pools']:
        tick = time.monotonic()
        targets, links, cases = [pd.read_parquet(cache/(pool+'_'+name+'.parquet')) for name in ('targets', 'links', 'cases')]
        validate_cases(cases, masks, day, pool)
        offset = plan['evaluation_offsets'][pool][day]; lo, hi = offset['start'], offset['start']+offset['rows']
        if len(targets) != offset['rows'] or identity_digest(targets) != offset['identity_sha256']: raise ValueError('Target matrix identity differs')
        arrays = s['arrays'][pool]
        np.testing.assert_array_equal(targets[plan['feature_names']].to_numpy('f4'), arrays['X'][lo:hi])
        np.testing.assert_array_equal(targets.maiac_aod.to_numpy('f8'), arrays['y'][lo:hi])
        moments, info = membership_moments(targets, links, cases, masks, s['allowed'][pool], selection, reduced, LAT, LON)
        np.savez_compressed(temp/(pool+'_moments.npz'), **moments)
        if not plan['moments_only']:
            backgrounds = {k: v[lo:hi] for k, v in arrays['backgrounds'].items()}
            dispersions = {k: v[lo:hi] for k, v in arrays['dispersions'].items()}
            stats, risks, coverage, diagnostics = score_family(targets, links, cases, backgrounds, dispersions, moments, plan['recipes'], pool)
            for base in backgrounds:
                mid = pool+'__'+base; current = stats.loc[stats.model.eq(mid+'__background')].set_index('case_id')
                reference = s['reference_cases'][mid].loc[day].reindex(current.index)
                columns = ['target_rows', 'finite_predictions', 'weight_sum']+[c for c in reference if c.startswith('weighted_')]
                np.testing.assert_allclose(current[columns], reference[columns], rtol=1e-13, atol=1e-10)
                np.testing.assert_allclose(risks.loc[day, mid+'__background'], s['reference_risks'][mid].loc[day], rtol=1e-13, atol=1e-15)
                background_checks += 1
            stats.to_parquet(temp/(pool+'_case_metrics.parquet'), index=False)
            risks.to_parquet(temp/(pool+'_date_mse.parquet')); coverage.to_parquet(temp/(pool+'_coverage.parquet'))
            info['aggregation'] = diagnostics
        details[pool] = {**info, 'targets': len(targets), 'memberships': len(links), 'cases': len(cases), 'seconds': time.monotonic()-tick}
    checked_input(*s['target_source'], day, ['targets.parquet', 'fragment_support.npz'])
    checked_input(*s['innovation_source'], day, ['innovations.parquet', 'audit.json'])
    checked_input(*s['mask_source'], day, ['masks.npz']); check_cache(plan, day)
    atomic_json(temp/'audit.json', {'state': 'passed', 'checks': {'source_identity_before_after': True,
        'matrix_rows_features_targets_equal': True, 'complete_membership_and_case_scope': True,
        'all_independent_nearest_distances': True, 'all_fixed_background_scores_equal_or_not_scored': True},
        'background_reference_comparisons': background_checks, 'moments_only': plan['moments_only']})
    return finish_folder(temp, folder, {'signature': plan['signature'], 'date': day, 'details': details,
        'source_manifest_sha256': sh, 'innovation_manifest_sha256': ih, 'mask_manifest_sha256': mh,
        'source_complete': sr['source_complete'], 'seconds': time.monotonic()-start,
        'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'fusion_scores_computed': not plan['moments_only']})


def finalize(plan, out, records):
    artifacts = []; total_memberships = sum(r['details'][p]['memberships'] for r in records.values() for p in plan['pools'])
    if not plan['moments_only']:
        all_scores = []; pool_risks = []
        for pool in plan['pools']:
            risks = pd.concat([pd.read_parquet(out/'days'/d/(pool+'_date_mse.parquet')) for d in plan['dates']]).sort_index()
            expected = [pool+'__'+r['recipe'] for r in plan['recipes']]
            if risks.index.tolist() != plan['dates'] or risks.columns.tolist() != expected or not np.isfinite(risks.to_numpy()).all(): raise ValueError('Incomplete risk matrix')
            name = pool+'_date_mse.parquet'; risks.to_parquet(out/name); artifacts.append(name)
            table = pd.DataFrame({'model': expected, 'recipe': [r['recipe'] for r in plan['recipes']], 'pool': pool,
                'balanced_mse': risks.mean().to_numpy(), 'balanced_rmse': np.sqrt(risks.mean()).to_numpy()})
            calendar = pd.to_datetime(risks.index)
            for year in (2017, 2018, 2019): table[f'rmse_{year}'] = np.sqrt(risks.loc[calendar.year == year].mean()).to_numpy()
            for i, season in enumerate(('DJF', 'MAM', 'JJA', 'SON')): table['rmse_'+season] = np.sqrt(risks.loc[(calendar.month % 12)//3 == i].mean()).to_numpy()
            all_scores.append(table); pool_risks.append(risks.to_numpy())
        scores = pd.concat(all_scores, ignore_index=True); scores.to_parquet(out/'scores.parquet', index=False); artifacts.append('scores.parquet')
        four = np.mean(pool_risks, axis=0)
        pd.DataFrame(four, index=pd.Index(plan['dates'], name='date'), columns=[r['recipe'] for r in plan['recipes']]).to_parquet(out/'four_context_date_mse.parquet')
        ranking = pd.DataFrame(plan['recipes']); ranking['four_context_mse'] = four.mean(axis=0); ranking['four_context_rmse'] = np.sqrt(four.mean(axis=0))
        ranking.sort_values(['four_context_rmse', 'recipe']).to_parquet(out/'candidate_ranking.parquet', index=False)
        artifacts += ['four_context_date_mse.parquet', 'candidate_ranking.parquet']
    identity(plan)
    atomic_json(out/'summary.json', {'state': 'complete', 'signature': plan['signature'], 'days': len(records),
        'full_tuning_calendar': not plan['moments_only'], 'recipes_per_pool': len(plan['recipes']), 'pools': plan['pools'],
        'target_memberships': total_memberships, 'output_data_bytes': sum(r['output_data_bytes'] for r in records.values()),
        'day_manifest_sha256': {d: sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
        'output_sha256': {n: sha256_file(out/n) for n in artifacts}, 'fusion_scores_computed': not plan['moments_only'],
        'production_model_selected': False, 'scientific_closure': False, 'completed_utc': now()})
    atomic_json(out/'completion_audit.json', {'state': 'passed', 'summary_sha256': sha256_file(out/'summary.json'),
        'checks': {'all_requested_dates': True, 'all_day_manifests_and_audits': True, 'frozen_inputs_code_unchanged': True,
            'all_pools_recipes_or_moments_only': True, 'unchanged_background_references_or_not_scored': True,
            'all_membership_nearest_distances': True, 'no_calibration_final_or_production_selection': True},
        'completed_utc': now()})


def run(config, out, workers=8, moments_only=False, register_only=False):
    if not 1 <= workers <= 16: raise ValueError('Use one to sixteen workers')
    plan = make_plan(config, moments_only); out.mkdir(parents=True, exist_ok=True)
    with open(out/'.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Resume plan differs')
        elif any(p.name != '.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json', plan)
        if register_only:
            print(json.dumps({'registered': True, 'signature': plan['signature'], 'days': len(plan['dates']), 'moments_only': moments_only})); return
        records = {}
        for day in plan['dates']:
            folder = out/'days'/day
            if folder.exists():
                records[day] = verify_folder(folder, plan['signature']); a = json.loads((folder/'audit.json').read_text())
                if a['state'] != 'passed' or not all(a['checks'].values()): raise ValueError('Day audit failed')
        if (out/'completion_audit.json').exists():
            summary = completed(out)
            if len(records) != len(plan['dates']): raise ValueError('Completed dates missing')
            for d, h in summary['day_manifest_sha256'].items():
                if sha256_file(out/'days'/d/'manifest.json') != h: raise ValueError('Completed manifest changed')
            for n, h in summary['output_sha256'].items():
                if sha256_file(out/n) != h: raise ValueError('Completed result changed')
            print('Completed family reverified; outputs unchanged.'); return
        for path in (out/'days').glob('.*.partial'):
            dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path), dest)
        status = {'state': 'running', 'started_utc': now(), 'dates_total': len(plan['dates']), 'dates_completed': len(records),
            'workers': workers, 'moments_only': moments_only, 'recipes_per_pool': len(plan['recipes']),
            'model_fit_performed': False, 'calibration_or_final_values_opened': False, 'production_model_selected': False}
        def update(**kw): status.update(kw, updated_utc=now()); atomic_json(out/'status.json', status)
        update()
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, str(out))) as executor:
                pending = {executor.submit(work, d): d for d in plan['dates'] if d not in records}
                for future in as_completed(pending):
                    day = pending[future]; records[day] = future.result()
                    update(dates_completed=len(records), last_day=day, last_seconds=records[day]['seconds'])
                    print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}), {records[day]["seconds"]:.1f}s', flush=True)
            for day in plan['dates']:
                verify_folder(out/'days'/day, plan['signature'])
                a = json.loads((out/'days'/day/'audit.json').read_text())
                if a['state'] != 'passed' or not all(a['checks'].values()): raise ValueError('Day audit failed')
            finalize(plan, out, records); update(state='complete_and_audited', completed_utc=now())
        except Exception as exc:
            update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True); p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--moments-only', action='store_true'); p.add_argument('--register-only', action='store_true')
    args = p.parse_args(); run(args.config.resolve(), args.out_dir.resolve(), args.workers, args.moments_only, args.register_only)
