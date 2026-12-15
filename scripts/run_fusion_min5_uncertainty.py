#!/usr/bin/env python3
"""Audit native5 fusion and RF on identical targets, then perform paired inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.fusion_min5_uncertainty import (POOLS, catalogue, contrast_catalogue, fusion_id, audit_case_risks, append_contexts, unchanged_background_id)
from scripts.run_rf_min5_uncertainty import independent
from src.revision.rf_paired_uncertainty import draw_indices, bootstrap_risks, interval_tables, validate_calendar
from scripts.run_rf_stage_a import identity, verify_folder, finish_folder
from scripts.run_rf_seed_confirmation import signature
STATE = {}


def table_digest(frame):
    return hashlib.sha256(frame.to_json(orient='records', double_precision=15).encode()).hexdigest()


def require_completion(root, expected_signature):
    if not (root/'completion_audit.json').exists(): raise ValueError('Full source completion required')
    s = json.loads((root/'summary.json').read_text()); a = json.loads((root/'completion_audit.json').read_text())
    if s['state'] != 'complete' or s['signature'] != expected_signature or a['state'] != 'passed' or not a['checks'] or not all(a['checks'].values()) or a['summary_sha256'] != sha256_file(root/'summary.json'):
        raise ValueError('Source completion identity/checks differ')
    for name, digest in s['output_sha256'].items():
        if sha256_file(root/name) != digest: raise ValueError('Completed source output changed')
    return s


def make_plan(config):
    design = json.loads(config.read_text()); fr = PROJECT/design['fusion_source']; rr = PROJECT/design['rf_source']
    fp = json.loads((fr/'plan.json').read_text()); rp = json.loads((rr/'plan.json').read_text())
    if fp['signature'] != design['fusion_signature'] or rp['signature'] != design['rf_signature'] or fp['moments_only'] or fp['verification_subset']:
        raise ValueError('Full registered source plans required')
    for p in (fp, rp):
        if signature({k: v for k, v in p.items() if k != 'signature'}) != p['signature']: raise ValueError('Source plan hash differs')
        identity(p)
    if fp['dates'] != rp['dates'] or len(fp['dates']) != 1067 or len(fp['recipes']) != 900:
        raise ValueError('Full common date/recipe scope required')
    validate_calendar(fp['dates'])
    if len(design['preflight_dates']) != 3 or len(set(design['preflight_dates'])) != 3 or not set(design['preflight_dates']) <= set(fp['dates']):
        raise ValueError('Three distinct in-scope preflight dates required')
    if (design['repetitions'], design['seed'], design['block_days'], design['methods']) != (5000, 20261206, 28, rp['methods']): raise ValueError('Resampling protocol differs')
    if (design['expected_days'], design['recipes_per_pool'], design['external_references_per_context']) != (1067, 900, 20): raise ValueError('Declared scope differs')
    if (fp['minimum_native'], fp['evaluation_cap'], fp['window_minutes'], rp['evaluation_minimum_native'], rp['evaluation_cap']) != (5,256,30,5,256):
        raise ValueError('Same native5 target/support scope required')
    if fp['evaluation_source'] != rp['inputs_source'] or fp['evaluation_signature'] != rp['inputs_signature'] or fp['rf_source'] != rp['evaluation_source']:
        raise ValueError('Fusion and RF must use identical native5 inputs and predictions')
    if (design['evaluation_minimum_native'],design['evaluation_cap'],design['window_minutes']) != (5,256,30):
        raise ValueError('Declared native5 scope differs')
    fs = require_completion(fr, fp['signature']); rs = require_completion(rr, rp['signature'])
    independent(fr, fp); independent(rr, rp)
    if fs['days'] != 1067 or not fs['full_tuning_calendar'] or not fs['fusion_scores_computed'] or rs['input_results'] != 80:
        raise ValueError('Complete independently verified sources required')
    rfmeta = pd.read_parquet(rr/'catalogue.parquet'); meta = catalogue(fp['recipes'], rfmeta); contrasts = contrast_catalogue(fp['recipes'], meta)
    if len(meta) != 4600 or len(contrasts) != 130470: raise ValueError('Incomplete fixed comparison scope')
    paths = [config, Path(__file__), PROJECT/'src/revision/fusion_min5_uncertainty.py', PROJECT/'tests/test_fusion_min5_uncertainty.py',
        PROJECT/'src/revision/fusion_uncertainty.py', PROJECT/'scripts/run_rf_min5_uncertainty.py',
        PROJECT/'scripts/verify_fusion_min5_uncertainty.py', PROJECT/'src/revision/rf_paired_uncertainty.py',
        PROJECT/'src/revision/balanced_statistics.py', fr/'plan.json', fr/'summary.json', fr/'completion_audit.json', fr/'independent_verification.json', rr/'plan.json', rr/'summary.json',
        rr/'completion_audit.json', rr/'independent_verification.json', rr/'catalogue.parquet', rr/'date_mse.parquet']
    for method in design['methods']:
        folder = rr/'methods'/method
        if sha256_file(folder/'manifest.json') != rs['method_manifest_sha256'][method]: raise ValueError('RF resampling manifest changed')
        verify_folder(folder, rp['signature'])
        paths += [folder/'manifest.json', folder/'date_indices.npy']
    plan = {**design, 'dates': fp['dates'], 'recipes': fp['recipes'], 'pools': list(POOLS),
        'catalogue_records_sha256': table_digest(meta), 'contrast_records_sha256': table_digest(contrasts),
        'reported_results': len(meta), 'contrasts': len(contrasts), 'external_result_ids': meta.loc[meta.kind.ne('fusion'), 'result_id'].tolist(),
        'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__},
        'input_and_code_sha256': {**fp['input_and_code_sha256'], **rp['input_and_code_sha256'],
            **{str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}}}
    plan['signature'] = signature(plan)
    return plan, meta, contrasts


def init(plan, out):
    global STATE
    fp = json.loads((PROJECT/plan['fusion_source']/'plan.json').read_text())
    external = pd.read_parquet(PROJECT/plan['rf_source']/'date_mse.parquet').loc[:, plan['external_result_ids']]
    STATE = {'plan': plan, 'source_plan': fp, 'out': Path(out), 'external': external}


def checked_day(plan, day):
    root = PROJECT/plan['fusion_source']/'days'/day
    manifest = json.loads((root/'manifest.json').read_text()); digest = sha256_file(root/'manifest.json')
    if manifest['signature'] != plan['fusion_signature'] or manifest['date'] != day or not manifest['fusion_scores_computed']: raise ValueError('Source day identity differs')
    names = ['audit.json']+[p+'_'+n+'.parquet' for p in POOLS for n in ('case_metrics', 'date_mse', 'coverage')]
    for name in names:
        if sha256_file(root/name) != manifest['output_sha256'][name]: raise ValueError('Source day data changed: '+name)
    a = json.loads((root/'audit.json').read_text())
    if a['state'] != 'passed' or not all(a['checks'].values()) or a['moments_only'] or a['background_reference_comparisons'] != 12:
        raise ValueError('Source day audit incomplete')
    return root, digest


def audit_day(day):
    s = STATE; plan = s['plan']; fp = s['source_plan']; start = time.monotonic()
    dest = s['out']/'days'/day; temp = dest.with_name('.'+day+'.partial')
    if dest.exists() or temp.exists(): raise FileExistsError('Audited date already exists')
    root, digest = checked_day(plan, day); cache = PROJECT/fp['evaluation_source']/'cache/evaluation'/day
    if sha256_file(cache/'manifest.json') != fp['evaluation_cache_manifest_sha256'][day]: raise ValueError('Canonical cache manifest changed')
    cm = json.loads((cache/'manifest.json').read_text()); blocks = []; covers = []; details = {}
    for pool in POOLS:
        name = pool+'_cases.parquet'
        if sha256_file(cache/name) != cm['output_sha256'][name]: raise ValueError('Canonical populations changed')
        canonical = pd.read_parquet(cache/name); stats = pd.read_parquet(root/(pool+'_case_metrics.parquet'))
        expected = [pool+'__'+r['recipe'] for r in plan['recipes']]
        risks, coverage, diagnostics = audit_case_risks(stats, canonical, expected,
            pd.read_parquet(root/(pool+'_date_mse.parquet')), pd.read_parquet(root/(pool+'_coverage.parquet')))
        for r in plan['recipes']:
            if r['branch'] != 'background': continue
            rid = unchanged_background_id(r, pool)
            if rid not in plan['external_result_ids']: raise ValueError('Exact native1-trained background reference missing')
            np.testing.assert_allclose(risks.iloc[0][pool+'__'+r['recipe']], s['external'].loc[day, rid], rtol=1e-13, atol=1e-15)
        risks.columns = [fusion_id(r['recipe'], pool) for r in plan['recipes']]
        blocks.append(risks); covers.append(coverage.reset_index().assign(pool=pool)); details[pool] = diagnostics
    checked_day(plan, day)
    if sha256_file(root/'manifest.json') != digest: raise ValueError('Source changed during audit')
    temp.mkdir(parents=True); pd.concat(blocks, axis=1).to_parquet(temp/'date_mse.parquet')
    pd.concat(covers, ignore_index=True).to_parquet(temp/'coverage.parquet', index=False)
    atomic_json(temp/'audit.json', {'state': 'passed', 'checks': {'consumed_files_before_after': True,
        'all_3600_by_31_canonical_cases': True, 'identical_targets_counts_weights': True,
        'recomputed_balanced_date_risks': True, 'all_12_existing_rf_reference_risks': True}, 'details': details})
    return finish_folder(temp, dest, {'signature': plan['signature'], 'date': day, 'source_manifest_sha256': digest,
        'seconds': time.monotonic()-start, 'confidence_intervals_computed': False})


def independent_preflight(plan, out):
    compared = 0
    for day in plan['preflight_dates']:
        cached = pd.read_parquet(out/'days'/day/'date_mse.parquet')
        for pool in POOLS:
            cases = pd.read_parquet(PROJECT/plan['fusion_source']/'days'/day/(pool+'_case_metrics.parquet'))
            # Independent group loops: case ratios, equal present arms, no use of
            # the production balanced_date_mse implementation.
            for model, group in cases.groupby('model', sort=True):
                means = []
                for arm in ('calendar', 'weather'):
                    g = group[(group.arm == arm) & (group.target_rows > 0)]
                    if len(g): means.append(float(np.mean(g.weighted_sse.to_numpy()/g.weight_sum.to_numpy())))
                rid = fusion_id(model[len(pool)+2:], pool)
                np.testing.assert_allclose(cached.loc[day, rid], sum(means)/len(means), rtol=1e-13, atol=1e-15)
                compared += 1
    return {'state': 'passed', 'verified_utc': now(), 'plan_signature': plan['signature'], 'dates': plan['preflight_dates'],
        'independent_date_values': compared, 'confidence_intervals_computed': False,
        'checks': {'all_recipes_and_contexts': True, 'independent_case_arm_date_arithmetic': True, 'unchanged_rf_risks': True}}


def assemble(plan, out, records, meta):
    fr = PROJECT/plan['fusion_source']; fs = require_completion(fr, plan['fusion_signature'])
    if fs['days'] != 1067 or not fs['full_tuning_calendar'] or fs['production_model_selected']: raise ValueError('Full fusion scope differs')
    blocks = []
    for day in plan['dates']:
        folder = out/'days'/day; record = verify_folder(folder, plan['signature'])
        if record['source_manifest_sha256'] != fs['day_manifest_sha256'][day] or sha256_file(fr/'days'/day/'manifest.json') != record['source_manifest_sha256']:
            raise ValueError('Final source/date cache relation differs')
        checked_day(plan, day)
        blocks.append(pd.read_parquet(folder/'date_mse.parquet'))
    raw = pd.concat(blocks).sort_index()
    for pool in POOLS:
        source = pd.read_parquet(fr/(pool+'_date_mse.parquet'))
        if source.index.tolist() != plan['dates']: raise ValueError('Source date coverage differs')
        expected = raw[[fusion_id(r['recipe'], pool) for r in plan['recipes']]]
        np.testing.assert_allclose(source.to_numpy(), expected.to_numpy(), rtol=1e-13, atol=1e-15)
        if source.columns.tolist() != [pool+'__'+r['recipe'] for r in plan['recipes']]: raise ValueError('Source recipe order differs')
    external = pd.read_parquet(PROJECT/plan['rf_source']/'date_mse.parquet').loc[:, plan['external_result_ids']]
    risks = append_contexts(raw, plan['recipes'], external, meta, plan['dates'])
    four = risks[[fusion_id(r['recipe'], 'four_contexts') for r in plan['recipes']]]
    source_four = pd.read_parquet(fr/'four_context_date_mse.parquet')
    if source_four.index.tolist() != plan['dates'] or source_four.columns.tolist() != [r['recipe'] for r in plan['recipes']]: raise ValueError('Four-context source identity differs')
    np.testing.assert_allclose(four, source_four, rtol=1e-13, atol=1e-15)
    ranking = pd.read_parquet(fr/'candidate_ranking.parquet').set_index('recipe')
    if len(ranking) != 900 or ranking.index.has_duplicates: raise ValueError('Ranking scope differs')
    np.testing.assert_allclose(ranking.loc[[r['recipe'] for r in plan['recipes']], 'four_context_mse'], four.mean().to_numpy(), rtol=1e-13, atol=1e-15)
    source_scores = pd.read_parquet(fr/'scores.parquet').set_index('model')
    for pool in POOLS:
        ids = [pool+'__'+r['recipe'] for r in plan['recipes']]
        expected = risks[[fusion_id(r['recipe'], pool) for r in plan['recipes']]].mean().to_numpy()
        np.testing.assert_allclose(source_scores.loc[ids, 'balanced_mse'], expected, rtol=1e-13, atol=1e-15)
    receipt = {'source_summary_sha256': sha256_file(fr/'summary.json'), 'source_completion_sha256': sha256_file(fr/'completion_audit.json'),
        'source_signature': plan['fusion_signature'], 'source_output_sha256': fs['output_sha256'], 'days': 1067,
        'day_manifest_sha256': fs['day_manifest_sha256'], 'state': 'passed'}
    return risks, receipt


def verify_completed(plan, out):
    summary = require_completion(out, plan['signature'])
    if summary['reported_results'] != 4600 or summary['contrasts'] != 130470 or summary['dates'] != 1067: raise ValueError('Completed scope differs')
    source = require_completion(PROJECT/plan['fusion_source'], plan['fusion_signature'])
    receipt = json.loads((out/'source_completion_receipt.json').read_text())
    if receipt['source_summary_sha256'] != sha256_file(PROJECT/plan['fusion_source']/'summary.json'): raise ValueError('Source completion receipt changed')
    for day, digest in summary['day_manifest_sha256'].items():
        folder = out/'days'/day
        if sha256_file(folder/'manifest.json') != digest: raise ValueError('Audit cache manifest changed')
        record = verify_folder(folder, plan['signature'])
        if record['source_manifest_sha256'] != source['day_manifest_sha256'][day]: raise ValueError('Source/audit date identity differs')
    for method, digest in summary['method_manifest_sha256'].items():
        folder = out/'methods'/method
        if sha256_file(folder/'manifest.json') != digest: raise ValueError('Bootstrap manifest changed')
        verify_folder(folder, plan['signature'])


def run(config, out, workers=4, register_only=False, preflight_only=False, wait_for_source=False):
    if not 1 <= workers <= 8: raise ValueError('Use one to eight auditing workers')
    plan, meta, contrasts = make_plan(config); out.mkdir(parents=True, exist_ok=True)
    with open(out/'.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Registered plan changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json', plan)
        for name, frame in [('catalogue.parquet', meta), ('contrasts.parquet', contrasts)]:
            if (out/name).exists():
                if table_digest(pd.read_parquet(out/name)) != table_digest(frame): raise ValueError('Registered table changed')
            else: frame.to_parquet(out/name, index=False)
        if register_only:
            print(json.dumps({'registered': True, 'signature': plan['signature'], 'results': len(meta), 'contrasts': len(contrasts)})); return
        if (out/'completion_audit.json').exists(): verify_completed(plan, out); print('Completed paired analysis reverified; outputs unchanged.'); return
        records = {}
        for day in plan['dates']:
            folder = out/'days'/day
            if folder.exists():
                records[day] = verify_folder(folder, plan['signature'])
                root = PROJECT/plan['fusion_source']/'days'/day
                if sha256_file(root/'manifest.json') != records[day]['source_manifest_sha256']: raise ValueError('Cached source changed')
                a = json.loads((folder/'audit.json').read_text())
                if a['state'] != 'passed' or not all(a['checks'].values()): raise ValueError('Cached day audit failed')
        for sub in ('days', 'methods'):
            for path in (out/sub).glob('.*.partial'):
                dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path), dest)
        if preflight_only:
            init(plan, out)
            for day in plan['preflight_dates']:
                if day not in records: records[day] = audit_day(day)
            report = independent_preflight(plan, out)
            if (out/'preflight.json').exists():
                old = json.loads((out/'preflight.json').read_text())
                if old['plan_signature'] != plan['signature'] or old['state'] != 'passed': raise ValueError('Preflight differs')
            else: atomic_json(out/'preflight.json', report)
            print(json.dumps(report)); return
        preflight = json.loads((out/'preflight.json').read_text())
        if preflight['plan_signature'] != plan['signature'] or preflight['state'] != 'passed' or not all(preflight['checks'].values()): raise ValueError('Real independent preflight required')
        status = {'state': 'running', 'started_utc': now(), 'dates_total': 1067, 'dates_audited': len(records),
            'workers': workers, 'reported_results': len(meta), 'contrasts_per_method': len(contrasts), 'methods_completed': [],
            'confidence_intervals_computed': False, 'calibration_or_final_values_opened': False, 'production_model_selected': False}
        def update(**kw): status.update(kw, updated_utc=now()); atomic_json(out/'status.json', status)
        update(stage='auditing_available_source_dates')
        try:
            # At most workers futures are outstanding: failure never silently
            # drains a queue containing the rest of the full calendar.
            with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, out)) as executor:
                while len(records) < len(plan['dates']):
                    ready = [d for d in plan['dates'] if d not in records and (PROJECT/plan['fusion_source']/'days'/d/'manifest.json').exists()][:workers]
                    if not ready:
                        source_status = json.loads((PROJECT/plan['fusion_source']/'status.json').read_text())
                        if source_status['state'] == 'failed': raise ValueError('Upstream fusion run failed')
                        update(stage='waiting_for_remaining_source_dates')
                        if not wait_for_source: return
                        time.sleep(30); continue
                    futures = {executor.submit(audit_day, day): day for day in ready}
                    for future in as_completed(futures): records[futures[future]] = future.result()
                    update(stage='auditing_available_source_dates', dates_audited=len(records))
                    if len(records) % 40 < workers or len(records) == 1067: print(f'AUDITED {len(records)}/1067', flush=True)
            while not (PROJECT/plan['fusion_source']/'completion_audit.json').exists():
                if json.loads((PROJECT/plan['fusion_source']/'status.json').read_text())['state'] == 'failed': raise ValueError('Upstream completion failed')
                update(stage='waiting_for_source_completion_audit')
                if not wait_for_source: return
                time.sleep(30)
            update(stage='complete_source_and_joint_risk_audit')
            risks, receipt = assemble(plan, out, records, meta)
            if (out/'date_mse.parquet').exists(): pd.testing.assert_frame_equal(pd.read_parquet(out/'date_mse.parquet'), risks)
            else: risks.to_parquet(out/'date_mse.parquet')
            if (out/'source_completion_receipt.json').exists():
                if json.loads((out/'source_completion_receipt.json').read_text()) != receipt: raise ValueError('Completed source receipt changed')
            else: atomic_json(out/'source_completion_receipt.json', receipt)
            methods = {}; all_metrics = []; all_pairs = []
            for method in plan['methods']:
                folder = out/'methods'/method; temp = folder.with_name('.'+method+'.partial')
                if folder.exists(): verify_folder(folder, plan['signature'])
                else:
                    update(stage='paired_resampling', method=method); temp.mkdir(parents=True)
                    indices, starts = draw_indices(plan['dates'], method, plan['repetitions'], plan['seed'], plan['block_days'])
                    # Same registered draws as the completed RF analysis.
                    np.testing.assert_array_equal(indices, np.load(PROJECT/plan['rf_source']/'methods'/method/'date_indices.npy', mmap_mode='r'))
                    np.save(temp/'date_indices.npy', indices); np.save(temp/'block_starts.npy', starts)
                    with threadpool_limits(limits=4, user_api='blas'): point, samples = bootstrap_risks(risks, indices)
                    np.save(temp/'bootstrap_rmse.npy', samples)
                    metric, pairs = interval_tables(point, samples, meta, contrasts, method)
                    metric.to_parquet(temp/'rmse_intervals.parquet', index=False); pairs.to_parquet(temp/'paired_intervals.parquet', index=False)
                    exposure = np.bincount(indices.ravel(), minlength=1067)/len(indices)
                    pd.DataFrame({'date': plan['dates'], 'mean_selections_per_repetition': exposure}).to_parquet(temp/'date_exposure.parquet', index=False)
                    atomic_json(temp/'audit.json', {'state': 'passed', 'checks': {'same_registered_rf_draws': True,
                        'common_date_draws_all_results': True, 'all_fixed_contrasts_retained': True, 'original_point_separate_from_bootstrap_mean': True},
                        'min_date_exposure': float(exposure.min()), 'max_date_exposure': float(exposure.max()), 'multiplicity_adjusted': False,
                        'individual_prediction_intervals': False, 'exploratory_tuning': True})
                    finish_folder(temp, folder, {'signature': plan['signature'], 'method': method, 'risk_matrix_sha256': sha256_file(out/'date_mse.parquet')})
                methods[method] = sha256_file(folder/'manifest.json')
                all_metrics.append(pd.read_parquet(folder/'rmse_intervals.parquet')); all_pairs.append(pd.read_parquet(folder/'paired_intervals.parquet'))
                update(methods_completed=list(methods), confidence_intervals_computed=True); print('METHOD '+method+' complete', flush=True)
            pd.concat(all_metrics, ignore_index=True).to_parquet(out/'rmse_intervals.parquet', index=False)
            pd.concat(all_pairs, ignore_index=True).to_parquet(out/'paired_intervals.parquet', index=False)
            identity(plan); update(stage='completion_audit')
            names = ['catalogue.parquet', 'contrasts.parquet', 'date_mse.parquet', 'source_completion_receipt.json', 'preflight.json', 'rmse_intervals.parquet', 'paired_intervals.parquet']
            atomic_json(out/'summary.json', {'state': 'complete', 'signature': plan['signature'], 'completed_utc': now(),
                'reported_results': len(meta), 'contrasts': len(contrasts), 'dates': 1067, 'repetitions_per_method': 5000,
                'methods': plan['methods'], 'method_manifest_sha256': methods,
                'day_manifest_sha256': {d: sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                'output_sha256': {n: sha256_file(out/n) for n in names}, 'production_model_selected': False, 'scientific_closure': False, 'evaluation_minimum_native': 5, 'model_fit_performed': False})
            atomic_json(out/'completion_audit.json', {'state': 'passed', 'summary_sha256': sha256_file(out/'summary.json'),
                'checks': {'all_source_dates_and_final_completion': True, 'all_canonical_cases_and_targets': True,
                    'all_date_risks_recomputed': True, 'all_existing_rf_backgrounds_equal': True,
                    'four_context_mse_before_resampling': True, 'paired_date_and_block_draws': True,
                    'all_registered_series_and_contrasts': True, 'frozen_inputs_code_unchanged': True}, 'completed_utc': now()})
            verify_completed(plan, out); update(state='complete_and_audited', stage=None, completed_utc=now())
        except Exception as exc: update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True); p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--register-only', action='store_true'); p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--wait-for-source', action='store_true'); p.add_argument('--verify-after', action='store_true'); args = p.parse_args()
    run(args.config.resolve(), args.out_dir.resolve(), args.workers, args.register_only, args.preflight_only, args.wait_for_source)
    if args.verify_after and (args.out_dir/'completion_audit.json').exists():
        subprocess.run([sys.executable, str(PROJECT/'scripts/verify_fusion_min5_uncertainty.py'), '--root', str(args.out_dir.resolve())], check=True, cwd=PROJECT)
