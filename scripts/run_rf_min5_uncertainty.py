#!/usr/bin/env python3
"""Audit all fixed-forest min5 risks and compute complete paired uncertainty."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.rf_min5_uncertainty import POOLS, catalogue, contrast_catalogue, append_contexts, audit_source_risk
from src.revision.rf_paired_uncertainty import validate_calendar, draw_indices, bootstrap_risks, interval_tables
from scripts.run_rf_stage_a import identity, finish_folder, verify_folder
from scripts.run_rf_paired_uncertainty import consumed_files
from scripts.run_fusion_uncertainty import require_completion, table_digest
from scripts.run_rf_seed_confirmation import signature
STATE = {}


def read_plan(root, expected=None):
    plan = json.loads((root/'plan.json').read_text())
    if signature({k:v for k,v in plan.items() if k != 'signature'}) != plan['signature'] or (expected and plan['signature'] != expected):
        raise ValueError('Source plan identity differs: '+str(root))
    return plan


def independent(root, plan):
    result = json.loads((root/'independent_verification.json').read_text())
    if result['state'] != 'passed' or result['plan_signature'] != plan['signature'] or not result['checks'] or not all(result['checks'].values()):
        raise ValueError('Independent source verification required')


def make_plan(config):
    d = json.loads(config.read_text()); er = PROJECT/d['evaluation_source']; ir = PROJECT/d['inputs_source']; dr = PROJECT/d['draw_source']
    ep = read_plan(er); ip = read_plan(ir, d['inputs_signature']); dp = read_plan(dr, d['draw_signature'])
    pp = read_plan(PROJECT/d['integration_source'], d['integration_signature'])
    if (d['repetitions'], d['seed'], d['block_days'], d['methods'], d['quantiles'], d['quantile_method'], d['tuning_dates'],
            d['evaluation_minimum_native'], d['evaluation_cap']) != (5000, 20261206, 28, ['utc_date', 'moving_block_28_days'], [.025,.975], 'linear', 1067, 5, 256):
        raise ValueError('Registered uncertainty scope differs')
    protocol = json.loads((PROJECT/d['protocol']).read_text())
    if (protocol['statistics']['date_bootstrap_repetitions'], protocol['statistics']['seed']) != (5000, 20261206):
        raise ValueError('Statistical protocol differs')
    if (ep['verification_subset'] or not ep['model_scores_computed'] or not pp['verification_subset'] or pp['model_scores_computed']
        or ep['models'] != pp['models'] or ep['evaluation_signature'] != d['inputs_signature'] or ep['dates'] != ip['dates']
        or ep['dates'] != dp['dates'] or len(ep['dates']) != 1067 or ep['active_evaluation_source'] != d['inputs_source']
        or ep['evaluation_minimum_native'] != 5 or ep['evaluation_cap'] != 256 or ip['verification_subset']):
        raise ValueError('Full common min5 scope differs from score-free integration')
    validate_calendar(ep['dates']); es = require_completion(er, ep['signature']); ds = require_completion(dr, dp['signature'])
    for root, plan in ((er, ep), (ir, ip), (dr, dp), (PROJECT/d['integration_source'], pp)): independent(root, plan)
    if es['models'] != 72 or es['baselines'] != 8 or es['dates'] != 1067 or es['model_fit_performed'] or not es['model_scores_computed']:
        raise ValueError('Completed fixed-model source required')
    ins = json.loads((ir/'summary.json').read_text()); ina = json.loads((ir/'completion_audit.json').read_text())
    if ina['state'] != 'passed' or not all(ina['checks'].values()) or ina['summary_sha256'] != sha256_file(ir/'summary.json') or ins['signature'] != ip['signature'] or ins['state'] != 'complete':
        raise ValueError('Input completion audit differs')
    if ep['evaluation_matrix_sha256'] != ins['matrix_manifest_sha256']: raise ValueError('Evaluation matrix identity differs')
    meta = catalogue(ep['models']); pairs = contrast_catalogue(meta)
    if (len(meta), len(pairs), d['input_results'], d['reported_results'], d['contrasts_per_method']) != (100, 950, 80, 100, 950):
        raise ValueError('Complete report scope differs')
    paths = [config, PROJECT/d['protocol'], PROJECT/d['evaluation_config'], Path(__file__),
        PROJECT/'src/revision/rf_min5_uncertainty.py', PROJECT/'tests/test_rf_min5_uncertainty.py',
        PROJECT/'scripts/verify_rf_min5_uncertainty.py', PROJECT/'scripts/run_min5_uncertainty_pipeline.py',
        PROJECT/'src/revision/rf_paired_uncertainty.py', PROJECT/'src/revision/fusion_uncertainty.py',
        PROJECT/'src/revision/balanced_statistics.py', PROJECT/'src/revision/rf_stage_a.py',
        PROJECT/'scripts/run_rf_stage_a.py', PROJECT/'scripts/run_rf_seed_confirmation.py',
        PROJECT/'scripts/run_rf_paired_uncertainty.py', PROJECT/'scripts/run_fusion_uncertainty.py',
        PROJECT/'src/revision/build_daily_features.py', PROJECT/'src/revision/tuning_masks.py']
    for root in (er, ir, dr, PROJECT/d['integration_source']):
        paths += [root/n for n in ('plan.json', 'summary.json', 'completion_audit.json', 'independent_verification.json')]
    records = []
    for row in meta[meta.source_kind.ne('derived')].to_dict('records'):
        key = 'model_manifest_sha256' if row['source_kind'] == 'models' else 'baseline_manifest_sha256'
        folder = er/row['source_kind']/row['source_result_id']; digest = es[key][row['source_result_id']]
        names = ['case_metrics.parquet', 'date_mse.parquet', 'coverage.parquet', 'summary.json']
        if row['source_kind'] == 'models': names.append('audit.json')
        paths += consumed_files(folder, digest, ep['signature'], names)
        s = json.loads((folder/'summary.json').read_text())
        if s['result_id'] != row['source_result_id'] or s['pool'] != row['pool']: raise ValueError('Result metadata differs')
        if row['source_kind'] == 'models':
            if any(s[k] != row[k] for k in ('architecture', 'sampling_arm', 'training_minimum_native')): raise ValueError('Model metadata differs')
            a = json.loads((folder/'audit.json').read_text())
            if a['state'] != 'passed' or not all(a['checks'].values()): raise ValueError('Model audit failed')
        records.append(dict(metadata=row, folder=str(folder.relative_to(PROJECT)), raw_model_id=row['source_result_id'],
            manifest_sha256=digest, source_signature=ep['signature'], consumed_names=names,
            expected_rmse=s['balanced_rmse'], cache_key='item_'+str(len(records)).zfill(3)))
    for pool in POOLS:
        paths += consumed_files(ir/'matrices'/pool, ins['matrix_manifest_sha256'][pool], ip['signature'], ['cases.parquet'])
    for method in d['methods']:
        paths += consumed_files(dr/'methods'/method, ds['method_manifest_sha256'][method], dp['signature'], ['date_indices.npy', 'block_starts.npy'])
    plan = {**d, 'source_signature':ep['signature'], 'dates':ep['dates'], 'records':records,
        'catalogue_records_sha256':table_digest(meta), 'contrast_records_sha256':table_digest(pairs),
        'environment':{'python':sys.version, 'numpy':np.__version__, 'pandas':pd.__version__},
        'input_and_code_sha256':{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}
    plan['signature'] = signature(plan); return plan, meta, pairs


def init(plan, out):
    global STATE
    STATE = dict(plan=plan, out=Path(out), cases={p:pd.read_parquet(PROJECT/plan['inputs_source']/'matrices'/p/'cases.parquet') for p in POOLS})


def prepare_risk(record):
    plan = STATE['plan']; folder = STATE['out']/'cache'/record['cache_key']; temp = folder.with_name('.'+folder.name+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Risk cache already exists')
    source = PROJECT/record['folder']; consumed_files(source, record['manifest_sha256'], record['source_signature'], record['consumed_names'])
    cases = pd.read_parquet(source/'case_metrics.parquet'); stored = pd.read_parquet(source/'date_mse.parquet'); coverage = pd.read_parquet(source/'coverage.parquet')
    risks, _, diagnostics = audit_source_risk(cases, STATE['cases'][record['metadata']['pool']], record['raw_model_id'], stored, coverage)
    if risks.index.tolist() != plan['dates']: raise ValueError('Full paired calendar required')
    np.testing.assert_allclose(np.sqrt(risks.to_numpy().mean()), record['expected_rmse'], rtol=1e-13, atol=1e-15)
    risks.columns = [record['metadata']['result_id']]; temp.mkdir(parents=True); risks.to_parquet(temp/'date_mse.parquet'); coverage.to_parquet(temp/'coverage.parquet')
    atomic_json(temp/'audit.json', {'state':'passed', 'checks':{'canonical_cases_and_weights':True, 'empty_cases_retained':True,
        'full_common_calendar':True, 'case_to_arm_to_date_arithmetic':True, 'point_score_matches_source':True},
        'all_cases':len(cases), 'empty_cases_all_arms':int(cases.target_rows.eq(0).sum()), 'diagnostics':diagnostics})
    return finish_folder(temp, folder, {'signature':plan['signature'], 'result_id':record['metadata']['result_id']})


def verify_completed(out):
    plan = read_plan(out); identity(plan); summary = require_completion(out, plan['signature'])
    if (summary['input_results'], summary['reported_results'], summary['contrasts'], summary['dates']) != (80,100,950,1067):
        raise ValueError('Completion scope differs')
    for method, digest in summary['method_manifest_sha256'].items():
        folder = out/'methods'/method
        if sha256_file(folder/'manifest.json') != digest: raise ValueError('Method output identity differs')
        verify_folder(folder, plan['signature'])
    for key, digest in summary['cache_manifest_sha256'].items():
        folder = out/'cache'/key
        if sha256_file(folder/'manifest.json') != digest: raise ValueError('Risk cache identity differs')
        verify_folder(folder, plan['signature'])


def main(config, out, workers=4, register_only=False):
    if not 1 <= workers <= 4: raise ValueError('One to four risk-audit workers required')
    plan, meta, contrasts = make_plan(config); out.mkdir(parents=True, exist_ok=True)
    with open(out/'.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Resume plan changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json', plan)
        if register_only: print(json.dumps({'registered':True, 'signature':plan['signature']})); return
        if (out/'completion_audit.json').exists(): verify_completed(out); print('Completed analysis verified; outputs unchanged.'); return
        for sub in ('cache', 'methods'):
            for path in (out/sub).glob('.*.partial'):
                dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path), dest)
        status = dict(state='running', started_utc=now(), input_results_total=80, input_results_completed=0,
            dates=1067, methods_completed=[], model_fit_performed=False, calibration_or_final_values_opened=False,
            production_model_selected=False, scientific_closure=False)
        def update(**kw): status.update(kw, updated_utc=now()); atomic_json(out/'status.json', status)
        try:
            update(stage='source_case_and_date_audit'); complete = {}
            for r in plan['records']:
                folder = out/'cache'/r['cache_key']
                if folder.exists(): complete[r['cache_key']] = verify_folder(folder, plan['signature'])
            with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(plan, str(out))) as executor:
                futures = {executor.submit(prepare_risk,r):r for r in plan['records'] if r['cache_key'] not in complete}
                for future in as_completed(futures):
                    r = futures[future]; complete[r['cache_key']] = future.result(); update(input_results_completed=len(complete))
                    if len(complete)%10 == 0: print(f'RISK {len(complete)}/80', flush=True)
            raw = pd.concat([pd.read_parquet(out/'cache'/r['cache_key']/'date_mse.parquet') for r in plan['records']], axis=1)
            risks = append_contexts(raw, meta, plan['dates'])
            for name, frame, index in [('date_mse.parquet', risks, True), ('catalogue.parquet', meta, False), ('contrasts.parquet', contrasts, False)]:
                if (out/name).exists(): pd.testing.assert_frame_equal(pd.read_parquet(out/name), frame)
                else: frame.to_parquet(out/name, index=index)
            methods = {}; allmetrics = []; allpairs = []
            for method in plan['methods']:
                folder = out/'methods'/method; temp = folder.with_name('.'+method+'.partial')
                if folder.exists(): verify_folder(folder, plan['signature'])
                else:
                    update(stage='paired_resampling', method=method); temp.mkdir(parents=True)
                    source = PROJECT/plan['draw_source']/'methods'/method
                    indices = np.load(source/'date_indices.npy'); starts = np.load(source/'block_starts.npy')
                    ei, es = draw_indices(plan['dates'], method, plan['repetitions'], plan['seed'], plan['block_days'])
                    np.testing.assert_array_equal(indices, ei); np.testing.assert_array_equal(starts, es)
                    np.save(temp/'date_indices.npy', indices); np.save(temp/'block_starts.npy', starts)
                    with threadpool_limits(limits=4, user_api='blas'): point, samples = bootstrap_risks(risks.to_numpy(), indices)
                    np.save(temp/'bootstrap_rmse.npy', samples); metric, pair = interval_tables(point, samples, meta, contrasts, method)
                    metric.to_parquet(temp/'rmse_intervals.parquet', index=False); pair.to_parquet(temp/'paired_intervals.parquet', index=False)
                    exposure = np.bincount(indices.ravel(), minlength=len(plan['dates']))/len(indices)
                    pd.DataFrame({'date':plan['dates'], 'mean_selections_per_repetition':exposure}).to_parquet(temp/'date_exposure.parquet', index=False)
                    atomic_json(temp/'audit.json', {'state':'passed', 'checks':{'same_verified_shared_date_draws':True,
                        'paired_indices_all_results_and_contexts':True, 'all_950_contrasts':True, 'separate_point_and_bootstrap_mean':True},
                        'min_date_exposure':float(exposure.min()), 'max_date_exposure':float(exposure.max()),
                        'multiplicity_adjusted':False, 'prediction_intervals':False, 'exploratory_tuning':True})
                    finish_folder(temp, folder, {'signature':plan['signature'], 'method':method, 'risk_matrix_sha256':sha256_file(out/'date_mse.parquet')})
                methods[method] = sha256_file(folder/'manifest.json'); allmetrics.append(pd.read_parquet(folder/'rmse_intervals.parquet'))
                allpairs.append(pd.read_parquet(folder/'paired_intervals.parquet')); update(methods_completed=list(methods))
                print('METHOD '+method+' complete', flush=True)
            pd.concat(allmetrics, ignore_index=True).to_parquet(out/'rmse_intervals.parquet', index=False)
            pd.concat(allpairs, ignore_index=True).to_parquet(out/'paired_intervals.parquet', index=False); identity(plan)
            names = ['date_mse.parquet', 'catalogue.parquet', 'contrasts.parquet', 'rmse_intervals.parquet', 'paired_intervals.parquet']
            atomic_json(out/'summary.json', {'state':'complete', 'signature':plan['signature'], 'completed_utc':now(),
                'input_results':80, 'forests_reused':72, 'baseline_results':8, 'reported_results':100, 'dates':1067,
                'contrasts':950, 'repetitions_per_method':5000, 'methods':plan['methods'], 'method_manifest_sha256':methods,
                'cache_manifest_sha256':{r['cache_key']:sha256_file(out/'cache'/r['cache_key']/'manifest.json') for r in plan['records']},
                'output_sha256':{n:sha256_file(out/n) for n in names}, 'model_fit_performed':False,
                'production_model_selected':False, 'scientific_closure':False, 'evaluation_minimum_native':5})
            atomic_json(out/'completion_audit.json', {'state':'passed', 'completed_utc':now(), 'summary_sha256':sha256_file(out/'summary.json'),
                'checks':{'all_72_forests_and_eight_baselines':True, 'identical_min5_case_populations_and_weights':True,
                    'full_common_calendar':True, 'all_source_risks_recomputed':True, 'both_shared_resampling_methods':True,
                    'complete_identity_defined_contrasts':True, 'unchanged_consumed_sources':True}, 'scientific_closure':False})
            verify_completed(out); update(state='complete_and_audited', stage=None, completed_utc=now())
        except Exception as exc: update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--register-only', action='store_true'); a = p.parse_args()
    main(a.config.resolve(), a.out_dir.resolve(), a.workers, a.register_only)
