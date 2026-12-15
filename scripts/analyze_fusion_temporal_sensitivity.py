#!/usr/bin/env python3
"""All paired support-window contrasts after full source completion."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from src.revision.fusion_temporal_sensitivity import assemble_windows, POOLS
from src.revision.fusion_uncertainty import audit_case_risks
from src.revision.rf_paired_uncertainty import draw_indices, bootstrap_risks, interval_tables
from scripts.run_fusion_temporal_sensitivity import completed, reference_day, check_cache
from scripts.run_fusion_uncertainty import require_completion
from scripts.run_rf_stage_a import identity, verify_folder, finish_folder


def main(root):
    plan = json.loads((root/'plan.json').read_text()); identity(plan); source = completed(plan,root)
    if plan['moments_only'] or len(plan['dates']) != 1067 or plan['computed_windows'] != [0,10]: raise ValueError('Full temporal experiment required')
    out = root/'analysis'; out.mkdir(exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'completion_audit.json').exists():
            summary = require_completion(out,plan['signature'])
            if summary['source_summary_sha256'] != sha256_file(root/'summary.json'): raise ValueError('Analysis source changed')
            for method,digest in summary['method_manifest_sha256'].items():
                folder = out/'methods'/method
                if sha256_file(folder/'manifest.json') != digest: raise ValueError('Temporal method manifest changed')
                verify_folder(folder,plan['signature'])
            return
        status = json.loads((root/'status.json').read_text())
        def update(**kw): status.update(kw,updated_utc=now()); atomic_json(root/'status.json',status)
        try:
            update(state='analysis_running',stage='canonical_case_and_window_risk_audit',confidence_intervals_computed=False)
            for path in (out/'methods').glob('.*.partial'):
                dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path),dest)
            tables = {(w,p):[] for w in (0,10) for p in POOLS}; date_checks = 0
            for day in plan['dates']:
                folder = root/'days'/day; verify_folder(folder,plan['signature']); reference_day(plan,day); cache = check_cache(plan,day)
                for pool in POOLS:
                    canonical = pd.read_parquet(cache/(pool+'_cases.parquet'))
                    for window in (0,10):
                        stem = f'w{window}_{pool}'; stats,stored,coverage = [pd.read_parquet(folder/(stem+'_'+n+'.parquet')) for n in ('case_metrics','date_mse','coverage')]
                        risks,_,_ = audit_case_risks(stats,canonical,[pool+'__'+r['recipe'] for r in plan['recipes']],stored,coverage)
                        tables[window,pool].append(risks); date_checks += 1
            tables = {key:pd.concat(parts).sort_index() for key,parts in tables.items()}
            ref = PROJECT/plan['fusion_reference']; require_completion(ref,plan['fusion_reference_signature'])
            for pool in POOLS: tables[30,pool] = pd.read_parquet(ref/(pool+'_date_mse.parquet'))
            risks,meta,contrasts = assemble_windows(tables,plan['recipes'],plan['dates'])
            if (len(meta),len(contrasts)) != (13500,13500): raise ValueError('Full temporal comparison scope required')
            for name,frame,index in [('date_mse.parquet',risks,True),('catalogue.parquet',meta,False),('contrasts.parquet',contrasts,False)]:
                if (out/name).exists(): pd.testing.assert_frame_equal(pd.read_parquet(out/name),frame)
                else: frame.to_parquet(out/name,index=index)
            methods = {}; all_metrics = []; all_pairs = []
            for method in plan['methods']:
                folder = out/'methods'/method; temp = folder.with_name('.'+method+'.partial')
                if folder.exists(): verify_folder(folder,plan['signature'])
                else:
                    update(stage='paired_window_resampling',method=method); temp.mkdir(parents=True)
                    indices,starts = draw_indices(plan['dates'],method,plan['repetitions'],plan['seed'],plan['block_days'])
                    np.save(temp/'date_indices.npy',indices); np.save(temp/'block_starts.npy',starts)
                    with threadpool_limits(limits=4,user_api='blas'): point,samples = bootstrap_risks(risks,indices)
                    np.save(temp/'bootstrap_rmse.npy',samples)
                    metrics,pairs = interval_tables(point,samples,meta,contrasts,method)
                    metrics.to_parquet(temp/'rmse_intervals.parquet',index=False); pairs.to_parquet(temp/'paired_intervals.parquet',index=False)
                    exposure = np.bincount(indices.ravel(),minlength=1067)/len(indices)
                    pd.DataFrame({'date':plan['dates'],'mean_selections_per_repetition':exposure}).to_parquet(temp/'date_exposure.parquet',index=False)
                    atomic_json(temp/'audit.json',{'state':'passed','checks':{'common_date_draws':True,'all_matched_shorter_minus_longer_contrasts':True,
                        'four_context_mse_before_resampling':True,'original_point_separate_from_bootstrap_mean':True},'multiplicity_adjusted':False,'individual_prediction_intervals':False})
                    finish_folder(temp,folder,{'signature':plan['signature'],'method':method,'risk_matrix_sha256':sha256_file(out/'date_mse.parquet')})
                methods[method] = sha256_file(folder/'manifest.json')
                all_metrics.append(pd.read_parquet(folder/'rmse_intervals.parquet')); all_pairs.append(pd.read_parquet(folder/'paired_intervals.parquet'))
                update(methods_completed=list(methods),confidence_intervals_computed=True)
                print('TEMPORAL METHOD '+method+' complete',flush=True)
            pd.concat(all_metrics,ignore_index=True).to_parquet(out/'rmse_intervals.parquet',index=False)
            pd.concat(all_pairs,ignore_index=True).to_parquet(out/'paired_intervals.parquet',index=False)
            identity(plan)
            names = ['date_mse.parquet','catalogue.parquet','contrasts.parquet','rmse_intervals.parquet','paired_intervals.parquet']
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'source_summary_sha256':sha256_file(root/'summary.json'),
                'reported_results':13500,'contrasts_per_method':13500,'dates':1067,'canonical_window_pool_date_checks':date_checks,
                'method_manifest_sha256':methods,'output_sha256':{n:sha256_file(out/n) for n in names},'completed_utc':now(),
                'production_model_selected':False,'scientific_closure':False})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),'completed_utc':now(),
                'checks':{'all_new_dates_cases_weights_risks_rechecked':True,'immutable_30_minute_reference':True,'all_fixed_windows_contexts_contrasts':True,
                    'paired_date_and_block_draws':True,'frozen_inputs_code_unchanged':True}})
            update(state='analysis_complete_pending_independent_verification',stage=None)
        except Exception as exc: update(state='failed_analysis',error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True); a = p.parse_args(); main(a.root.resolve())
    subprocess.run([sys.executable,str(PROJECT/'scripts/verify_fusion_temporal_sensitivity.py'),'--root',str(a.root.resolve())],cwd=PROJECT,check=True)
