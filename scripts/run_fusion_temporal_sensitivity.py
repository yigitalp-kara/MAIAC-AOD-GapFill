#!/usr/bin/env python3
"""Complete matched 0/10-minute experiments; immutable 30-minute reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file, LAT, LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_evaluation import identity_digest, temporal_reductions, score_family
from src.revision.fusion_temporal_sensitivity import membership_moments_window, WINDOWS, POOLS
from scripts.prepare_tuning_target_samples import checked_input
from scripts.run_rf_stage_a import identity, verify_folder, finish_folder
from scripts.run_rf_seed_confirmation import signature
from scripts.run_fusion_tuning_v2 import validate_cases, check_cache
from scripts.run_fusion_uncertainty import require_completion
STATE = {}


def make_plan(config, moments_only=False):
    design = json.loads(config.read_text()); ref = PROJECT/design['fusion_reference']
    fp = json.loads((ref/'plan.json').read_text()); fs = require_completion(ref, design['fusion_reference_signature'])
    if fp['signature'] != design['fusion_reference_signature'] or signature({k:v for k,v in fp.items() if k != 'signature'}) != fp['signature']:
        raise ValueError('Reference plan identity differs')
    identity(fp)
    if fp['moments_only'] or fp['verification_subset'] or not fs['full_tuning_calendar'] or fs['days'] != 1067:
        raise ValueError('Full reference required')
    if (design['windows_minutes'], design['new_windows_minutes'], design['minimum_native'], design['evaluation_cap'],
        design['expected_days'], design['expected_recipes_per_pool']) != ([0,10,30], [0,10], 1, 256, 1067, 900):
        raise ValueError('Unregistered window or population')
    protocol = json.loads((PROJECT/design['protocol']).read_text())
    if protocol['evaluation_sampling']['temporal_support_minutes'] != list(WINDOWS): raise ValueError('Protocol window family differs')
    if len(fp['recipes']) != 900 or fp['pools'] != list(POOLS) or fp['window_minutes'] != 30:
        raise ValueError('Full reference family differs')
    if design['integration_dates'] != ['2017-01-15', '2018-07-02', '2019-12-17']:
        raise ValueError('Fixed independent verification dates required')
    if (design['repetitions'], design['seed'], design['block_days'], design['methods']) != (5000, 20261206, 28, ['utc_date','moving_block_28_days']):
        raise ValueError('Registered paired resampling differs')
    names = ['src/revision/fusion_temporal_sensitivity.py', 'scripts/run_fusion_temporal_sensitivity.py',
        'scripts/verify_fusion_temporal_sensitivity.py', 'scripts/analyze_fusion_temporal_sensitivity.py',
        'tests/test_fusion_temporal_sensitivity.py', 'src/revision/rf_paired_uncertainty.py',
        'scripts/run_fusion_uncertainty.py', 'src/revision/fusion_uncertainty.py']
    paths = [config]+[PROJECT/n for n in names]+[ref/n for n in ('plan.json','summary.json','completion_audit.json')]
    if not moments_only:
        ir = PROJECT/design['integration_root']; ip = json.loads((ir/'plan.json').read_text())
        ins = require_completion(ir, ip['signature']); iv = json.loads((ir/'independent_verification.json').read_text())
        identity(ip)
        if not ip['moments_only'] or ins['days'] != 3 or ins['fusion_scores_computed'] or iv['state'] != 'passed' or not all(iv['checks'].values()) or iv['plan_signature'] != ip['signature']:
            raise ValueError('Independent moments-only verification required')
        paths += [ir/n for n in ('plan.json','summary.json','completion_audit.json','independent_verification.json')]
    plan = {**{k:v for k,v in fp.items() if k != 'signature'}, **design,
        'stage':'fusion_temporal_support_sensitivity', 'moments_only':moments_only, 'verification_subset':moments_only,
        'dates':design['integration_dates'] if moments_only else fp['dates'],
        'computed_windows':list(WINDOWS) if moments_only else [0,10],
        'reference_day_manifest_sha256':fs['day_manifest_sha256'],
        'input_and_code_sha256':{**fp['input_and_code_sha256'], **{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    plan['signature'] = signature(plan); return plan


def init(plan, out):
    global STATE
    STATE = {'plan':plan, 'out':Path(out), 'arrays':{}}
    for key in ('target_source','mask_source','innovation_source'):
        root = PROJECT/plan[key]; STATE[key] = (root, json.loads((root/'summary.json').read_text()))
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z: STATE['allowed'] = support_pools(z)
    for pool in POOLS:
        mr = PROJECT/plan['evaluation_source']/'matrices'/pool
        arrays = {'X':np.load(mr/'eval_X.npy',mmap_mode='r'), 'y':np.load(mr/'eval_y.npy',mmap_mode='r'), 'backgrounds':{}, 'dispersions':{}}
        for c in plan['candidates']:
            base = c['architecture']+'__'+c['sampling_arm']; mid = pool+'__'+base
            arrays['backgrounds'][base] = np.load(PROJECT/plan['rf_source']/'models'/mid/'predictions.npy',mmap_mode='r')
            arrays['dispersions'][base] = np.load(PROJECT/plan['gate_source']/'models'/mid/'tree_sd.npy',mmap_mode='r')
        STATE['arrays'][pool] = arrays


def reference_day(plan, day):
    root = PROJECT/plan['fusion_reference']/'days'/day
    if sha256_file(root/'manifest.json') != plan['reference_day_manifest_sha256'][day]: raise ValueError('Reference day identity changed')
    m = verify_folder(root, plan['fusion_reference_signature']); a = json.loads((root/'audit.json').read_text())
    if m['date'] != day or not m['fusion_scores_computed'] or a['state'] != 'passed' or not all(a['checks'].values()):
        raise ValueError('Reference day incomplete')
    return root


def load_sources(s, day):
    sf,sr,sh = checked_input(*s['target_source'],day,['targets.parquet','fragment_support.npz'])
    ir,im,ih = checked_input(*s['innovation_source'],day,['innovations.parquet','audit.json'])
    mf,mm,mh = checked_input(*s['mask_source'],day,['masks.npz'])
    if im['source_manifest_sha256'] != sh: raise ValueError('Innovation/source identity differs')
    frame = pd.read_parquet(sf/'targets.parquet',columns=['orbit_token','flat_grid_index','maiac_aod','observed_native_pixels','geometry_native_pixels'])
    innovations = pd.read_parquet(ir/'innovations.parquet')
    np.testing.assert_array_equal(innovations.source_row,np.arange(len(frame)))
    np.testing.assert_array_equal(innovations.innovation,frame.maiac_aod.to_numpy('f8')-innovations.cams_aod550.to_numpy('f8'))
    frame['cams_aod550'] = innovations.cams_aod550.to_numpy()
    with np.load(sf/'fragment_support.npz',allow_pickle=False) as z: tokens = z['tokens'].tolist()
    with np.load(mf/'masks.npz',allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(),z['masks']))
    return frame,tokens,masks,dict(source_manifest_sha256=sh,innovation_manifest_sha256=ih,mask_manifest_sha256=mh,source_complete=sr['source_complete'])


def work(day):
    s = STATE; plan = s['plan']; started = time.monotonic(); folder = s['out']/'days'/day; temp = folder.with_name('.'+day+'.partial')
    if folder.exists() or temp.exists(): raise FileExistsError('Temporal day exists')
    ref = reference_day(plan,day); frame,tokens,masks,source_ids = load_sources(s,day); cache = check_cache(plan,day)
    data = {}; references = {}
    for pool in POOLS:
        targets,links,cases = [pd.read_parquet(cache/(pool+'_'+name+'.parquet')) for name in ('targets','links','cases')]
        validate_cases(cases,masks,day,pool); off = plan['evaluation_offsets'][pool][day]; lo,hi = off['start'],off['start']+off['rows']; arrays = s['arrays'][pool]
        if len(targets) != off['rows'] or identity_digest(targets) != off['identity_sha256']: raise ValueError('Fixed target identity differs')
        np.testing.assert_array_equal(targets[plan['feature_names']].to_numpy('f4'),arrays['X'][lo:hi])
        np.testing.assert_array_equal(targets.maiac_aod.to_numpy('f8'),arrays['y'][lo:hi])
        data[pool] = (targets,links,cases,{k:v[lo:hi] for k,v in arrays['backgrounds'].items()},{k:v[lo:hi] for k,v in arrays['dispersions'].items()})
        if not plan['moments_only']: references[pool] = pd.read_parquet(ref/(pool+'_case_metrics.parquet'))
    temp.mkdir(parents=True); details = {}; fixed_checks = 0; memberships = 0
    fixed_recipes = [r['recipe'] for r in plan['recipes'] if r['kernel'] is None]
    for window in plan['computed_windows']:
        selection,reduced = temporal_reductions(frame,tokens,window,1)
        for pool in POOLS:
            tick = time.monotonic(); targets,links,cases,backgrounds,dispersions = data[pool]
            moments,info = membership_moments_window(targets,links,cases,masks,s['allowed'][pool],selection,reduced,LAT,LON,window)
            stem = f'w{window}_{pool}'; np.savez_compressed(temp/(stem+'_moments.npz'),**moments)
            if window == 30:
                with np.load(ref/(pool+'_moments.npz'),allow_pickle=False) as z:
                    for key,values in moments.items():
                        if values.dtype.kind in 'bu': np.testing.assert_array_equal(values,z[key])
                        else: np.testing.assert_allclose(values,z[key],rtol=3e-12,atol=1e-12)
            if not plan['moments_only']:
                stats,risks,coverage,diagnostics = score_family(targets,links,cases,backgrounds,dispersions,moments,plan['recipes'],pool)
                ids = [pool+'__'+rid for rid in fixed_recipes]
                unchanged = stats[stats.model.isin(ids)].set_index(['model','case_id']).sort_index()
                original = references[pool][references[pool].model.isin(ids)].set_index(['model','case_id']).sort_index()
                pd.testing.assert_frame_equal(unchanged,original,rtol=1e-13,atol=1e-10)
                fixed_checks += len(ids)
                stats.to_parquet(temp/(stem+'_case_metrics.parquet'),index=False); risks.to_parquet(temp/(stem+'_date_mse.parquet')); coverage.to_parquet(temp/(stem+'_coverage.parquet'))
                info['aggregation'] = diagnostics
            details[stem] = {**info,'targets':len(targets),'memberships':len(links),'cases':len(cases),'seconds':time.monotonic()-tick}
            memberships += len(links)
        del selection,reduced
    reference_day(plan,day); check_cache(plan,day)
    for key,names in [('target_source',['targets.parquet','fragment_support.npz']),('innovation_source',['innovations.parquet','audit.json']),('mask_source',['masks.npz'])]: checked_input(*s[key],day,names)
    atomic_json(temp/'audit.json',{'state':'passed','checks':{'frozen_sources_before_after':True,'same_target_rows_features_truth_weights':True,
        'window_specific_independent_distances':True,'complete_cases_and_masks':True,'unchanged_30_minute_moments_or_referenced':True,
        'background_gate_case_results_equal_or_not_scored':True},'fixed_branch_comparisons':fixed_checks,'moments_only':plan['moments_only']})
    return finish_folder(temp,folder,{'signature':plan['signature'],'date':day,'details':details,**source_ids,
        'reference_day_manifest_sha256':plan['reference_day_manifest_sha256'][day],'windows':plan['computed_windows'],
        'target_memberships_across_computed_windows':memberships,'fusion_scores_computed':not plan['moments_only'],
        'seconds':time.monotonic()-started,'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def completed(plan,out):
    summary = require_completion(out,plan['signature'])
    if summary['days'] != len(plan['dates']) or summary['moments_only'] != plan['moments_only'] or summary['computed_windows'] != plan['computed_windows']:
        raise ValueError('Temporal completion scope differs')
    for day in plan['dates']:
        folder = out/'days'/day
        if sha256_file(folder/'manifest.json') != summary['day_manifest_sha256'][day]: raise ValueError('Temporal day manifest changed')
        record = verify_folder(folder,plan['signature']); audit = json.loads((folder/'audit.json').read_text())
        if record['reference_day_manifest_sha256'] != plan['reference_day_manifest_sha256'][day] or audit['state'] != 'passed' or not all(audit['checks'].values()):
            raise ValueError('Temporal daily audit differs')
    return summary


def run(config,out,workers=16,moments_only=False,register_only=False):
    if not 1 <= workers <= 32: raise ValueError('Use one to thirty-two workers')
    plan = make_plan(config,moments_only); out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text()) != plan: raise ValueError('Frozen temporal plan changed')
        elif any(p.name != '.run.lock' for p in out.iterdir()): raise FileExistsError('Unrelated output directory')
        else: atomic_json(out/'plan.json',plan)
        if register_only: print(json.dumps({'registered':True,'signature':plan['signature'],'days':len(plan['dates']),'windows':plan['computed_windows']})); return
        if (out/'completion_audit.json').exists(): completed(plan,out); print('Completed temporal run reverified; outputs unchanged.'); return
        records = {}
        for day in plan['dates']:
            if (out/'days'/day).exists():
                records[day] = verify_folder(out/'days'/day,plan['signature']); a = json.loads((out/'days'/day/'audit.json').read_text())
                if a['state'] != 'passed' or not all(a['checks'].values()): raise ValueError('Cached temporal audit failed')
        for path in (out/'days').glob('.*.partial'):
            dest = out/'incomplete'/(path.name+'.'+str(time.time_ns())); dest.parent.mkdir(exist_ok=True); shutil.move(str(path),dest)
        status = dict(state='running',started_utc=now(),dates_total=len(plan['dates']),dates_completed=len(records),workers=workers,
            computed_windows=plan['computed_windows'],moments_only=moments_only,model_fit_performed=False,production_model_selected=False,calibration_or_final_values_opened=False)
        def update(**kw): status.update(kw,updated_utc=now()); atomic_json(out/'status.json',status)
        update()
        try:
            days = iter(d for d in plan['dates'] if d not in records)
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as executor:
                pending = {}
                def fill():
                    while len(pending) < workers:
                        day = next(days,None)
                        if day is None: break
                        pending[executor.submit(work,day)] = day
                fill()
                while pending:
                    done,_ = wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        day = pending.pop(future); records[day] = future.result()
                        update(dates_completed=len(records),last_day=day,last_seconds=records[day]['seconds'])
                        print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])})',flush=True)
                    fill()
            for day in plan['dates']: verify_folder(out/'days'/day,plan['signature'])
            identity(plan)
            atomic_json(out/'summary.json',{'state':'complete','signature':plan['signature'],'days':len(records),'moments_only':moments_only,
                'computed_windows':plan['computed_windows'],'reference_window_minutes':30,'recipes_per_pool':900,'full_tuning_calendar':not moments_only,
                'fusion_scores_computed':not moments_only,'day_manifest_sha256':{d:sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                'output_sha256':{},'output_data_bytes':sum(x['output_data_bytes'] for x in records.values()),
                'target_memberships_across_computed_windows':sum(x['target_memberships_across_computed_windows'] for x in records.values()),
                'production_model_selected':False,'scientific_closure':False,'completed_utc':now()})
            atomic_json(out/'completion_audit.json',{'state':'passed','summary_sha256':sha256_file(out/'summary.json'),'completed_utc':now(),
                'checks':{'all_registered_dates_windows_recipes':True,'all_day_outputs_and_audits':True,'immutable_target_model_reference':True,
                    'all_window_specific_distance_checks':True,'same_background_gate_scores_or_not_scored':True,'frozen_inputs_code_unchanged':True}})
            completed(plan,out); update(state='complete_and_audited',completed_utc=now())
        except Exception as exc: update(state='failed',error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,required=True); p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=16); p.add_argument('--moments-only',action='store_true'); p.add_argument('--register-only',action='store_true'); p.add_argument('--analyze-after',action='store_true')
    a = p.parse_args(); run(a.config.resolve(),a.out_dir.resolve(),a.workers,a.moments_only,a.register_only)
    if a.analyze_after and not a.moments_only and (a.out_dir/'completion_audit.json').exists():
        subprocess.run([sys.executable,str(PROJECT/'scripts/analyze_fusion_temporal_sensitivity.py'),'--root',str(a.out_dir.resolve())],cwd=PROJECT,check=True)
