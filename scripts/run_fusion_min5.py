#!/usr/bin/env python3
"""Evaluate all fixed spatial recipes on the separate native5 population."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import resource
import subprocess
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
INTEGRATION = 'results/rebuild_2026_12_07/fusion_min5_integration_v1'


def completed(root):
    s = json.loads((root/'summary.json').read_text()); a = json.loads((root/'completion_audit.json').read_text())
    if s['state'] != 'complete' or a['state'] != 'passed' or not all(a['checks'].values()) or a['summary_sha256'] != sha256_file(root/'summary.json'):
        raise ValueError('Complete audited source required: ' + str(root))
    return s


def make_plan(config, moments_only=False):
    from scripts.run_rf_min5_uncertainty import read_plan, independent
    from scripts.run_rf_paired_uncertainty import consumed_files
    design = json.loads(config.read_text()); contract = json.loads((PROJECT/design['numerical_contract']).read_text())
    if (design['phase'],design['window_minutes'],design['minimum_native'],design['evaluation_cap'],design['expected_days'],design['expected_recipes_per_pool']) != ('tuning',30,5,256,1067,900):
        raise ValueError('Unregistered min5 fusion scope')
    if design['integration_dates'] != ['2017-01-15','2018-07-02','2019-12-17']: raise ValueError('Fixed integration dates differ')
    fr, er, rr, ir, ur = [PROJECT/design[k] for k in ('fusion_reference','evaluation_source','rf_source','innovation_source','rf_uncertainty_source')]
    fp=read_plan(fr,design['fusion_reference_signature']); ep=read_plan(er,design['evaluation_signature'])
    rp=read_plan(rr,design['rf_signature']); ip=read_plan(ir,fp['source_signatures']['innovations']); up=read_plan(ur,design['rf_uncertainty_signature'])
    fs,es,rs,isum,us=[completed(root) for root in (fr,er,rr,ir,ur)]
    for root,plan in ((er,ep),(rr,rp),(ur,up)): independent(root,plan)
    if (ep['verification_subset'] or rp['verification_subset'] or ip['verification_subset'] or fp['moments_only']
        or ep['dates'] != rp['dates'] or ep['dates'] != ip['dates'] or ep['dates'] != fp['dates'] or ep['dates'] != up['dates']
        or len(ep['dates']) != 1067 or ep['minimum_native'] != 5 or rp['evaluation_minimum_native'] != 5
        or rp['evaluation_signature'] != ep['signature'] or design['pools'] != fp['pools']):
        raise ValueError('Complete common min5 calendar and population required')
    if fp['minimum_native'] != 1 or fp['window_minutes'] != 30 or fp['numerical_contract'] != design['numerical_contract']:
        raise ValueError('Original fixed numerical contract differs')
    recipes=catalogue(fp['candidates'])
    if recipes != fp['recipes'] or len(recipes) != 900: raise ValueError('Original complete recipe identities required')
    paths=[config,Path(__file__),PROJECT/design['numerical_contract']]
    paths += [PROJECT/n for n in ['scripts/verify_fusion_min5.py','tests/test_fusion_min5.py','src/revision/fusion_evaluation.py',
        'src/revision/fusion_family.py','src/revision/fusion_numerics.py','src/revision/fusion_uncertainty.py',
        'src/revision/balanced_statistics.py','src/revision/rf_stage_a.py','src/revision/temporal_support.py',
        'src/revision/tuning_inputs.py','scripts/run_rf_stage_a.py','scripts/run_rf_seed_confirmation.py',
        'scripts/prepare_tuning_target_samples.py','scripts/run_rf_min5_uncertainty.py','scripts/run_rf_paired_uncertainty.py',
        'src/revision/build_daily_features.py','src/revision/tuning_masks.py']]
    for root in (fr,er,rr,ir,ur):paths += [root/n for n in ('plan.json','summary.json','completion_audit.json')]
    for root in (er,rr,ur):paths.append(root/'independent_verification.json')
    # Freeze the source preparation code as well as the outputs actually consumed.
    hashes={**ip['input_and_code_sha256']}; offsets={}; cache_hashes=es['day_manifest_sha256']; models=[]
    if sorted(cache_hashes) != ep['dates'] or rs['models'] != 72 or rs['baselines'] != 8: raise ValueError('Completed source scope differs')
    for pool in design['pools']:
        mr=er/'matrices'/pool
        paths += consumed_files(mr,es['matrix_manifest_sha256'][pool],ep['signature'],
            ['source_manifests.json','date_offsets.json','evaluation_identity.parquet','eval_X.npy','eval_y.npy'])
        if json.loads((mr/'source_manifests.json').read_text()) != cache_hashes: raise ValueError('Matrix/day source identity differs')
        saved_offsets=json.loads((mr/'date_offsets.json').read_text())
        f=pd.read_parquet(mr/'evaluation_identity.parquet',columns=IDENTITY_COLUMNS+['matrix_row','observed_native_pixels'])
        np.testing.assert_array_equal(f.matrix_row,np.arange(len(f)))
        if not f.observed_native_pixels.ge(5).all() or sorted(f.date.unique()) != ep['dates']: raise ValueError('Native5 target scope differs')
        offsets[pool]={};offset=0
        for day,part in f.groupby('date',sort=True):
            np.testing.assert_array_equal(part.matrix_row,np.arange(offset,offset+len(part)))
            if saved_offsets[day]['start'] != offset or saved_offsets[day]['rows'] != len(part): raise ValueError('Date offset differs')
            offsets[pool][day]=dict(start=offset,rows=len(part),identity_sha256=identity_digest(part));offset+=len(part)
        for candidate in fp['candidates']:
            mid=pool+'__'+candidate['architecture']+'__'+candidate['sampling_arm']; rid='n1__'+mid
            matches=[m for m in rp['models'] if m['result_id']==rid]
            if len(matches)!=1 or not matches[0]['save_tree_dispersion'] or matches[0]['training_minimum_native']!=1:
                raise ValueError('Unchanged original background and dispersion required')
            mf=rr/'models'/rid;digest=rs['model_manifest_sha256'][rid]
            paths += consumed_files(mf,digest,rp['signature'],['predictions.npy','tree_sd.npy','case_metrics.parquet','date_mse.parquet','summary.json','audit.json'])
            models.append(dict(model_id=mid,source_result_id=rid,pool=pool,**candidate,model_manifest_sha256=digest))
    if not moments_only:
        vr=PROJECT/design['integration_root'];vp=read_plan(vr);vs=completed(vr);independent(vr,vp);identity(vp)
        if not vp['moments_only'] or vs['fusion_scores_computed'] or vs['days']!=3 or vp['models']!=models or vp['recipes']!=recipes:
            raise ValueError('Independent moments-only min5 integration required')
        paths += [vr/n for n in ('plan.json','summary.json','completion_audit.json','independent_verification.json')]
    plan={**contract,**design,'stage':'fusion_min5_evaluation','implementation_version':1,'moments_only':moments_only,
        'dates':design['integration_dates'] if moments_only else ep['dates'],'verification_subset':moments_only,
        'recipes':recipes,'candidates':fp['candidates'],'models':models,'feature_names':rp['feature_names'],
        'evaluation_offsets':offsets,'evaluation_cache_manifest_sha256':cache_hashes,
        'source_signatures':{'innovations':ip['signature'],'rf_min5_evaluation':rp['signature'],'native5_inputs':ep['signature']},
        'input_and_code_sha256':{**hashes,**{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}}
    plan['signature']=signature(plan);return plan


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
            base = c['architecture']+'__'+c['sampling_arm']; mid = pool+'__'+base; root = PROJECT/plan['rf_source']/'models'/('n1__'+mid)
            STATE['arrays'][pool]['backgrounds'][base] = np.load(root/'predictions.npy', mmap_mode='r')
            STATE['arrays'][pool]['dispersions'][base] = np.load(PROJECT/plan['gate_source']/'models'/('n1__'+mid)/'tree_sd.npy', mmap_mode='r')
            if not plan['moments_only']:
                STATE['reference_cases'][mid] = pd.read_parquet(root/'case_metrics.parquet').set_index(['date', 'case_id'])
                STATE['reference_risks'][mid] = pd.read_parquet(root/'date_mse.parquet')['n1__'+mid]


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
    selection, reduced = temporal_reductions(frame, tokens, plan['window_minutes'], plan['minimum_native'])
    cache = check_cache(plan, day); temp.mkdir(parents=True); details = {}; background_checks = 0
    for pool in plan['pools']:
        tick = time.monotonic()
        targets, links, cases = [pd.read_parquet(cache/(pool+'_'+name+'.parquet')) for name in ('targets', 'links', 'cases')]
        validate_cases(cases, masks, day, pool)
        if not cases.minimum_native.eq(5).all() or not targets.observed_native_pixels.ge(5).all(): raise ValueError('Native5 cached target/case population differs')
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
    p.add_argument('--workers', type=int, default=8); p.add_argument('--moments-only', action='store_true'); p.add_argument('--register-only', action='store_true'); p.add_argument('--verify-after', action='store_true')
    args = p.parse_args(); run(args.config.resolve(), args.out_dir.resolve(), args.workers, args.moments_only, args.register_only)

    if args.verify_after and not args.register_only:
        subprocess.run([sys.executable,str(PROJECT/'scripts/verify_fusion_min5.py'),'--root',str(args.out_dir.resolve())],cwd=PROJECT,check=True)
