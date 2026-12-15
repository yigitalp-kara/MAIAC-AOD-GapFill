#!/usr/bin/env python3
"""Independent real prediction, date/block interval and safe-resume audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from scripts.run_fusion_min5_uncertainty import checked_day, require_completion


def source_prediction_checks(plan):
    fr = PROJECT/plan['fusion_source']; fp = json.loads((fr/'plan.json').read_text())
    complete = require_completion(fr, plan['fusion_signature'])
    days = ['2017-01-15', '2018-07-02', '2019-12-17']; compared = 0
    # Fixed identity/order probes cover every background/gate plus the spatial
    # family at a deterministic stride, irrespective of observed performance.
    selected = [r for i, r in enumerate(fp['recipes']) if r['branch'] in ('background', 'gate') or i % 37 == 0]
    for day in days:
        _, digest = checked_day(plan, day)
        if digest != complete['day_manifest_sha256'][day]: raise ValueError('Independent source completion identity differs')
        cache = PROJECT/fp['evaluation_source']/'cache/evaluation'/day
        if sha256_file(cache/'manifest.json') != fp['evaluation_cache_manifest_sha256'][day]: raise ValueError('Independent target manifest changed')
        cm = json.loads((cache/'manifest.json').read_text()); sm = json.loads((fr/'days'/day/'manifest.json').read_text())
        for pool in fp['pools']:
            for suffix in ('targets', 'links', 'cases'):
                name = pool+'_'+suffix+'.parquet'
                if sha256_file(cache/name) != cm['output_sha256'][name]: raise ValueError('Independent target source changed')
            targets, links, cases = [pd.read_parquet(cache/(pool+'_'+n+'.parquet')) for n in ('targets', 'links', 'cases')]
            name = pool+'_moments.npz'
            if sha256_file(fr/'days'/day/name) != sm['output_sha256'][name]: raise ValueError('Moment source changed')
            with np.load(fr/'days'/day/name, allow_pickle=False) as z: moments = {k: z[k] for k in z.files}
            scores = pd.read_parquet(fr/'days'/day/(pool+'_case_metrics.parquet')).set_index(['model', 'case_id'])
            qi, ci = links.eval_row.to_numpy(int), links.case_row.to_numpy(int)
            truth = targets.maiac_aod.to_numpy('f8')[qi]; cams = targets.cams_aod550.to_numpy('f8')[qi]
            off = fp['evaluation_offsets'][pool][day]; lo, hi = off['start'], off['start']+off['rows']
            backgrounds = {}; dispersions = {}
            for c in fp['candidates']:
                base = c['architecture']+'__'+c['sampling_arm']; mid = 'n1__'+pool+'__'+base
                backgrounds[base] = np.load(PROJECT/fp['rf_source']/'models'/mid/'predictions.npy', mmap_mode='r')[lo:hi][qi]
                dispersions[base] = np.load(PROJECT/fp['gate_source']/'models'/mid/'tree_sd.npy', mmap_mode='r')[lo:hi][qi]
            for r in selected:
                prediction = cams.copy() if r['base'] is None else backgrounds[r['base']].copy()
                if r['gate'] is not None: prediction = np.where(dispersions[r['base']] < r['gate'], prediction, cams)
                if r['kernel'] is not None:
                    k = r['kernel']; z = np.clip((moments['nearest_km'][k]-r['L'])/(r['L']*(r['taper_end']-1)), 0, 1)
                    weight = np.clip((1-np.exp(-moments['density'][k]/r['density_constant']))*(1-3*z*z+2*z*z*z), 0, 1)
                    analysis = moments['observation'][k] if r['branch'] == 'spatial_only' else cams+moments['innovation'][k]
                    use = weight > 0; prediction[use] = prediction[use]*(1-weight[use])+weight[use]*analysis[use]
                for row, case in cases.iterrows():
                    use = ci == row; n = int(use.sum()); factor = case.N/n if n else 0.
                    error = prediction[use]-truth[use]
                    expected = [factor*np.sum(error**2), factor*np.sum(error), factor*np.sum(np.abs(error))]
                    actual = scores.loc[(pool+'__'+r['recipe'], case.case_id), ['weighted_sse', 'weighted_error', 'weighted_absolute_error']]
                    np.testing.assert_allclose(actual.to_numpy(float), expected, rtol=1e-11, atol=1e-9); compared += 1
        print('INDEPENDENT PREDICTIONS '+day, flush=True)
    return compared, len(selected)


def main(root):
    plan = json.loads((root/'plan.json').read_text()); summary = json.loads((root/'summary.json').read_text())
    if summary['state'] != 'complete' or summary['reported_results'] != 4600 or summary['contrasts'] != 130470: raise ValueError('Complete fixed analysis required')
    risks = pd.read_parquet(root/'date_mse.parquet'); meta = pd.read_parquet(root/'catalogue.parquet'); contrasts = pd.read_parquet(root/'contrasts.parquet')
    if risks.index.tolist() != plan['dates'] or risks.columns.tolist() != meta.result_id.tolist(): raise ValueError('Result/date identity differs')
    checked_cases, recipe_probes = source_prediction_checks(plan)
    for row in meta[(meta.kind == 'fusion') & (meta.pool == 'four_contexts')].itertuples():
        ids = ['fusion::'+row.recipe+'::'+p for p in ('primary', 'west', 'central', 'east')]
        np.testing.assert_allclose(risks[row.result_id], sum(risks[rid].to_numpy() for rid in ids)/4, rtol=1e-14, atol=1e-15)
    external = pd.read_parquet(PROJECT/plan['rf_source']/'date_mse.parquet')
    ids = meta.loc[meta.kind.ne('fusion'), 'result_id'].tolist()
    pd.testing.assert_frame_equal(risks[ids], external[ids])
    for row in meta[(meta.kind.ne('fusion')) & meta.pool.eq('four_contexts')].itertuples():
        members = [row.result_id.rsplit('::',1)[0]+'::'+p for p in ('primary','west','central','east')]
        np.testing.assert_allclose(risks[row.result_id], sum(risks[rid].to_numpy() for rid in members)/4, rtol=1e-14, atol=1e-15)
    positions = {rid: i for i, rid in enumerate(meta.result_id)}; n = len(risks); reps = plan['repetitions']
    interval_rows = direct = 0; values = risks.to_numpy(); point = np.sqrt(values.mean(axis=0))
    for method in plan['methods']:
        folder = root/'methods'/method; rng = np.random.default_rng(plan['seed'])
        if method == 'utc_date': indices = rng.integers(n, size=(reps, n)); starts = np.empty((reps, 0), dtype=int)
        else:
            starts = rng.integers(n-28+1, size=(reps, (n+27)//28))
            indices = np.array([[i for first in row for i in range(first, first+28)][:n] for row in starts], dtype='i4')
        np.testing.assert_array_equal(np.load(folder/'date_indices.npy'), indices)
        np.testing.assert_array_equal(np.load(folder/'block_starts.npy'), starts)
        samples = np.load(folder/'bootstrap_rmse.npy', mmap_mode='r')
        for k in (0, 1, 127, 128, reps//2, reps-1):
            manual = np.sqrt(values[indices[k]].mean(axis=0))
            np.testing.assert_allclose(samples[k], manual, rtol=1e-13, atol=1e-15); direct += 1
        metrics = pd.read_parquet(folder/'rmse_intervals.parquet')
        if metrics.result_id.tolist() != meta.result_id.tolist(): raise ValueError('Interval result ordering differs')
        np.testing.assert_allclose(metrics.point_rmse, point, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(metrics.bootstrap_mean_rmse, samples.mean(axis=0), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(metrics[['ci95_lower', 'ci95_upper']], np.quantile(samples, [.025, .975], axis=0, method='linear').T, rtol=1e-13, atol=1e-15)
        pairs = pd.read_parquet(folder/'paired_intervals.parquet')
        pd.testing.assert_frame_equal(pairs[list(contrasts)], contrasts)
        for row in pairs.itertuples():
            c, r = positions[row.candidate], positions[row.reference]; diff = samples[:, c]-samples[:, r]
            expected = [point[c]-point[r], diff.mean(), *np.quantile(diff, [.025, .975], method='linear')]
            np.testing.assert_allclose([row.point_difference, row.bootstrap_mean_difference, row.ci95_lower, row.ci95_upper], expected, rtol=1e-12, atol=1e-14)
            interval_rows += 1
        exposure = pd.read_parquet(folder/'date_exposure.parquet')
        np.testing.assert_array_equal(exposure.mean_selections_per_repetition, np.bincount(indices.ravel(), minlength=n)/reps)
        if pairs.multiplicity_adjusted.any() or not pairs.exploratory_tuning.all() or pairs.production_selection.any(): raise ValueError('Interpretation flags differ')
        print('INDEPENDENT INTERVALS '+method, flush=True)
    files = [p for p in root.rglob('*') if p.is_file() and p.name not in ('status.json', '.run.lock', 'independent_verification.json', 'run.log')]
    before = {str(p.relative_to(root)): sha256_file(p) for p in files}
    subprocess.run([sys.executable, str(PROJECT/'scripts/run_fusion_min5_uncertainty.py'), '--config', str(PROJECT/'config/fusion_min5_uncertainty_v1.json'),
        '--out-dir', str(root), '--workers', '1'], cwd=PROJECT, check=True, capture_output=True, text=True)
    if before != {str(p.relative_to(root)): sha256_file(p) for p in files}: raise ValueError('Completed resume changed outputs')
    record = {'state': 'passed', 'verified_utc': now(), 'plan_signature': plan['signature'],
        'source_case_prediction_comparisons': checked_cases, 'recipe_probes_per_pool_date': recipe_probes,
        'direct_multivariate_replicates': direct, 'paired_interval_rows_checked': interval_rows, 'unchanged_resume_files': len(files),
        'checks': {'independent_real_signed_predictions_and_case_errors': True, 'all_four_context_means': True, 'all_same_native5_rf_references': True,
            'all_date_and_block_indices': True, 'direct_multivariate_bootstrap_arithmetic': True,
            'all_paired_intervals_and_signs': True, 'separate_point_bootstrap_mean_and_exposure': True,
            'completed_resume_unchanged': True}, 'scientific_closure': False, 'verifier_sha256': sha256_file(Path(__file__))}
    atomic_json(root/'independent_verification.json', record)
    status = json.loads((root/'status.json').read_text()); status.update(state='complete_and_independently_verified', stage=None, verified_utc=now(), updated_utc=now())
    atomic_json(root/'status.json', status); print(json.dumps(record))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True); root = p.parse_args().root.resolve()
    try: main(root)
    except Exception as exc:
        status = json.loads((root/'status.json').read_text()); status.update(state='failed_independent_verification', error=str(exc), updated_utc=now())
        atomic_json(root/'status.json', status); raise
