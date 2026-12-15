#!/usr/bin/env python3
"""Independent source-to-cache and matrix verification for all min5 dates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from scripts.run_rf_stage_a import identity
from scripts.prepare_tuning_target_samples import checked_input
from scripts.prepare_tuning_min5_inputs import completed


def day_checks(task):
    root, plan, day = task; root = Path(root)
    sources = {}
    for key, names in [('sample_source', ['memberships.parquet', 'populations.parquet']),
        ('feature_source', ['features.parquet']), ('distance_source', ['distances.parquet']), ('mask_source', ['masks.npz', 'cases.parquet'])]:
        source = PROJECT/plan[key]; summary = json.loads((source/'summary.json').read_text())
        folder, record, digest = checked_input(source, summary, day, names); sources[key] = folder
        if json.loads((root/'cache/evaluation'/day/'manifest.json').read_text())['inputs'][key] != digest:
            raise ValueError('Recorded source manifest differs')
    members = pd.read_parquet(sources['sample_source']/'memberships.parquet')
    pops = pd.read_parquet(sources['sample_source']/'populations.parquet')
    source = pd.read_parquet(sources['feature_source']/'features.parquet').set_index('target_id')
    distances = pd.read_parquet(sources['distance_source']/'distances.parquet').set_index('membership_row')
    original_cases = pd.read_parquet(sources['mask_source']/'cases.parquet').set_index('case_id')
    with np.load(sources['mask_source']/'masks.npz', allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(), z['masks']))
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z:
        primary = ~z['primary_excluded'].ravel()
        allowed = {'primary': primary, **{p: primary & z[p+'_validation'].ravel() for p in ('west', 'central', 'east')}}
    total = cases_checked = different_prefixes = 0
    for pool in ('primary', 'west', 'central', 'east'):
        cache = root/'cache/evaluation'/day
        targets, links, cases = [pd.read_parquet(cache/f'{pool}_{n}.parquet') for n in ('targets', 'links', 'cases')]
        population = pops.loc[pops.pool.eq(pool) & pops.minimum_native.eq(5)].set_index('case_id')
        chosen = members.loc[members.pool.eq(pool) & members.minimum_native.eq(5) & members.sample_rank.between(1, 256)]
        np.testing.assert_array_equal(links.membership_row, chosen.index)
        np.testing.assert_array_equal(targets.target_id, sorted(set(chosen.target_id)))
        for column in targets:
            expected = np.repeat(day, len(targets)) if column == 'date' else (targets.target_id if column == 'target_id' else source.loc[targets.target_id, column])
            np.testing.assert_array_equal(targets[column], expected)
        if not targets.observed_native_pixels.ge(5).all() or not targets.date.eq(day).all(): raise ValueError('Native/date exclusion failed')
        grid = targets.flat_grid_index.to_numpy(int)
        if not allowed[pool][grid].all(): raise ValueError('Geographic exclusion failed')
        np.testing.assert_array_equal(cases.case_id, sorted(original_cases.index))
        for row in cases.itertuples():
            pop = population.loc[row.case_id]; sel = chosen.loc[chosen.case_id.eq(row.case_id)]
            indices = links.loc[links.case_row.eq(row.Index), 'eval_row'].to_numpy(int)
            if (row.N, row.n_256) != (int(pop.N), min(int(pop.N), 256)) or len(indices) != row.n_256 or row.arm != original_cases.loc[row.case_id, 'arm']:
                raise ValueError('Independent case population mismatch')
            np.testing.assert_array_equal(targets.target_id.to_numpy()[indices], sel.target_id)
            np.testing.assert_array_equal(np.sort(sel.sample_rank), np.arange(1, len(sel)+1))
            if row.N:
                if row.ipw_256 != row.N / len(sel): raise ValueError('Independent weight mismatch')
            elif not np.isnan(row.ipw_256): raise ValueError('Empty population weight mismatch')
            # Test packed little-endian bits directly, independently of unpackbits.
            ids = grid[indices]; packed = masks[row.case_id]
            if not ((packed[ids//8] >> (ids % 8)) & 1).all(): raise ValueError('Withheld-mask membership differs')
            n1_ids = members.loc[members.pool.eq(pool) & members.minimum_native.eq(1) & members.case_id.eq(row.case_id) & members.sample_rank.le(256), 'target_id'].to_numpy()
            filtered = n1_ids[source.loc[n1_ids, 'observed_native_pixels'].to_numpy() >= 5]
            different_prefixes += int(set(filtered) != set(sel.target_id))
            cases_checked += 1
        for name in distances.columns:
            np.testing.assert_array_equal(links[name], distances.loc[links.membership_row, name])
        np.testing.assert_array_equal(links.sample_rank, chosen.sample_rank)
        np.testing.assert_array_equal(cases.case_id.to_numpy()[links.case_row], chosen.case_id)
        total += len(links)
    return {'date': day, 'membership_rows': total, 'cases': cases_checked, 'own_n5_prefix_differs_from_filtered_n1_cases': different_prefixes}


def matrix_checks(root, plan):
    rows = comparisons = 0
    for pool in ('primary', 'west', 'central', 'east'):
        matrix = root/'matrices'/pool; X = np.load(matrix/'eval_X.npy', mmap_mode='r'); y = np.load(matrix/'eval_y.npy', mmap_mode='r')
        ids = pd.read_parquet(matrix/'evaluation_identity.parquet'); links = pd.read_parquet(matrix/'links.parquet'); cases = pd.read_parquet(matrix/'cases.parquet')
        offsets = json.loads((matrix/'date_offsets.json').read_text()); source_hashes = json.loads((matrix/'source_manifests.json').read_text())
        position = case_position = link_position = 0
        for day in plan['dates']:
            cache = root/'cache/evaluation'/day
            t, l, c = [pd.read_parquet(cache/f'{pool}_{n}.parquet') for n in ('targets', 'links', 'cases')]
            n = len(t); m = len(l); actual = ids.iloc[position:position+n]; linked = links.iloc[link_position:link_position+m]
            expected_offset = {'start': position, 'rows': n, 'case_start': case_position, 'cases': len(c)}
            if offsets[day] != expected_offset or source_hashes[day] != sha256_file(cache/'manifest.json'): raise ValueError('Matrix source/offset mismatch')
            np.testing.assert_array_equal(X[position:position+n], t[plan['feature_names']].to_numpy('f4'))
            np.testing.assert_array_equal(y[position:position+n], t.maiac_aod.to_numpy('f8'))
            for name in ids:
                expected = np.arange(position, position+n) if name == 'matrix_row' else t[name]
                np.testing.assert_array_equal(actual[name], expected)
            for name in links:
                if name == 'date': expected = np.repeat(day, m)
                elif name == 'eval_row': expected = l[name] + position
                elif name == 'case_row': expected = l[name] + case_position
                else: expected = l[name]
                np.testing.assert_array_equal(linked[name], expected)
            pd.testing.assert_frame_equal(cases.iloc[case_position:case_position+len(c)].reset_index(drop=True), c)
            position += n; case_position += len(c); link_position += m; comparisons += 1
        if position != len(y) or position != len(ids) or case_position != len(cases) or link_position != len(links): raise ValueError('Matrix total mismatch')
        rows += position
        print('INDEPENDENT MATRIX '+pool, flush=True)
    return {'matrix_target_rows': rows, 'matrix_day_pool_comparisons': comparisons}


def main(root, workers=8):
    plan = json.loads((root/'plan.json').read_text()); identity(plan); completed(root, plan)
    if (root/'independent_verification.json').exists():
        report = json.loads((root/'independent_verification.json').read_text())
        if report['plan_signature'] != plan['signature'] or report['state'] != 'passed': raise ValueError('Previous verification differs')
        print('Independent verification already complete.', flush=True); return
    with ProcessPoolExecutor(max_workers=min(workers, len(plan['dates']))) as executor:
        results = list(executor.map(day_checks, [(str(root), plan, d) for d in plan['dates']], chunksize=1))
    matrix = matrix_checks(root, plan)
    if not sum(r['own_n5_prefix_differs_from_filtered_n1_cases'] for r in results): raise ValueError('No separate-population sampling witness')
    files = [f for f in root.rglob('*') if f.is_file() and f.name not in ('.run.lock', 'run.log', 'status.json', 'independent_verification.json') and 'incomplete' not in f.parts]
    before = {str(f.relative_to(root)): sha256_file(f) for f in files}
    command = [sys.executable, str(PROJECT/'scripts/prepare_tuning_min5_inputs.py'), '--config', str(PROJECT/'config/tuning_min5_inputs_v1.json'), '--out-dir', str(root), '--workers', '1']
    if plan['verification_subset']: command.append('--integration')
    subprocess.run(command, cwd=PROJECT, check=True, capture_output=True, text=True)
    if before != {str(f.relative_to(root)): sha256_file(f) for f in files}: raise ValueError('Completed resume changed outputs')
    identity(plan)
    report = {'state': 'passed', 'plan_signature': plan['signature'], 'completed_utc': now(),
        'checks': {'independent_min5_prefixes_all_dates': True, 'exact_population_weights_and_empty_cases': True,
            'all_source_feature_values_and_identities': True, 'independent_packed_mask_bit_checks': True,
            'all_support_windows_match_original_membership_rows': True, 'four_persisted_matrices_all_values': True,
            'cross_date_links_and_offsets': True, 'completed_resume_unchanged': True, 'frozen_code_identity': True},
        'dates': len(results), 'membership_rows_checked': sum(r['membership_rows'] for r in results),
        'case_populations_checked': sum(r['cases'] for r in results),
        'own_n5_prefix_differs_from_filtered_n1_cases': sum(r['own_n5_prefix_differs_from_filtered_n1_cases'] for r in results),
        **matrix, 'unchanged_files_on_resume': len(files), 'model_scores_computed': False, 'scientific_closure': False}
    atomic_json(root/'independent_verification.json', report); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out-dir', type=Path, required=True); p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(); main(a.out_dir.resolve(), a.workers)
