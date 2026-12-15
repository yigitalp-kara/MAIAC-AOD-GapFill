#!/usr/bin/env python3
"""Independent source-to-matrix and restart checks for three development dates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now


def main(root):
    plan = json.loads((root / 'plan.json').read_text())
    expected_dates = ['2003-01-01', '2011-06-03', '2016-12-17']
    if not plan['verification_subset'] or plan['development_dates'] != expected_dates:
        raise ValueError('Only the registered integration dates are allowed')
    if json.loads((root / 'status.json').read_text())['state'] != 'prepared_and_audited':
        raise ValueError('Integration preparation has not finished')
    pools = ['primary', 'west', 'central', 'east']; features = plan['feature_names']
    expected = {p: [] for p in pools}; natural_expected = {p: [] for p in pools}
    rows_checked = 0; weighted_strata_checked = 0; source_hashes = {}
    for day in expected_dates:
        source_dir = PROJECT / plan['development_source'] / 'days' / day
        source = pd.read_parquet(source_dir / 'samples.parquet')
        sampling = json.loads((source_dir / 'sampling.json').read_text())
        source_hashes[day] = {name: sha256_file(source_dir / name) for name in ('samples.parquet', 'sampling.json')}
        for pool in pools:
            meta = sampling['enriched'][pool + '_n1']; pieces = []
            rank = 'rank_enriched_' + pool + '_n1'; N = sum(meta['N_h'])
            for h in range(8):
                n = meta['stage_n_h']['screening'][h]
                selected = source[(source.aod_stratum == h) & (source[rank] > 0) & (source[rank] <= n)].sort_values(rank).copy()
                assert len(selected) == n
                selected['weight_enriched'] = 1/min(256, N) if N else 0.
                selected['weight_ipw'] = meta['N_h'][h]/n/N if n else 0.
                pieces.append(selected)
            oracle = pd.concat(pieces, ignore_index=True)
            stored = pd.read_parquet(root / 'cache' / day / (pool + '.parquet'))
            for column in stored.columns:
                np.testing.assert_array_equal(stored[column], oracle[column])
            for h in range(8):
                np.testing.assert_allclose(stored.loc[stored.aod_stratum == h, 'weight_ipw'].sum(), meta['N_h'][h]/N if N else 0., rtol=1e-13, atol=1e-15)
                weighted_strata_checked += 1
            assert len(stored) == min(256, sampling['natural'][pool + '_n1']['N'])
            expected[pool].append(oracle)
            natural_rank = 'rank_' + pool + '_n1'
            natural_expected[pool].append(source[source[natural_rank].between(1, 256)].sort_values(natural_rank))
            rows_checked += len(stored)
    natural_rows_checked = 0
    for pool in pools:
        oracle = pd.concat(expected[pool], ignore_index=True); matrix = root / 'matrices' / pool
        for key, values in [('train_X', oracle[features].to_numpy('f4')), ('train_y', oracle.maiac_aod.to_numpy('f8')),
                            ('weight_enriched', oracle.weight_enriched.to_numpy('f8')), ('weight_ipw', oracle.weight_ipw.to_numpy('f8'))]:
            np.testing.assert_array_equal(np.load(matrix / (key + '.npy'), mmap_mode='r'), values)
        ids = pd.read_parquet(matrix / 'training_identity.parquet')
        for col in ('date', 'orbit_token', 'flat_grid_index', 'observed_native_pixels', 'aod_stratum'):
            np.testing.assert_array_equal(ids[col], oracle[col])
        a = PROJECT / plan['stage_a_source'] / 'matrices' / pool
        ids = pd.read_parquet(a / 'training_identity.parquet')
        take = ids.date.isin(expected_dates).to_numpy()
        natural = pd.concat(natural_expected[pool], ignore_index=True)
        np.testing.assert_array_equal(np.load(a / 'train_X.npy', mmap_mode='r')[take], natural[features].to_numpy('f4'))
        np.testing.assert_array_equal(np.load(a / 'train_y.npy', mmap_mode='r')[take], natural.maiac_aod.to_numpy('f8'))
        np.testing.assert_array_equal(ids.loc[take, 'flat_grid_index'], natural.flat_grid_index)
        natural_rows_checked += len(natural)
        assert sha256_file(a / 'manifest.json') == plan['stage_a_matrix_sha256'][pool]
    files = [p for p in root.rglob('*') if p.is_file() and p.name not in ('status.json', '.run.lock', 'integration_verification.json')]
    before = {str(p.relative_to(root)): sha256_file(p) for p in files}
    command = [sys.executable, str(PROJECT / 'scripts/run_rf_stage_b.py'), '--config', str(PROJECT / 'config/rf_stage_b_v1.json'),
               '--out-dir', str(root), '--cache-workers', '1', '--fit-workers', '4', '--threads-per-fit', '8',
               '--prepare-only', '--development-dates', *expected_dates]
    subprocess.run(command, cwd=PROJECT, check=True, capture_output=True, text=True)
    after = {str(p.relative_to(root)): sha256_file(p) for p in files}
    assert before == after
    guarded = subprocess.run([arg for arg in command if arg != '--prepare-only'], cwd=PROJECT, capture_output=True, text=True)
    assert guarded.returncode != 0 and 'Integration subsets cannot fit research models' in guarded.stderr
    assert not (root / 'models').exists()
    atomic_json(root / 'integration_verification.json', {
        'state': 'passed', 'completed_utc': now(), 'plan_signature': plan['signature'],
        'checks': {'direct_source_selection': True, 'all_42_features_and_identities': True,
                   'independent_stratum_weight_arithmetic': True, 'matched_natural_budget': True,
                   'natural_stage_a_matrix_matches_source': True, 'restart_3_to_1_workers_unchanged': True,
                   'subset_research_fit_guard': True, 'no_research_model_fit': True},
        'enriched_rows_checked': rows_checked, 'natural_rows_checked': natural_rows_checked,
        'stratum_mass_checks': weighted_strata_checked, 'unchanged_files_on_resume': len(files),
        'dates': expected_dates, 'source_sha256': source_hashes,
        'verifier_sha256': sha256_file(Path(__file__)), 'scientific_closure': False})
    print(json.dumps({'state': 'passed', 'enriched_rows_checked': rows_checked, 'natural_rows_checked': natural_rows_checked,
                      'stratum_mass_checks': weighted_strata_checked, 'unchanged_files': len(files)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root.resolve())
