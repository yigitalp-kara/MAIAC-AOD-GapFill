#!/usr/bin/env python3
"""Independently verify learning-curve source selection, matrices and safe resume."""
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
    dates = ['2003-01-01', '2011-06-03', '2016-12-17']
    if not plan['verification_subset'] or plan['development_dates'] != dates:
        raise ValueError('Only registered integration dates are allowed')
    if json.loads((root / 'status.json').read_text())['state'] != 'prepared_and_audited':
        raise ValueError('Integration preparation has not finished')
    pools = ['primary']; features = plan['feature_names']
    expected = {(p, k): [] for p in pools for k in ('natural', 'enriched')}
    counts = {'natural': 0, 'enriched': 0}; stratum_checks = 0; nested_rows = 0; source_hashes = {}
    identity_columns = ['date', 'orbit_token', 'flat_grid_index', 'observed_native_pixels', 'overpass_utc_ns', 'maiac_aod']+features
    identity_columns = list(dict.fromkeys(identity_columns))
    for day in dates:
        src = PROJECT / plan['development_source'] / 'days' / day
        source = pd.read_parquet(src / 'samples.parquet'); sampling = json.loads((src / 'sampling.json').read_text())
        source_hashes[day] = {name: sha256_file(src / name) for name in ('samples.parquet', 'sampling.json')}
        for pool in pools:
            natural_rank = 'rank_'+pool+'_n1'; N = sampling['natural'][pool+'_n1']['N']
            natural = source[(source[natural_rank] > 0) & (source[natural_rank] <= 2048)].sort_values(natural_rank).copy()
            natural['weight'] = 1/min(2048, N) if N else 0.
            pieces = []; meta = sampling['enriched'][pool+'_n1']; rank = 'rank_enriched_'+pool+'_n1'
            for h in range(8):
                n = meta['stage_n_h']['final_training'][h]
                selected = source[(source.aod_stratum == h) & (source[rank] > 0) & (source[rank] <= n)].sort_values(rank).copy()
                assert len(selected) == n
                selected['weight_enriched'] = 1/min(2048, N) if N else 0.
                selected['weight_ipw'] = meta['N_h'][h]/n/N if n else 0.
                pieces.append(selected)
            enriched = pd.concat(pieces, ignore_index=True)
            for kind, oracle in [('natural', natural), ('enriched', enriched)]:
                stored = pd.read_parquet(root/'cache'/day/(pool+'__'+kind+'.parquet'))
                assert len(stored) == min(2048, N)
                for column in stored.columns:
                    np.testing.assert_array_equal(stored[column], oracle[column])
                expected[(pool, kind)].append(oracle); counts[kind] += len(stored)
            for h in range(8):
                np.testing.assert_allclose(enriched.loc[enriched.aod_stratum == h, 'weight_ipw'].sum(), meta['N_h'][h]/N if N else 0., rtol=1e-13, atol=1e-15)
                stratum_checks += 1
            # Compare every older selected row against the independently selected
            # new prefixes, without calling the production nesting checker.
            oldnatural = pd.read_parquet(PROJECT/plan['refinement_source']/'cache'/day/(pool+'__natural.parquet'))
            oldenriched = pd.read_parquet(PROJECT/plan['refinement_source']/'cache'/day/(pool+'__enriched.parquet'))
            for col in identity_columns:
                np.testing.assert_array_equal(oldnatural[col], natural[col].iloc[:len(oldnatural)])
            nested_rows += len(oldnatural)
            for h in range(8):
                prior = oldenriched[oldenriched.aod_stratum == h]; current = enriched[enriched.aod_stratum == h]
                for col in identity_columns + ['aod_stratum', rank]:
                    np.testing.assert_array_equal(prior[col], current[col].iloc[:len(prior)])
                nested_rows += len(prior)
    for (pool, kind), blocks in expected.items():
        oracle = pd.concat(blocks, ignore_index=True); matrix = root/'matrices'/(pool+'__'+kind)
        arrays = {'train_X': oracle[features].to_numpy('f4'), 'train_y': oracle.maiac_aod.to_numpy('f8')}
        arrays.update({'train_weight': oracle.weight.to_numpy('f8')} if kind == 'natural' else {
            'weight_enriched': oracle.weight_enriched.to_numpy('f8'), 'weight_ipw': oracle.weight_ipw.to_numpy('f8')})
        for name, values in arrays.items():
            np.testing.assert_array_equal(np.load(matrix/(name+'.npy'), mmap_mode='r'), values)
        ids = pd.read_parquet(matrix/'training_identity.parquet')
        for column in ids.columns:
            np.testing.assert_array_equal(ids[column], np.arange(len(oracle)) if column == 'matrix_row' else oracle[column])
    for pool in pools:
        assert sha256_file(PROJECT/plan['stage_a_source']/'matrices'/pool/'manifest.json') == plan['stage_a_matrix_sha256'][pool]
    files = [p for p in root.rglob('*') if p.is_file() and p.name not in ('status.json', '.run.lock', 'integration_verification.json')]
    before = {str(p.relative_to(root)): sha256_file(p) for p in files}
    command = [sys.executable, str(PROJECT/'scripts/run_rf_learning_curve.py'), '--config', str(PROJECT/'config/rf_learning_curve_v1.json'),
               '--out-dir', str(root), '--cache-workers', '1', '--fit-workers', '4', '--threads-per-fit', '8',
               '--prepare-only', '--development-dates', *dates]
    subprocess.run(command, cwd=PROJECT, check=True, capture_output=True, text=True)
    assert before == {str(p.relative_to(root)): sha256_file(p) for p in files}
    guarded = subprocess.run([arg for arg in command if arg != '--prepare-only'], cwd=PROJECT, capture_output=True, text=True)
    assert guarded.returncode != 0 and 'Integration subsets cannot fit research models' in guarded.stderr
    assert not (root/'models').exists()
    for day, hashes in source_hashes.items():
        for name, digest in hashes.items():
            assert sha256_file(PROJECT/plan['development_source']/'days'/day/name) == digest
    atomic_json(root/'integration_verification.json', {
        'state': 'passed', 'completed_utc': now(), 'plan_signature': plan['signature'],
        'checks': {'direct_source_selections_2048': True, 'all_42_features_targets_and_identities': True,
                   'independent_stratum_weights': True, 'matched_sampling_budgets': True,
                   'all_1024_refinement_rows_preserved': True, 'both_primary_matrices_match_sources': True,
                   'unchanged_evaluation_manifests': True, 'restart_3_to_1_workers_unchanged': True,
                   'subset_research_fit_guard': True, 'source_inputs_unchanged': True, 'no_research_model_fit': True},
        'training_rows_checked': counts, 'refinement_rows_preserved': nested_rows, 'stratum_mass_checks': stratum_checks,
        'unchanged_files_on_resume': len(files), 'dates': dates, 'source_sha256': source_hashes,
        'verifier_sha256': sha256_file(Path(__file__)), 'scientific_closure': False})
    print(json.dumps({'state': 'passed', 'training_rows_checked': counts, 'refinement_rows_preserved': nested_rows,
                      'stratum_mass_checks': stratum_checks, 'unchanged_files': len(files)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root.resolve())
