#!/usr/bin/env python3
"""Audit completed development weighting outputs without selecting a target."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def audit(root, compare=None):
    root = root.resolve()
    plan = json.loads((root/'plan.json').read_text())
    state = json.loads((root/'status.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    checks = {}

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise ValueError(f'Weighting completion audit failed: {name}')

    check('complete_and_identical_signatures', state['state'] == summary['state'] == 'complete'
          and state['signature'] == summary['signature'] == plan['signature'])
    check('calendar_complete', set(state['completed_dates']) == set(plan['dates']))
    check('development_only', all(2003 <= int(d[:4]) <= 2016 for d in plan['dates']))
    check('no_final_test_fit_or_target_selection', not any(state[k] for k in
          ['final_test_values_opened', 'model_fit_performed', 'target_selected', 'scientific_reviewer_closure']))
    check('source_fingerprints', all(sha256_file(PROJECT/k) == v for k, v in plan['source_sha256'].items()))
    catalog = Path(plan['source_catalog'])
    check('reference_manifest', sha256_file(catalog/'manifest.json') == plan['reference_manifest_sha256'])
    frames, references = [], []
    for day in plan['dates']:
        r = json.loads((root/'days'/f'{day}.json').read_text())
        assert r['signature'] == plan['signature'], day
        assert sha256_file(root/'days'/f'{day}.parquet') == r['parquet_sha256'], day
        assert sha256_file(catalog/'days'/f'{day}.json') == plan['reference_day_sha256'][day], day
        source = json.loads((catalog/'days'/f'{day}.json').read_text())
        assert sha256_file(catalog/'days'/f'{day}.parquet') == source['parquet_sha256'], day
        frame = pd.read_parquet(root/'days'/f'{day}.parquet')
        reference = pd.read_parquet(catalog/'days'/f'{day}.parquet')
        assert len(frame) == r['result_rows'] and len(reference) == r['reference_rows'], day
        frames.append(frame); references.append(reference)
    check('daily_outputs_and_reference_checksums', True)
    f = pd.concat(frames, ignore_index=True)
    base = pd.concat(references, ignore_index=True)
    pd.testing.assert_frame_equal(f, pd.read_parquet(root/'station_overpass_weights.parquet'))
    check('combined_file_equals_daily_outputs', True)
    keys = ['date', 'AERONET_Site', 'overpass_utc', 'platform']
    cols = keys+['station_geometry_covered', 'aeronet_n', 'aeronet_aod550']
    pd.testing.assert_frame_equal(f[cols].drop_duplicates().sort_values(keys).reset_index(drop=True),
                                  base[cols].sort_values(keys).reset_index(drop=True))
    check('reference_clock_platform_and_AERONET_exact', True)
    check('complete_factorial', (f.groupby(keys).size() == len(plan['variants'])*7*2).all())
    check('no_duplicate_results', not f.duplicated(keys+['variant', 'pixel_policy', 'support']).any())
    check('variant_set', set(f.variant) == {v['id'] for v in plan['variants']})
    common = f[f.pixel_policy == 'common_pixels']
    check('same_pixel_and_cell_counts_across_common_methods',
          (common.groupby(keys+['support'])[['used_native_pixels', 'used_grid_cells']].nunique() == 1).all().all())
    check('used_pixels_within_support', (f.used_native_pixels <= f.support_valid_target_pixels).all())
    check('common_pixels_within_support', (f.support_common_valid_pixels <= f.support_valid_target_pixels).all())
    check('no_infinite_predictions', not np.isinf(f.prediction.to_numpy()).any())
    check('summary_counts', summary['reference_rows'] == len(base) and summary['result_rows'] == len(f))
    metrics = pd.read_csv(root/'metrics.csv')
    contrasts = json.loads((root/'paired_contrasts.json').read_text())
    check('date_cluster_bootstrap', contrasts['cluster_unit'] == 'calendar_date' and
          all(c['repetitions'] == plan['bootstrap_repetitions'] for c in contrasts['contrasts']))
    check('metric_and_contrast_counts', len(metrics) == summary['metric_rows'] and
          len(contrasts['contrasts']) == summary['paired_contrasts'])
    if compare:
        old = pd.read_parquet(compare/'station_overpass_weights.parquet')
        order = keys+['variant', 'pixel_policy', 'support']
        values = ['prediction', 'used_native_pixels', 'used_grid_cells']
        shared_dates = set(old.date) & set(f.date)
        check('comparison_has_shared_dates', bool(shared_dates))
        pd.testing.assert_frame_equal(old.loc[old.date.isin(shared_dates), order+values].sort_values(order).reset_index(drop=True),
                                      f.loc[f.date.isin(shared_dates), order+values].sort_values(order).reset_index(drop=True))
        check('previous_smoke_predictions_unchanged', True)
    panel = metrics[(metrics.stratum == 'overall') & (metrics.pixel_policy == 'common_pixels') &
                    (metrics['sample'] == 'all_method_common_rows')]
    panel.to_csv(root/'overall_common_sample_metrics.csv', index=False)
    report = {'state': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
              'checks': checks, 'days': len(plan['dates']), 'reference_rows': len(base),
              'reference_AERONET_rows': int(np.isfinite(base.aeronet_aod550).sum()),
              'result_rows': len(f), 'variants': len(plan['variants']),
              'same_station_nominal_UTC_multiple_platform_rows':
                  int(base.duplicated(keys[:-1], keep=False).sum()),
              'scientific_closure': False, 'target_selected': False,
              'scope': 'Development-only weighting diagnostics; same-date observations are dependent. Daily compositing and independent validation remain open.',
              'outputs_sha256': {n: sha256_file(root/n) for n in ['station_overpass_weights.parquet',
                                  'metrics.csv', 'paired_contrasts.json', 'summary.json']},
              'audit_script_sha256': sha256_file(Path(__file__))}
    atomic_json(root/'completion_audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'outputs_sha256'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--compare-run', type=Path)
    a = p.parse_args()
    audit(a.root, a.compare_run)
