#!/usr/bin/env python3
"""Check all masks, source hashes and fragment support partitions after completion."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision import benchmark_masks as masks


def audit(root):
    plan = json.loads((root / 'plan.json').read_text());summary = json.loads((root / 'summary.json').read_text())
    status = json.loads((root / 'status.json').read_text());checks = {}

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise ValueError(name)

    check('complete_matching_signature', status['state'] == summary['state'] == 'complete' and status['signature'] == summary['signature'] == plan['signature'])
    signed = {k: v for k, v in plan.items() if k != 'signature'}
    check('plan_signature', hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest() == plan['signature'])
    check('input_and_code_hashes', all(sha256_file(PROJECT / name) == h for name, h in plan['input_and_code_sha256'].items()))
    check('all_planned_dates', set(plan['dates']) == set(status['completed_dates']) == set(summary['day_manifest_sha256']))
    calendar = pd.read_csv(PROJECT / plan['calendar_design'] / 'calendar.csv').set_index('date')
    check('eligible_development_only', calendar.loc[plan['dates'], 'phase'].eq('development').all() and calendar.loc[plan['dates'], 'phase_eligible'].all())
    check('no_model_fit_or_final_test', not status['model_fit_performed'] and not status['final_test_values_opened'] and not summary['scientific_closure'])
    check('original_protocol_preserved', sha256_file(PROJECT / 'config/revision_protocol.json') == 'a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    masks.init_worker(plan)
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    all_cases, records = [], []
    for index, day in enumerate(plan['dates'], 1):
        folder = root / 'days' / day
        assert sha256_file(folder / 'manifest.json') == summary['day_manifest_sha256'][day]
        record = json.loads((folder / 'manifest.json').read_text());records.append(record)
        assert record['signature'] == plan['signature'] and record['date'] == day
        assert all(sha256_file(folder / name) == h for name, h in record['output_sha256'].items())
        expected, metadata, refs = masks.expected_masks(day)
        tokens, observed, fragment_hash = masks.source_fragments(day)
        source_refs = json.loads((folder / 'source_references.json').read_text())
        assert source_refs == {'days': refs, 'target_fragment_sha256': fragment_hash}
        cases = pd.read_parquet(folder / 'cases.parquet')
        counts = pd.read_parquet(folder / 'fragment_counts.parquet').set_index(['case_id', 'orbit_token'])
        pd.testing.assert_frame_equal(cases[metadata.columns], metadata)
        with np.load(folder / 'masks.npz', allow_pickle=False) as z:
            assert list(z['case_ids']) == cases.case_id.tolist() and np.array_equal(z['masks'], expected)
        primary = masks.STATE['primary']
        before = lookup[observed & primary].sum(axis=1)
        for i, row in cases.iterrows():
            mask = expected[i]
            held = np.bitwise_and(observed, np.bitwise_and(primary, mask))
            retained = np.bitwise_and(observed, np.bitwise_and(primary, np.bitwise_not(mask)))
            withheld_count, retained_count = lookup[held].sum(axis=1), lookup[retained].sum(axis=1)
            assert not np.any(retained & mask) and np.array_equal(held | retained, observed & primary)
            assert np.array_equal(withheld_count + retained_count, before)
            for j, token in enumerate(tokens):
                actual = counts.loc[(row.case_id, str(token))]
                assert actual.initial_primary == before[j] and actual.withheld_primary == withheld_count[j] and actual.retained_primary == retained_count[j]
            assert row.mask_grid_cells == lookup[mask].sum()
            assert row.withheld_primary_fragment_rows == withheld_count.sum() and row.retained_primary_fragment_rows == retained_count.sum()
            assert row.withheld_primary_daily_union == lookup[np.bitwise_or.reduce(held, axis=0)].sum()
            assert row.retained_primary_daily_union == lookup[np.bitwise_or.reduce(retained, axis=0)].sum()
            assert row.empty_primary_target == (withheld_count.sum() == 0)
        assert len(counts) == len(cases) * len(tokens) == record['fragment_count_rows']
        assert record['cases'] == len(cases) and record['cases_by_arm'] == cases.groupby('arm').size().to_dict()
        assert record['empty_cases'] == int(cases.empty_primary_target.sum())
        assert record['output_data_bytes'] == sum((folder / name).stat().st_size for name in record['output_sha256'])
        cases.insert(0, 'date', day);all_cases.append(cases)
        if index % 100 == 0:
            print(f'AUDITED {index}/{len(plan["dates"])} mask days', flush=True)
    table = pd.concat(all_cases, ignore_index=True)
    table.to_parquet(root / 'case_summary.parquet', index=False)
    for name in ['daily_manifest_and_output_hashes', 'source_support_identities', 'frozen_real_masks_and_circles',
                 'unknown_geometry_not_transferred_as_gap', 'mask_removed_from_every_fragment',
                 'independent_popcount_and_union_accounting', 'empty_cases_retained']:
        check(name, True)
    check('pooled_totals', len(table) == summary['cases'] and int(table.empty_primary_target.sum()) == summary['empty_cases'] and
          sum(r['output_data_bytes'] for r in records) == summary['output_data_bytes'])
    result = {'state': 'passed', 'checks': checks, 'completed_utc': datetime.now(timezone.utc).isoformat(),
              'days': len(records), 'cases': len(table), 'cases_by_arm': table.groupby('arm').size().to_dict(),
              'empty_cases_by_arm': table.groupby('arm').empty_primary_target.sum().astype(int).to_dict(),
              'full_development_calendar': set(plan['dates']) == set(calendar.index[(calendar.phase == 'development') & calendar.phase_eligible]),
              'summary_sha256': sha256_file(root / 'summary.json'), 'case_summary_sha256': sha256_file(root / 'case_summary.parquet'),
              'audit_script_sha256': sha256_file(Path(__file__)), 'model_fit_performed': False, 'scientific_closure': False,
              'support_distances_computed': False}
    atomic_json(root / 'completion_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--root', required=True, type=Path)
    audit(p.parse_args().root.resolve())
