#!/usr/bin/env python3
"""Independently audit tuning trajectories using the unchanged development scale."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def audit(root):
    plan = json.loads((root / 'plan.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    status = json.loads((root / 'status.json').read_text())
    scaler = json.loads((root / 'scaler.json').read_text())
    checks = {}

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise ValueError(name)

    check('completed_identity', status['state'] == summary['state'] == 'complete' and
          status['signature'] == summary['signature'] == plan['signature'])
    signed = {k: v for k, v in plan.items() if k != 'signature'}
    check('plan_signature', hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest() == plan['signature'])
    check('input_and_code_hashes', all(sha256_file(PROJECT / name) == digest for name, digest in plan['input_and_code_sha256'].items()))
    check('all_output_hashes', all(sha256_file(root / name) == digest for name, digest in summary['outputs_sha256'].items()))
    check('original_protocol_preserved', sha256_file(PROJECT / 'config/revision_protocol.json') == 'a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    base, source = PROJECT / plan['calendar_design'], PROJECT / plan['weather_source']
    variables = plan['variables']
    c = pd.read_csv(base / 'calendar.csv').set_index('date')
    w = pd.read_csv(source / 'weather_summaries.csv', usecols=['date', 'phase_eligible', 'N', 'n', *variables]).set_index('date')
    phase_calendar = c[c.phase == 'tuning']
    check('only_complete_tuning_calendar', set(w.index) == set(phase_calendar.index) and
          (w.phase_eligible == phase_calendar.loc[w.index, 'phase_eligible']).all())
    frozen = PROJECT / plan['development_matching']
    frozen_plan = json.loads((frozen / 'plan.json').read_text())
    check('exact_frozen_scaler_bytes', sha256_file(root / 'scaler.json') == sha256_file(frozen / 'scaler.json') == summary['development_scaler_sha256'])
    old_source = PROJECT / frozen_plan['weather_source']
    old_audit = json.loads((old_source / 'completion_audit.json').read_text())
    check('development_weather_identity', sha256_file(old_source / 'weather_summaries.csv') == old_audit['weather_summaries_sha256'] == frozen_plan['input_and_code_sha256'][str((old_source / 'weather_summaries.csv').relative_to(PROJECT))])
    fit_weather = pd.read_csv(old_source / 'weather_summaries.csv').set_index('date')
    development_calendar = c[c.phase == 'development']
    check('scale_fit_calendar_is_development_only', set(fit_weather.index) == set(development_calendar.index) and
          (fit_weather.phase_eligible == development_calendar.loc[fit_weather.index, 'phase_eligible']).all() and
          scaler['fit_phase'] == 'development')
    good = fit_weather.phase_eligible & (fit_weather.n > 0) & np.isfinite(fit_weather[variables]).all(axis=1)
    mean = [statistics.mean(fit_weather.loc[good, v]) for v in variables]
    sd = [statistics.pstdev(fit_weather.loc[good, v]) for v in variables]
    active = np.array(sd) > 0
    scale = np.where(active, sd, 1.)
    check('development_only_scaler_independent_arithmetic', scaler['fit_days'] == int(good.sum()) and
          np.allclose(scaler['mean'], mean, rtol=1e-12, atol=1e-12) and
          np.allclose(scaler['standard_deviation'], sd, rtol=1e-12, atol=1e-12) and
          np.array_equal(scaler['active'], active) and np.allclose(scaler['scale'], scale))
    check('scaler_date_identity', scaler['fit_dates_sha256'] == hashlib.sha256(json.dumps(sorted(fit_weather.index[good])).encode()).hexdigest()
          and sorted(scaler['excluded_purged_dates']) == sorted(fit_weather.index[~fit_weather.phase_eligible])
          and sorted(scaler['excluded_eligible_incomplete_dates']) == sorted(fit_weather.index[fit_weather.phase_eligible & ~good]))
    z = pd.read_parquet(root / 'daily_weather_standardised.parquet').set_index('date')
    check('standardised_values_and_target_free_schema', set(z.columns) == set(['phase_eligible', 'phase', 'N', 'n', *variables, *['z_' + v for v in variables]])
          and z.phase.eq('tuning').all() and set(z.index) == set(w.index)
          and np.allclose(z.loc[w.index, ['z_' + v for v in variables]], (w[variables].to_numpy() - mean) / scale, equal_nan=True))
    blocks = pd.read_parquet(base / 'donor_blocks.parquet')
    blocks = blocks[blocks.phase == 'tuning'].reset_index(drop=True)
    scores = pd.read_parquet(root / 'candidate_scores.parquet')
    ids = ['block_id', 'kind', 'rank']
    pd.testing.assert_frame_equal(scores[blocks.columns].sort_values(ids).reset_index(drop=True), blocks.sort_values(ids).reset_index(drop=True))
    check('all_frozen_candidates_preserved', True)
    settings = json.loads((base / 'plan.json').read_text())['real_mask_sequences']
    recomputed = []
    for row in scores.to_dict('records'):
        target_start = datetime.fromisoformat(row['target_start'])
        target = [(target_start + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(row['length'])]
        assert phase_calendar.loc[target, 'phase_eligible'].all()
        if pd.isna(row['donor_start']):
            assert not row['available'] and row['reason'] == 'no_candidate'
            continue
        donor_start = datetime.fromisoformat(row['donor_start'])
        donor = [(donor_start + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(row['length'])]
        assert phase_calendar.loc[donor, 'phase_eligible'].all() and not set(target).intersection(donor)
        assert target_start.year != donor_start.year
        seasonal = [datetime(2000, d.month, d.day).timetuple().tm_yday for d in [target_start, donor_start]]
        delta = abs(seasonal[0] - seasonal[1])
        assert min(delta, 366 - delta) <= settings['donor_season_distance_days']
        a, b = w.loc[target, variables].to_numpy(float), w.loc[donor, variables].to_numpy(float)
        reason = ''
        if not np.isfinite(a).all() or not (w.loc[target, 'n'] > 0).all():
            reason = 'target_weather_incomplete'
        elif not np.isfinite(b).all() or not (w.loc[donor, 'n'] > 0).all():
            reason = 'donor_weather_incomplete'
        assert row['reason'] == reason and row['available'] == (not reason)
        if reason:
            assert np.isnan(row['score'])
            continue
        per_variable = [sum(((float(a[i, j]) - float(b[i, j])) / scale[j]) ** 2 for i in range(len(a))) / len(a) for j in range(4)]
        expected = statistics.mean([per_variable[j] for j in range(4) if active[j]]) if active.any() else 0.
        assert np.isclose(row['score'], expected, rtol=1e-11, atol=1e-12)
        assert np.allclose([row['mse_' + v] for v in variables], per_variable, rtol=1e-11, atol=1e-12)
        recomputed.append(expected)
    check('same_phase_eligible_nonoverlap_season_and_chronology', True)
    check('all_scores_independently_recomputed', True)
    check('unavailable_candidates_explicit_no_redraw', True)
    diagnostics = pd.read_parquet(root / 'block_diagnostics.parquet').set_index('block_id')
    expected_mapping = []
    for block_id, group in scores.groupby('block_id'):
        usable = group[(group.kind == 'weather_candidate') & group.available].sort_values(['score', 'rank', 'donor_start'])
        selected = usable.head(plan['selected_weather_donors_per_block'])
        actual = group[group.selected_rank > 0].sort_values('selected_rank')
        assert actual['rank'].tolist() == selected['rank'].tolist()
        assert actual.selected_rank.tolist() == list(range(1, len(selected) + 1))
        d = diagnostics.loc[block_id]
        assert d.selected_weather_donors == len(selected) and d.shortfall == max(0, plan['selected_weather_donors_per_block'] - len(selected))
        assert d.available_weather_candidates == len(usable)
        calendar_starts = set(group.loc[group.kind == 'calendar', 'donor_start'].dropna())
        overlap = (group.kind == 'weather_candidate') & group.donor_start.isin(calendar_starts)
        assert np.array_equal(group.also_calendar_donor, overlap)
        assert d.selected_also_calendar == int(selected.donor_start.isin(calendar_starts).sum())
        for row in group[(group.kind == 'calendar') | (group.selected_rank > 0)].to_dict('records'):
            if pd.isna(row['donor_start']):
                continue
            for i in range(row['length']):
                expected_mapping.append({'block_id': block_id, 'phase': 'tuning',
                    'arm': 'calendar' if row['kind'] == 'calendar' else 'weather',
                    'rank': row['rank'] if row['kind'] == 'calendar' else row['selected_rank'],
                    'candidate_rank': row['rank'], 'offset': i,
                    'target_date': (datetime.fromisoformat(row['target_start']) + timedelta(days=i)).strftime('%Y-%m-%d'),
                    'donor_date': (datetime.fromisoformat(row['donor_start']) + timedelta(days=i)).strftime('%Y-%m-%d')})
    check('selection_minima_ties_overlap_and_shortfalls', True)
    mapping = pd.read_parquet(root / 'donor_dates.parquet')
    order = ['block_id', 'arm', 'rank', 'offset']
    pd.testing.assert_frame_equal(mapping.sort_values(order).reset_index(drop=True), pd.DataFrame(expected_mapping, columns=mapping.columns).sort_values(order).reset_index(drop=True))
    check('mapping_matches_selected_complete_sequences', not mapping.duplicated(order).any())
    original = pd.read_parquet(base / 'donor_dates.parquet')
    original = original[original.phase == 'tuning']
    pd.testing.assert_frame_equal(mapping[mapping.arm == 'calendar'][original.columns].sort_values(['block_id', 'rank', 'offset']).reset_index(drop=True), original.sort_values(['block_id', 'rank', 'offset']).reset_index(drop=True))
    check('calendar_arm_unchanged', True)
    check('all_eligible_tuning_dates_accounted_for', set(mapping.target_date) == set(phase_calendar.index[phase_calendar.phase_eligible]) and len(diagnostics) == scores.block_id.nunique())
    check('summary_counts', summary['candidate_rows'] == len(scores) and summary['blocks'] == len(diagnostics)
          and summary['selected_weather_donors'] == int((scores.selected_rank > 0).sum())
          and summary['date_pairs_by_arm'] == mapping.groupby('arm').size().to_dict()
          and summary['blocks_with_shortfall'] == int((diagnostics.shortfall > 0).sum())
          and summary['selected_weather_also_calendar'] == int(diagnostics.selected_also_calendar.sum())
          and summary['unavailable_candidates'] == int((~scores.available).sum()))
    check('no_model_fit_final_test_or_scientific_closure', not summary['model_fit_performed'] and not summary['final_test_values_opened'] and not summary['calibration_values_opened'] and not summary['scientific_closure'])
    result = {'state': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
              'checks': checks, 'summary_sha256': sha256_file(root / 'summary.json'),
              'audit_script_sha256': sha256_file(Path(__file__)), 'independently_recomputed_scores': len(recomputed),
              'blocks': len(diagnostics), 'date_pairs_by_arm': mapping.groupby('arm').size().to_dict(),
              'model_fit_performed': False, 'scientific_closure': False}
    atomic_json(root / 'completion_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    audit(parser.parse_args().root.resolve())
