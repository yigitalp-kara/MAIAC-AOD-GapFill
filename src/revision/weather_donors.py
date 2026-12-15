"""Select chronological gap donors using target-free development weather summaries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build_daily_features import atomic_json, sha256_file

PROJECT = Path(__file__).resolve().parents[2]
VARIABLES = ['era5_tcc', 'era5_u10', 'era5_v10', 'cams_duaod550']
WEATHER_COLUMNS = ['date', 'phase_eligible', 'N', 'n', *VARIABLES]


def date_sequence(start, length):
    if int(length) != length or length < 1:
        raise ValueError('Sequence length must be a positive integer')
    return pd.date_range(start, periods=int(length)).strftime('%Y-%m-%d').tolist()


def validate_weather(weather, calendar, phase):
    """Require complete calendar accounting; empty geometry remains explicit."""
    w = weather[WEATHER_COLUMNS].copy().sort_values('date').reset_index(drop=True)
    c = calendar.set_index('date', verify_integrity=True)
    if w.date.duplicated().any() or set(w.date) != set(c.index[c.phase == phase]):
        raise ValueError('Weather dates must exactly cover the requested phase')
    if not w.phase_eligible.isin([True, False]).all():
        raise ValueError('Invalid eligibility flags')
    if not np.array_equal(w.phase_eligible, c.loc[w.date, 'phase_eligible']):
        raise ValueError('Weather/calendar eligibility mismatch')
    counts = w[['N', 'n']].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Invalid weather sample counts')
    if (w.n > w.N).any() or ((w.N == 0) != (w.n == 0)).any():
        raise ValueError('Inconsistent weather sample population')
    values = w[VARIABLES].to_numpy(float)
    if np.isinf(values).any() or np.isfinite(values[w.n == 0]).any():
        raise ValueError('Invalid weather means for empty or infinite data')
    w['phase'] = phase
    return w


def fit_scaler(weather):
    if not weather.phase.eq('development').all():
        raise ValueError('Scaler may only fit development weather')
    values = weather[VARIABLES].to_numpy(float)
    good = weather.phase_eligible.to_numpy(bool) & (weather.n.to_numpy() > 0) & np.isfinite(values).all(axis=1)
    x = values[good]
    if len(x) < 2:
        raise ValueError('At least two complete eligible development dates required')
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    active = sd > 0
    dates = weather.loc[good, 'date'].tolist()
    return {'variables': VARIABLES, 'fit_phase': 'development', 'fit_days': len(dates),
            'fit_dates_sha256': hashlib.sha256(json.dumps(sorted(dates)).encode()).hexdigest(),
            'fit_date_min': min(dates), 'fit_date_max': max(dates), 'ddof': 0,
            'mean': mean.tolist(), 'standard_deviation': sd.tolist(),
            'scale': np.where(active, sd, 1).tolist(), 'active': active.tolist(),
            'excluded_eligible_incomplete_dates': weather.loc[weather.phase_eligible & ~good, 'date'].tolist(),
            'excluded_purged_dates': weather.loc[~weather.phase_eligible, 'date'].tolist()}


def standardise(weather, scaler):
    if scaler['variables'] != VARIABLES or scaler['fit_phase'] != 'development':
        raise ValueError('Unexpected scaler identity')
    scale = np.asarray(scaler['scale'], dtype=float)
    if scale.shape != (4,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid scaling constants')
    out = weather.copy()
    z = (out[VARIABLES].to_numpy(float) - np.asarray(scaler['mean'])) / scale
    out[['z_' + v for v in VARIABLES]] = z
    return out


def validate_candidate(row, calendar, phase, settings):
    c = calendar.set_index('date', verify_integrity=True)
    target = date_sequence(row.target_start, row.length)
    if row.phase != phase or not set(target) <= set(c.index):
        raise ValueError('Candidate outside requested calendar/phase')
    if not c.loc[target, 'phase'].eq(phase).all() or not c.loc[target, 'phase_eligible'].all():
        raise ValueError('Target sequence crosses phase or purge')
    if pd.isna(row.donor_start):
        if row['rank'] != 0 or row.candidate_count != 0:
            raise ValueError('Malformed empty candidate')
        return target, []
    donor = date_sequence(row.donor_start, row.length)
    if not set(donor) <= set(c.index) or not c.loc[donor, 'phase'].eq(phase).all() or not c.loc[donor, 'phase_eligible'].all():
        raise ValueError('Donor sequence crosses phase or purge')
    if set(target) & set(donor):
        raise ValueError('Target and donor sequences overlap')
    first, other = pd.Timestamp(target[0]), pd.Timestamp(donor[0])
    if settings['different_start_year'] and first.year == other.year:
        raise ValueError('Donor must start in a different year')
    a, b = [pd.Timestamp(2000, x.month, x.day).dayofyear for x in (first, other)]
    delta = abs(a - b)
    if min(delta, 366 - delta) > settings['donor_season_distance_days']:
        raise ValueError('Donor violates seasonal constraint')
    return target, donor


def match_donors(weather, blocks, calendar, scaler, settings, phase='development', selected_count=3):
    if selected_count < 1:
        raise ValueError('Positive donor count required')
    if not weather.phase.eq(phase).all() or weather.date.duplicated().any():
        raise ValueError('Unexpected weather phase or duplicate dates')
    b = blocks.loc[blocks.phase == phase].copy()
    if b.empty or not set(b.kind) <= {'calendar', 'weather_candidate'}:
        raise ValueError('Missing/unknown candidate kinds')
    if b.duplicated(['block_id', 'kind', 'rank']).any():
        raise ValueError('Duplicate candidate identity')
    w = standardise(weather, scaler).set_index('date', verify_integrity=True)
    active = np.asarray(scaler['active'], dtype=bool)
    rows, mappings, diagnostics = [], [], []
    for block_id, group in b.groupby('block_id', sort=True):
        if group[['target_start', 'length', 'phase']].drop_duplicates().shape[0] != 1:
            raise ValueError('Inconsistent target block')
        for kind, n in [('calendar', settings['calendar_donors_per_block']), ('weather_candidate', settings['weather_candidates_per_block'])]:
            part = group[group.kind == kind]
            count = part.candidate_count.unique()
            if len(count) != 1 or count[0] < 0:
                raise ValueError('Invalid candidate population')
            ranks = sorted(part['rank'].tolist())
            expected = [0] if count[0] == 0 else list(range(1, min(n, int(count[0])) + 1))
            if ranks != expected or part.donor_start.dropna().duplicated().any():
                raise ValueError('Candidate rank coverage or uniqueness changed')
        scored = []
        for _, row in group.sort_values(['kind', 'rank']).iterrows():
            target, donor = validate_candidate(row, calendar, phase, settings)
            item = row.to_dict()
            item.update(score=np.nan, selected_rank=0, available=False,
                        reason='no_candidate' if not donor else '')
            for v in VARIABLES:
                item['mse_' + v] = np.nan
            if donor:
                t, d = w.reindex(target), w.reindex(donor)
                tz, dz = t[['z_' + v for v in VARIABLES]].to_numpy(), d[['z_' + v for v in VARIABLES]].to_numpy()
                if not np.isfinite(tz).all() or not (t.n > 0).all():
                    item['reason'] = 'target_weather_incomplete'
                elif not np.isfinite(dz).all() or not (d.n > 0).all():
                    item['reason'] = 'donor_weather_incomplete'
                else:
                    mse = ((tz - dz) ** 2).mean(axis=0)
                    item.update(available=True, score=float(mse[active].mean()) if active.any() else 0.)
                    item.update({'mse_' + v: float(x) for v, x in zip(VARIABLES, mse)})
            scored.append(item)
        usable = sorted([x for x in scored if x['kind'] == 'weather_candidate' and x['available']],
                        key=lambda x: (x['score'], x['rank'], x['donor_start']))
        for rank, item in enumerate(usable[:selected_count], 1):
            item['selected_rank'] = rank
        calendar_donors = {x['donor_start'] for x in scored if x['kind'] == 'calendar' and pd.notna(x['donor_start'])}
        for item in scored:
            item['also_calendar_donor'] = item['kind'] == 'weather_candidate' and item['donor_start'] in calendar_donors
            is_calendar = item['kind'] == 'calendar'
            if pd.notna(item['donor_start']) and (is_calendar or item['selected_rank'] > 0):
                for offset, (target, donor) in enumerate(zip(date_sequence(item['target_start'], item['length']), date_sequence(item['donor_start'], item['length']))):
                    mappings.append({'block_id': block_id, 'phase': phase,
                                     'arm': 'calendar' if is_calendar else 'weather',
                                     'rank': int(item['rank'] if is_calendar else item['selected_rank']),
                                     'candidate_rank': int(item['rank']), 'offset': offset,
                                     'target_date': target, 'donor_date': donor})
        diagnostics.append({'block_id': block_id, 'phase': phase, 'target_start': group.target_start.iloc[0],
                            'length': int(group.length.iloc[0]), 'available_weather_candidates': len(usable),
                            'selected_weather_donors': min(selected_count, len(usable)),
                            'shortfall': max(0, selected_count - len(usable)),
                            'selected_also_calendar': sum(x['also_calendar_donor'] for x in usable[:selected_count])})
        rows.extend(scored)
    mapping_columns = ['block_id', 'phase', 'arm', 'rank', 'candidate_rank', 'offset', 'target_date', 'donor_date']
    return pd.DataFrame(rows), pd.DataFrame(mappings, columns=mapping_columns), pd.DataFrame(diagnostics)


def run(config_path, out):
    design = json.loads(config_path.read_text())
    if design['execution_phase'] != 'development' or design['variables'] != VARIABLES:
        raise ValueError('This runner only opens the registered development weather')
    base, source = PROJECT / design['calendar_design'], PROJECT / design['weather_source']
    audit = json.loads((source / 'completion_audit.json').read_text())
    pipeline = json.loads((source / 'pipeline_status.json').read_text())
    design_audit = json.loads((base / 'completion_audit.json').read_text())
    if audit['state'] != 'passed' or not audit['full_development_calendar'] or not all(audit['checks'].values()):
        raise ValueError('Development preparation is not fully audited')
    if pipeline['state'] != 'complete_and_audited' or sha256_file(source / 'completion_audit.json') != pipeline['audit_sha256']:
        raise ValueError('Development audit identity changed')
    if sha256_file(source / 'summary.json') != audit['summary_sha256'] or sha256_file(source / 'weather_summaries.csv') != audit['weather_summaries_sha256']:
        raise ValueError('Development summary identity changed')
    if design_audit['state'] != 'passed' or not all(design_audit['checks'].values()):
        raise ValueError('Calendar preparation is not audited')
    for name in ['calendar.csv', 'donor_blocks.parquet', 'donor_dates.parquet', 'plan.json']:
        if sha256_file(base / name) != design_audit['outputs_sha256'][name]:
            raise ValueError('Frozen calendar artifact changed: ' + name)
    paths = [config_path, Path(__file__), PROJECT / 'src/revision/build_daily_features.py',
             PROJECT / 'config/revision_protocol.json', PROJECT / 'scripts/audit_weather_donors.py',
             source / 'completion_audit.json', source / 'summary.json', source / 'weather_summaries.csv',
             source / 'pipeline_status.json', base / 'completion_audit.json',
             *[base / n for n in ['calendar.csv', 'donor_blocks.parquet', 'donor_dates.parquet', 'plan.json']]]
    identities = {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}
    plan = {**design, 'input_and_code_sha256': identities, 'created_utc': datetime.now(timezone.utc).isoformat()}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'plan.json', plan)
    atomic_json(out / 'status.json', {'state': 'running', 'signature': plan['signature']})
    try:
        calendar = pd.read_csv(base / 'calendar.csv')
        weather = validate_weather(pd.read_csv(source / 'weather_summaries.csv', usecols=WEATHER_COLUMNS), calendar, 'development')
        blocks = pd.read_parquet(base / 'donor_blocks.parquet')
        settings = json.loads((base / 'plan.json').read_text())['real_mask_sequences']
        scaler = fit_scaler(weather)
        atomic_json(out / 'scaler.json', scaler)
        scores, mapping, diagnostics = match_donors(weather, blocks, calendar, scaler, settings,
                                                   selected_count=design['selected_weather_donors_per_block'])
        standardise(weather, scaler).to_parquet(out / 'daily_weather_standardised.parquet', index=False)
        scores.to_parquet(out / 'candidate_scores.parquet', index=False)
        mapping.to_parquet(out / 'donor_dates.parquet', index=False)
        diagnostics.to_parquet(out / 'block_diagnostics.parquet', index=False)
        if not all(sha256_file(PROJECT / name) == h for name, h in identities.items()):
            raise ValueError('Input or code changed during execution')
        outputs = {p.name: sha256_file(p) for p in out.iterdir() if p.name not in ['status.json']}
        summary = {'state': 'complete', 'signature': plan['signature'], 'completed_utc': datetime.now(timezone.utc).isoformat(),
                   'development_weather_days': len(weather), 'standardisation_days': scaler['fit_days'],
                   'blocks': len(diagnostics), 'candidate_rows': len(scores),
                   'unavailable_candidates': int((~scores.available).sum()),
                   'blocks_with_shortfall': int((diagnostics.shortfall > 0).sum()),
                   'selected_weather_donors': int(diagnostics.selected_weather_donors.sum()),
                   'selected_weather_also_calendar': int(diagnostics.selected_also_calendar.sum()),
                   'date_pairs_by_arm': mapping.groupby('arm').size().to_dict(),
                   'outputs_sha256': outputs, 'model_fit_performed': False,
                   'final_test_values_opened': False, 'scientific_closure': False,
                   'limitations': design['limitations']}
        atomic_json(out / 'summary.json', summary)
        atomic_json(out / 'status.json', {'state': 'complete', 'signature': plan['signature'],
                                        'completed_utc': summary['completed_utc']})
        print(json.dumps({k: v for k, v in summary.items() if k not in ['outputs_sha256', 'limitations']}, indent=2))
    except Exception as exc:
        atomic_json(out / 'status.json', {'state': 'failed', 'error': str(exc), 'signature': plan['signature']})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT / 'config/weather_donor_matching_v1.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.out_dir.resolve())
