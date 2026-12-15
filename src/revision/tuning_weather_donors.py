"""Apply the frozen development weather scale to tuning donor trajectories."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

from .build_daily_features import atomic_json, sha256_file
from .weather_donors import VARIABLES, WEATHER_COLUMNS, validate_weather, match_donors, standardise

PROJECT = Path(__file__).resolve().parents[2]


def audited(root, full_phase=None):
    report = json.loads((root / 'completion_audit.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    if report['state'] != 'passed' or not all(report['checks'].values()):
        raise ValueError('Unaudited predecessor: ' + str(root))
    if sha256_file(root / 'summary.json') != report['summary_sha256'] or summary['state'] != 'complete':
        raise ValueError('Predecessor summary identity changed')
    if full_phase and not report.get('full_' + full_phase + '_calendar'):
        raise ValueError('A complete audited phase is required')
    return report, summary


def run(config, out):
    design = json.loads(config.read_text())
    if design['execution_phase'] != 'tuning' or design['variables'] != VARIABLES:
        raise ValueError('Only registered tuning weather may be opened')
    base = PROJECT / design['calendar_design']
    source = PROJECT / design['weather_source']
    frozen = PROJECT / design['development_matching']
    audit, _ = audited(source, 'tuning')
    _, old = audited(frozen)
    pipeline = json.loads((source / 'pipeline_status.json').read_text())
    if pipeline['state'] != 'complete_and_audited' or pipeline['audit_sha256'] != sha256_file(source / 'completion_audit.json'):
        raise ValueError('Tuning preparation pipeline is not complete and audited')
    if sha256_file(source / 'weather_summaries.csv') != audit['weather_summaries_sha256']:
        raise ValueError('Tuning weather changed')
    if sha256_file(frozen / 'scaler.json') != old['outputs_sha256']['scaler.json']:
        raise ValueError('Development scaler changed')
    old_plan = json.loads((frozen / 'plan.json').read_text())
    if design['selected_weather_donors_per_block'] != old_plan['selected_weather_donors_per_block']:
        raise ValueError('Donor count differs from frozen development rule')
    base_audit = json.loads((base / 'completion_audit.json').read_text())
    if base_audit['state'] != 'passed' or not all(base_audit['checks'].values()):
        raise ValueError('Calendar design is not audited')
    names = ['calendar.csv', 'donor_blocks.parquet', 'donor_dates.parquet', 'plan.json']
    if any(sha256_file(base / n) != base_audit['outputs_sha256'][n] for n in names):
        raise ValueError('Frozen calendar changed')
    paths = [config, Path(__file__), PROJECT / 'src/revision/weather_donors.py',
             PROJECT / 'src/revision/build_daily_features.py', PROJECT / 'config/revision_protocol.json',
             PROJECT / 'scripts/audit_tuning_weather_donors.py',
             source / 'completion_audit.json', source / 'summary.json', source / 'pipeline_status.json',
             source / 'weather_summaries.csv', frozen / 'completion_audit.json', frozen / 'summary.json',
             frozen / 'plan.json', frozen / 'scaler.json', base / 'completion_audit.json',
             *[base / n for n in names]]
    hashes = {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}
    plan = {**design, 'input_and_code_sha256': hashes}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'plan.json', plan)
    atomic_json(out / 'status.json', {'state': 'running', 'signature': plan['signature']})
    try:
        calendar = pd.read_csv(base / 'calendar.csv')
        weather = validate_weather(pd.read_csv(source / 'weather_summaries.csv', usecols=WEATHER_COLUMNS), calendar, 'tuning')
        blocks = pd.read_parquet(base / 'donor_blocks.parquet')
        settings = json.loads((base / 'plan.json').read_text())['real_mask_sequences']
        # Copy the exact bytes. There is deliberately no fit_scaler import/call.
        shutil.copyfile(frozen / 'scaler.json', out / 'scaler.json')
        scaler = json.loads((out / 'scaler.json').read_text())
        scores, mapping, diagnostics = match_donors(weather, blocks, calendar, scaler, settings,
            phase='tuning', selected_count=design['selected_weather_donors_per_block'])
        standardise(weather, scaler).to_parquet(out / 'daily_weather_standardised.parquet', index=False)
        for name, table in [('candidate_scores', scores), ('donor_dates', mapping), ('block_diagnostics', diagnostics)]:
            table.to_parquet(out / (name + '.parquet'), index=False)
        if not all(sha256_file(PROJECT / p) == h for p, h in hashes.items()):
            raise ValueError('Input/code identity changed during matching')
        outputs = {p.name: sha256_file(p) for p in out.iterdir() if p.name != 'status.json'}
        summary = {'state': 'complete', 'signature': plan['signature'], 'phase': 'tuning',
            'completed_utc': datetime.now(timezone.utc).isoformat(), 'tuning_weather_days': len(weather),
            'standardisation_fit_phase': 'development', 'standardisation_days': scaler['fit_days'],
            'development_scaler_sha256': sha256_file(frozen / 'scaler.json'),
            'blocks': len(diagnostics), 'candidate_rows': len(scores),
            'unavailable_candidates': int((~scores.available).sum()),
            'blocks_with_shortfall': int((diagnostics.shortfall > 0).sum()),
            'selected_weather_donors': int(diagnostics.selected_weather_donors.sum()),
            'selected_weather_also_calendar': int(diagnostics.selected_also_calendar.sum()),
            'date_pairs_by_arm': mapping.groupby('arm').size().to_dict(), 'outputs_sha256': outputs,
            'model_fit_performed': False, 'final_test_values_opened': False,
            'calibration_values_opened': False, 'scientific_closure': False, 'limitations': design['limitations']}
        atomic_json(out / 'summary.json', summary)
        atomic_json(out / 'status.json', {'state': 'complete', 'signature': plan['signature'], 'completed_utc': summary['completed_utc']})
        print(json.dumps({k: v for k, v in summary.items() if k not in ['outputs_sha256', 'limitations']}, indent=2))
    except Exception as exc:
        atomic_json(out / 'status.json', {'state': 'failed', 'error': str(exc), 'signature': plan['signature']})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    run(a.config.resolve(), a.out_dir.resolve())
