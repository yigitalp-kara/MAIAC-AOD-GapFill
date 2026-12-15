"""Tuning-phase masks using the unchanged development geometry kernels."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from . import benchmark_masks as masks
from .build_daily_features import LAT, LON, atomic_json, sha256_file

PROJECT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def init_worker(plan):
    if plan['phase'] != 'tuning':
        raise ValueError('Only tuning mask preparation is authorised')
    source = PROJECT / plan['support_source']
    base = PROJECT / plan['calendar_design']
    with np.load(base / 'spatial_masks.npz', allow_pickle=False) as z:
        if not np.array_equal(z['lat'], LAT) or not np.array_equal(z['lon'], LON):
            raise ValueError('Mask grid changed')
        primary = masks.pack(~z['primary_excluded'])
    mapping = pd.read_parquet(PROJECT / plan['donor_source'] / 'donor_dates.parquet')
    if not mapping.phase.eq('tuning').all():
        raise ValueError('Donor mapping crosses phases')
    circles = pd.read_parquet(base / 'circle_recipes.parquet')
    masks.STATE = {'plan': plan, 'source': source,
        'summary': json.loads((source / 'summary.json').read_text()), 'primary': primary,
        'mapping': {d: p for d, p in mapping.groupby('target_date')},
        'circles': {d: p for d, p in circles[circles.phase == 'tuning'].groupby('date')}}
    masks.load_daily.cache_clear()


def build_plan(config, only_dates=None):
    design = json.loads(config.read_text())
    if design['phase'] != 'tuning':
        raise ValueError('Only tuning masks may be prepared')
    base, source, donor = [PROJECT / design[k] for k in ['calendar_design', 'support_source', 'donor_source']]
    paths = [config, Path(__file__), PROJECT / 'src/revision/benchmark_masks.py',
        PROJECT / 'src/revision/build_daily_features.py', PROJECT / 'src/core/spatial_oi.py',
        PROJECT / 'config/revision_protocol.json', PROJECT / 'scripts/audit_tuning_masks.py',
        PROJECT / 'scripts/run_tuning_masks_pipeline.py']
    for root, names in [(base, ['calendar.csv', 'spatial_masks.npz', 'circle_recipes.parquet', 'completion_audit.json']),
                        (source, ['summary.json', 'completion_audit.json']),
                        (donor, ['summary.json', 'completion_audit.json', 'donor_dates.parquet'])]:
        audit = json.loads((root / 'completion_audit.json').read_text())
        if audit['state'] != 'passed' or not all(audit['checks'].values()):
            raise ValueError('Unaudited predecessor: ' + str(root))
        if root != base and sha256_file(root / 'summary.json') != audit['summary_sha256']:
            raise ValueError('Predecessor summary changed')
        if root == source and not audit.get('full_tuning_calendar'):
            raise ValueError('Complete tuning inputs required')
        expected = audit['outputs_sha256'] if root == base else (
            json.loads((root / 'summary.json').read_text())['outputs_sha256'] if root == donor else {})
        for name in names:
            if name in expected and sha256_file(root / name) != expected[name]:
                raise ValueError('Predecessor artifact changed: ' + name)
        paths.extend(root / n for n in names)
    calendar = pd.read_csv(base / 'calendar.csv')
    dates = calendar.loc[(calendar.phase == 'tuning') & calendar.phase_eligible, 'date'].tolist()
    if only_dates:
        if len(set(only_dates)) != len(only_dates) or not set(only_dates) <= set(dates):
            raise ValueError('Verification dates must be unique eligible tuning dates')
        dates = sorted(only_dates)
    identities = {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}
    plan = {**design, 'dates': dates, 'verification_subset': bool(only_dates),
            'input_and_code_sha256': identities}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def verify_record(folder, plan):
    record = json.loads((folder / 'manifest.json').read_text())
    if record['date'] != folder.name or record['signature'] != plan['signature']:
        raise ValueError('Completed day identity differs')
    if not all(sha256_file(folder / n) == h for n, h in record['output_sha256'].items()):
        raise ValueError('Completed day output changed')
    return record


def run(config, out, workers=4, only_dates=None):
    if not 1 <= workers <= 8:
        raise ValueError('Use 1 to 8 workers')
    plan = build_plan(config, only_dates)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / '.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'plan.json').exists():
            if json.loads((out / 'plan.json').read_text()) != plan:
                raise ValueError('Resume plan differs')
        else:
            if any(p.name not in ['pipeline_status.json', '.run.lock'] for p in out.iterdir()):
                raise FileExistsError('Refusing to overwrite unrelated output')
            atomic_json(out / 'plan.json', plan)
        records = {}
        for day in plan['dates']:
            folder = out / 'days' / day
            if folder.exists():
                records[day] = verify_record(folder, plan)
        if (out / 'status.json').exists() and json.loads((out / 'status.json').read_text())['state'] == 'complete':
            summary = json.loads((out / 'summary.json').read_text())
            if set(records) != set(plan['dates']) or summary['signature'] != plan['signature']:
                raise ValueError('Completed resume identity differs')
            if not all(sha256_file(out / 'days' / d / 'manifest.json') == h for d, h in summary['day_manifest_sha256'].items()):
                raise ValueError('Completed summary changed')
            print('Already complete; all recorded day artifacts verified; summary preserved.', flush=True)
            return
        # Preserve interrupted atomic-day directories; never merge partial files.
        for partial in (out / 'days').glob('.*.partial') if (out / 'days').exists() else []:
            destination = out / 'incomplete' / (partial.name + '.' + datetime.now(timezone.utc).strftime('%H%M%S%f'))
            destination.parent.mkdir(exist_ok=True)
            shutil.move(str(partial), destination)
        state = {'state': 'running', 'signature': plan['signature'], 'started_utc': now(),
            'total_dates': len(plan['dates']), 'completed_dates': sorted(records), 'workers': workers,
            'resumed_days': len(records), 'model_fit_performed': False, 'scientific_closure': False,
            'final_test_values_opened': False, 'calibration_values_opened': False}
        atomic_json(out / 'status.json', state)
        iterator = iter(d for d in plan['dates'] if d not in records)
        pending = {}
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(plan,)) as pool:
                for _ in range(workers):
                    day = next(iterator, None)
                    if day:
                        pending[pool.submit(masks.run_day, day, str(out))] = day
                while pending:
                    done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                    if not all(sha256_file(PROJECT / p) == h for p, h in plan['input_and_code_sha256'].items()):
                        raise ValueError('Scientific input/code changed during run')
                    for future in done:
                        day = pending.pop(future)
                        try:
                            records[day] = future.result()
                        except Exception as exc:
                            state.update(state='failed', failed_date=day, error=str(exc))
                            atomic_json(out / 'status.json', state)
                            for job in pending:
                                job.cancel()
                            raise
                        print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}): {records[day]["cases"]} masks', flush=True)
                        day = next(iterator, None)
                        if day:
                            pending[pool.submit(masks.run_day, day, str(out))] = day
                    state.update(completed_dates=sorted(records), current_dates=sorted(pending.values()), updated_utc=now())
                    atomic_json(out / 'status.json', state)
            summary = {'state': 'complete', 'signature': plan['signature'], 'days': len(records),
                'cases': sum(x['cases'] for x in records.values()),
                'empty_cases': sum(x['empty_cases'] for x in records.values()),
                'output_data_bytes': sum(x['output_data_bytes'] for x in records.values()),
                'day_manifest_sha256': {d: sha256_file(out / 'days' / d / 'manifest.json') for d in plan['dates']},
                'full_tuning_calendar': not plan['verification_subset'], 'model_fit_performed': False,
                'scientific_closure': False, 'completed_utc': now()}
            atomic_json(out / 'summary.json', summary)
            state.update(state='complete', completed_utc=summary['completed_utc'], current_dates=[])
            atomic_json(out / 'status.json', state)
        except Exception as exc:
            state.update(state='failed', error=str(exc), updated_utc=now())
            atomic_json(out / 'status.json', state)
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--only-dates', nargs='+')
    a = p.parse_args()
    run(a.config.resolve(), a.out_dir.resolve(), a.workers, a.only_dates)
