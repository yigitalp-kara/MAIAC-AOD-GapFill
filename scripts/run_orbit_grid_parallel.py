"""Parallel continuation of unchanged scientific orbit-grid computation.

The original build signature and all completed day outputs are retained. Each
process owns a reader and one day directory; only the coordinator writes the
global status. Two-/four-worker trials are actual pending days, not throwaway
repetitions. Concurrency changes execution provenance, not scientific identity.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
from pathlib import Path
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
from src.revision.build_daily_features import atomic_json, identity_hash, sha256_file, LAT, LON
from src.revision.orbit_grid_builder import build_day, validate_design
from src.revision.run_experiments import training_exclusion
from src.revision.subdaily import SubdailyReader, load_sources

_context = None


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def remaining_dates(dates, records):
    if len(set(dates)) != len(dates) or len({r['date'] for r in records}) != len(records):
        raise ValueError('Duplicate planned or completed dates')
    done = {r['date'] for r in records}
    if not done <= set(dates):
        raise ValueError('Completed day is outside this design')
    return [day for day in dates if day not in done]


def choose_workers(trials):
    """Four workers must improve measured row throughput by at least 10%."""
    by_n = {x['workers']: x for x in trials}
    if 2 not in by_n:
        return 1
    if 4 not in by_n:
        return 2
    if any(x['wall_seconds'] <= 0 or x['grid_rows'] <= 0 for x in by_n.values()):
        raise ValueError('Positive trial size and duration required')
    rates = {n: x['grid_rows']/x['wall_seconds'] for n, x in by_n.items()}
    return 4 if rates[4] >= 1.1*rates[2] else 2


def check_identity(root, state, design_path, protocol_path):
    for rel, h in state['source_sha256'].items():
        if sha256_file(root/rel) != h:
            raise ValueError(f'Scientific source changed: {rel}')
    if sha256_file(design_path) != state['design_sha256']:
        raise ValueError('Scientific design changed')
    if sha256_file(protocol_path) != state['protocol_sha256']:
        raise ValueError('Scientific protocol changed')
    inputs = {key: state[key] for key in ('design_sha256', 'protocol_sha256',
                                         'catalogue_manifest_sha256', 'source_sha256', 'dates')}
    if identity_hash(inputs) != state['signature']:
        raise ValueError('Original scientific signature is inconsistent')


def init_worker(spec):
    global _context
    design = json.loads(Path(spec['design_path']).read_text())
    protocol = json.loads(Path(spec['protocol_path']).read_text())
    years = validate_design(design, protocol, spec['state']['dates'])
    lat, lon = np.meshgrid(LAT, LON, indexing='ij')
    excluded = training_exclusion(lat.ravel(), lon.ravel(), protocol['spatial_holdout'])
    sources = load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json',
        PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
    reader = SubdailyReader(sources, PROJECT/'data/subdaily_predictors/header_index_v1',
                            allowed_years=years, cache_fields=384)
    atexit.register(reader.close)
    _context = (spec, excluded, reader)


def compute_day(day):
    spec, excluded, reader = _context
    check_identity(PROJECT, spec['state'], Path(spec['design_path']), Path(spec['protocol_path']))
    record = build_day(day, Path(spec['out_dir'])/'days'/day, Path(spec['catalog']),
                       reader, excluded, spec['state']['signature'])
    check_identity(PROJECT, spec['state'], Path(spec['design_path']), Path(spec['protocol_path']))
    return {key: record[key] for key in ('date', 'geometry_grid_rows', 'eligible_observed_rows',
                                        'daily_gap_summary', 'seconds')}


def run_group(days, workers, spec, state, records, publish):
    if not days:
        return None
    started = time.monotonic()
    pending = iter(days)
    group_rows = 0
    completed = []
    # Spawn avoids sharing HDF handles, SQLite connections or native-library state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=(spec,)) as pool:
        active = {}
        def dispatch():
            for _ in range(workers-len(active)):
                day = next(pending, None)
                if day is None:
                    break
                active[pool.submit(compute_day, day)] = day
            state['current_dates'] = sorted(active.values())
            state['completed_dates'] = sorted(r['date'] for r in records)
            publish()
        dispatch()
        while active:
            done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                day = active.pop(future)
                record = future.result()
                if record['date'] != day:
                    raise ValueError('Worker returned the wrong day')
                records.append(record); completed.append(day)
                group_rows += record['geometry_grid_rows']
                state['last_day'] = record
                print(f'COMPLETE parallel {day} ({len(records)}/{len(state["dates"])}), workers={workers}', flush=True)
            dispatch()
    wall = time.monotonic()-started
    return {'workers': workers, 'dates': sorted(completed), 'wall_seconds': wall,
            'grid_rows': group_rows, 'grid_rows_per_second': group_rows/wall,
            'days_per_minute': len(completed)*60/wall}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=PROJECT/'results/rebuild_2026_12_05/orbit_grid_development_v1')
    parser.add_argument('--design', type=Path, default=PROJECT/'config/orbit_grid_development_v1.json')
    args = parser.parse_args(argv)
    design = json.loads(args.design.read_text())
    protocol_path = PROJECT/'config/revision_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    status_path = args.out_dir/'status.json'
    execution_path = args.out_dir/'parallel_execution.json'
    state = json.loads(status_path.read_text())
    dates = state['dates']
    validate_design(design, protocol, dates)
    if dates != sorted(design['dates']):
        raise ValueError('Continuation requires the full original date plan')
    check_identity(PROJECT, state, args.design, protocol_path)
    catalog = PROJECT/design['source_catalog']
    if sha256_file(catalog/'manifest.json') != state['catalogue_manifest_sha256']:
        raise ValueError('Source catalogue changed')
    execution = {'runner_sha256': sha256_file(__file__), 'started_utc': utcnow(),
                 'state': 'verifying_completed_days', 'scientific_signature': state['signature'],
                 'trials': [], 'selected_workers': None,
                 'limitations': 'Operational timing on different development dates and current filesystem cache; not a controlled cold-cache benchmark or scientific-method change.'}
    spec = {'state': state.copy(), 'design_path': str(args.design), 'protocol_path': str(protocol_path),
            'out_dir': str(args.out_dir), 'catalog': str(catalog)}
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = args.out_dir/'serial_status_before_parallel.json'
        if not original.exists():
            atomic_json(original, state)
        def publish():
            if sha256_file(__file__) != execution['runner_sha256']:
                raise ValueError('Parallel execution code changed')
            state['updated_utc'] = utcnow()
            state['execution_mode'] = 'parallel_days'
            state['parallel_execution_path'] = str(execution_path)
            atomic_json(status_path, state)
            execution['updated_utc'] = state['updated_utc']
            atomic_json(execution_path, execution)
        records = []
        try:
            state.update(state='running', current_date=None, current_dates=[], parallel_started_utc=utcnow())
            publish()
            # Reuse the unchanged reader's hash-validation path, without creating a
            # GRIB reader or decoding predictors for already completed days.
            for day in dates:
                path = args.out_dir/'days'/day/'manifest.json'
                if path.exists():
                    record = build_day(day, path.parent, catalog, None, None, state['signature'])
                    records.append({k: record[k] for k in ('date', 'geometry_grid_rows', 'eligible_observed_rows', 'daily_gap_summary', 'seconds')})
            execution['reused_dates'] = sorted(r['date'] for r in records)
            execution['serial_baseline'] = {
                'dates': len(records),
                'median_seconds_per_day': statistics.median(r['seconds'] for r in records) if records else None,
                'grid_rows_per_second': sum(r['geometry_grid_rows'] for r in records)/sum(r['seconds'] for r in records) if records else None}
            for n in (2, 4):
                left = remaining_dates(dates, records)
                if len(left) < n:
                    break
                execution['state'] = f'calibrating_{n}_workers'
                state['workers'] = n
                publish()
                trial = run_group(left[:n], n, spec, state, records, publish)
                execution['trials'].append(trial); publish()
                print('TIMING '+json.dumps(trial), flush=True)
            workers = choose_workers(execution['trials'])
            execution.update(state='production_input_preparation', selected_workers=workers)
            state['workers'] = workers; publish()
            run_group(remaining_dates(dates, records), workers, spec, state, records, publish)
            if remaining_dates(dates, records):
                raise ValueError('Not all dates completed')
            atomic_json(args.out_dir/'summary.json', {'days': sorted(records, key=lambda r: r['date']),
                'design': design, 'scientific_reviewer_closure': False,
                'execution_provenance': str(execution_path)})
            state.update(state='complete', current_date=None, current_dates=[],
                         completed_dates=sorted(r['date'] for r in records), completed_utc=utcnow())
            execution.update(state='complete', completed_utc=utcnow())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            execution.update(state='failed', error=state['error'])
            raise
        finally:
            publish()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
