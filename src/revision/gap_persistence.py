"""Consecutive development-day masks and censored cell-level gap durations.

Only raw MAIAC geometry/QA/retrieval availability is used. No target magnitude,
RF, CAMS/ERA5 field, calibration-year or final-test-year array is written/read
as an experiment input. A seven-day run at a window boundary is censored, not
a measured complete seven-day cloud event. Moving objects are not tracked.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import fcntl
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np

from .build_daily_features import (LAT, LON, SHAPE, atomic_json, identity_hash,
                                  sha256_file, file_identity)
from .orbit_grid_builder import tile_fragments, gap_statistics
from .run_experiments import training_exclusion
from .subdaily import stat_identity
from .time_alignment_experiment import raw_files

PROJECT = Path(__file__).resolve().parents[2]
VERSION = 'development_gap_persistence_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_plan(design, protocol, dates):
    require(design['version'] == VERSION, 'Unexpected persistence design')
    low, high = protocol['phase_years']['development']
    universe = set()
    ids = set()
    for window in design['windows']:
        require(window['id'] not in ids, 'Duplicate window identity')
        ids.add(window['id'])
        centre = datetime.strptime(window['centre'], '%Y-%m-%d')
        expected = [(centre+timedelta(days=i)).strftime('%Y-%m-%d') for i in range(-3, 4)]
        require(window['dates'] == expected, 'Window must be seven consecutive calendar days')
        universe.update(expected)
    require(universe == set(design['dates']) and len(design['dates']) == len(universe), 'Window/calendar mismatch')
    require(dates and len(set(dates)) == len(dates) and set(dates) <= universe, 'Invalid selected dates')
    # Guard the full plan, not merely a selected smoke subset, before raw reads.
    for day in universe:
        parsed = datetime.strptime(day, '%Y-%m-%d')
        require(parsed.strftime('%Y-%m-%d') == day and low <= parsed.year <= high,
                'Only development years are allowed')


def observation_state(geometry, observed, source, excluded):
    arrays = [np.asarray(x, bool) for x in (geometry, observed, source, excluded)]
    require(len({x.shape for x in arrays}) == 1, 'Support shapes differ')
    geometry, observed, source, excluded = arrays
    require(not (observed & ~geometry).any(), 'Observation outside geometry')
    valid = geometry & source & ~excluded
    state = np.full(geometry.shape, -1, dtype='i1')
    state[valid] = (~observed[valid]).astype('i1')
    return state


def run_counts(states):
    """Count maximal within-window runs; unknown neighbours censor, not clear.

    states: time x spatial dimensions, -1 unknown, 0 observed, 1 retrieval gap.
    Counts are cell-runs, not independent meteorological events. Different
    observed runs at one location are retained separately.
    """
    states = np.asarray(states)
    require(states.ndim >= 2 and len(states) > 0 and np.isin(states, [-1, 0, 1]).all(),
            'Persistence states must be time x cells with -1/0/1 values')
    gap = states == 1
    rows = []
    for start in range(len(states)):
        starts = gap[start] & (True if start == 0 else ~gap[start-1])
        active = starts.copy()
        left_censored = np.ones_like(starts) if start == 0 else states[start-1] == -1
        for end in range(start, len(states)):
            if end > start:
                active &= gap[end]
            right_censored = np.ones_like(starts) if end == len(states)-1 else states[end+1] == -1
            ends = active & (True if end == len(states)-1 else ~gap[end+1])
            for left, right in [(False, False), (True, False), (False, True), (True, True)]:
                n = int((ends & (left_censored == left) & (right_censored == right)).sum())
                if n:
                    rows.append({'observed_run_days': end-start+1, 'left_censored': left,
                                 'right_censored': right, 'cell_runs': n})
    # Each missing cell-day must belong to precisely one maximal run.
    require(sum(r['observed_run_days']*r['cell_runs'] for r in rows) == int(gap.sum()),
            'Run accounting does not reproduce the gap cell-days')
    output = []
    for length in range(1, len(states)+1):
        for left, right in [(False, False), (True, False), (False, True), (True, True)]:
            n = sum(r['cell_runs'] for r in rows if r['observed_run_days'] == length and
                    r['left_censored'] == left and r['right_censored'] == right)
            output.append({'observed_run_days': length, 'left_censored': left,
                           'right_censored': right, 'cell_runs': n})
    return {'runs': output, 'unknown_cell_days': int((states == -1).sum()),
            'observed_cell_days': int((states == 0).sum()), 'gap_cell_days': int(gap.sum()),
            'cells_eligible_every_day': int(np.all(states >= 0, axis=0).sum()),
            'cells_missing_entire_window': int(gap.all(axis=0).sum())}


def source_unchanged(spec):
    for relative, digest in spec['source_sha256'].items():
        require(sha256_file(PROJECT/relative) == digest, 'Persistence code/design changed during run')


def verify_raw_identities(day, identities):
    files = raw_files(day)
    mapping = {x['path']: x for x in identities}
    require(set(map(str, files)) == set(mapping), 'Raw source inventory changed')
    for path in files:
        old, current = mapping[str(path)], stat_identity(path)
        require(old['size'] == current['bytes'] and old['mtime_ns'] == current['mtime_ns'],
                'Raw source size/mtime changed')
    return files


def build_mask_day(spec, day):
    source_unchanged(spec)
    started = time.monotonic()
    out = Path(spec['out_dir'])/'days'/day
    record_path = out/'manifest.json'
    if record_path.exists():
        record = json.loads(record_path.read_text())
        require(record['signature'] == spec['signature'], 'Different existing mask run')
        verify_raw_identities(day, record['source_identities'])
        for name, digest in record['output_sha256'].items():
            require(sha256_file(out/name) == digest, 'Cached mask checksum mismatch')
        return record
    out.mkdir(parents=True, exist_ok=True)
    reused = Path(spec['reused_input_dir'])/'days'/day
    if day in spec['reusable_dates']:
        manifest = reused/'manifest.json'
        require(sha256_file(manifest) == spec['reused_manifest_sha256'][day], 'Reused manifest changed')
        old = json.loads(manifest.read_text())
        require(old['signature'] == spec['reused_input_signature'], 'Reused scientific signature differs')
        verify_raw_identities(day, old['source_identities'])
        for name in ['daily_support.npz', 'gap_components.parquet']:
            require(sha256_file(reused/name) == old['output_sha256'][name], 'Reused support checksum mismatch')
            shutil.copy2(reused/name, out/name)
        identities = old['source_identities']
        gap_summary = old['daily_gap_summary']
        outside_geometry = old['qa_valid_native_measurements_without_daylight_geometry']
        provenance = {'mode': 'verified_existing_daily_support', 'original_manifest': str(manifest),
                      'raw_hash_policy': 'Previously measured raw SHA256; current inventory/size/mtime rechecked.'}
    else:
        geometry = np.zeros(np.prod(SHAPE), bool)
        observed = geometry.copy()
        native = np.zeros(np.prod(SHAPE), dtype='u4')
        identities = []; outside_geometry = 0
        for path in raw_files(day):
            before = stat_identity(path)
            fragments, cells, counts, rejected = tile_fragments(path)
            native[cells] += counts
            outside_geometry += rejected
            for frame in fragments:
                indices = frame.flat_grid_index.to_numpy()
                geometry[indices] = True
                observed[indices[frame.observed_native_pixels.to_numpy() > 0]] = True
            identity = file_identity(path)
            require(before['bytes'] == identity['size'] and before['mtime_ns'] == identity['mtime_ns'],
                    'Raw source changed while read/hashed')
            identities.append(identity)
        verify_raw_identities(day, identities)
        lat, lon = np.meshgrid(LAT, LON, indexing='ij')
        excluded = training_exclusion(lat, lon, spec['spatial_holdout'])
        geometry, observed, native = [x.reshape(SHAPE) for x in [geometry, observed, native]]
        components, distance, gap_summary = gap_statistics(geometry, observed, native > 0, excluded)
        np.savez_compressed(out/'daily_support.npz', lat=LAT, lon=LON,
                            native_pixel_count=native, geometry_present=geometry,
                            retrieval_present=observed, spatial_exclusion=excluded,
                            nearest_daily_observation_km=distance)
        components.to_parquet(out/'gap_components.parquet', index=False)
        provenance = {'mode': 'raw_geometry_and_retrieval_availability',
                      'raw_hash_policy': 'All raw HDF SHA256 measured; inventory/size/mtime checked before/after reads.'}
    # Validate persistence state even if a source day has no usable geometry.
    with np.load(out/'daily_support.npz', allow_pickle=False) as data:
        observation_state(data['geometry_present'], data['retrieval_present'],
                          data['native_pixel_count'] > 0, data['spatial_exclusion'])
    source_unchanged(spec)
    record = {'date': day, 'signature': spec['signature'], 'source_identities': identities,
              'daily_gap_summary': gap_summary, 'qa_valid_native_measurements_without_daylight_geometry': outside_geometry,
              'output_sha256': {name: sha256_file(out/name) for name in ['daily_support.npz', 'gap_components.parquet']},
              'target_magnitudes_written': False, 'provenance': provenance,
              'seconds': time.monotonic()-started, 'completed_utc': now()}
    atomic_json(record_path, record)
    return record


def summarize_window(spec, window):
    states = []
    hashes = {}
    for day in window['dates']:
        folder = Path(spec['out_dir'])/'days'/day
        record = json.loads((folder/'manifest.json').read_text())
        require(record['signature'] == spec['signature'], 'Window includes a different mask run')
        path = folder/'daily_support.npz'
        require(sha256_file(path) == record['output_sha256']['daily_support.npz'], 'Window mask checksum mismatch')
        hashes[day] = record['output_sha256']['daily_support.npz']
        with np.load(path, allow_pickle=False) as data:
            states.append(observation_state(data['geometry_present'], data['retrieval_present'],
                                            data['native_pixel_count'] > 0, data['spatial_exclusion']))
    result = {'signature': spec['signature'], **window, **run_counts(np.stack(states)),
              'daily_support_sha256': hashes,
              'unit': 'Cell runs, not independent cloud/plume events; boundaries/unknown states censor duration.'}
    atomic_json(Path(spec['out_dir'])/'windows'/(window['id']+'.json'), result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/gap_persistence_development_v1.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only-dates', nargs='+')
    parser.add_argument('--recompute-existing', action='store_true', help='Raw recomputation for equivalence checks in a separate output directory')
    args = parser.parse_args(argv)
    require(1 <= args.workers <= 4, 'One to four workers allowed')
    design = json.loads(args.design.read_text())
    protocol_path = PROJECT/'config/revision_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    dates = sorted(args.only_dates or design['dates'])
    validate_plan(design, protocol, dates)
    reused = PROJECT/design['reused_input_dir']
    source = json.loads((reused/'status.json').read_text())
    require(source['state'] == 'complete' and source['signature'] == design['reused_input_signature'],
            'Reused orbit-grid run must be complete and identical')
    require(sha256_file(protocol_path) == source['protocol_sha256'], 'Frozen protocol changed')
    for relative, digest in source['source_sha256'].items():
        require(sha256_file(PROJECT/relative) == digest, 'Reused input-builder source differs')
    reusable = [] if args.recompute_existing else sorted(set(dates) & set(source['completed_dates']))
    code = {**source['source_sha256'], 'src/revision/gap_persistence.py': sha256_file(Path(__file__)),
            str(args.design.relative_to(PROJECT)): sha256_file(args.design),
            'config/revision_protocol.json': sha256_file(protocol_path)}
    spec = {**design, 'dates': dates, 'out_dir': str(args.out_dir), 'reused_input_dir': str(reused),
            'recompute_existing': args.recompute_existing,
            'spatial_holdout': protocol['spatial_holdout'], 'source_sha256': code, 'reusable_dates': reusable,
            'reused_manifest_sha256': {day: sha256_file(reused/'days'/day/'manifest.json') for day in reusable}}
    spec['signature'] = identity_hash({k: v for k, v in spec.items() if k != 'out_dir'})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.out_dir/'plan.json'
        if manifest.exists():
            require(json.loads(manifest.read_text())['signature'] == spec['signature'], 'Different existing run')
        else:
            atomic_json(manifest, spec)
        (args.out_dir/'windows').mkdir(exist_ok=True)
        state = {'state': 'running', 'stage': 'daily_masks', 'signature': spec['signature'],
                 'started_utc': now(), 'workers': args.workers, 'total_dates': len(dates),
                 'completed_dates': [], 'final_test_values_opened': False, 'model_fit_performed': False,
                 'scientific_reviewer_closure': False}
        status = args.out_dir/'status.json'
        atomic_json(status, state)
        try:
            records = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                pending = {pool.submit(build_mask_day, spec, day): day for day in dates}
                for future in as_completed(pending):
                    records.append(future.result())
                    state.update(completed_dates=sorted(r['date'] for r in records), updated_utc=now())
                    atomic_json(status, state)
                    print(f'daily_masks: {len(records)}/{len(dates)} {pending[future]}', flush=True)
            source_unchanged(spec)
            windows = [w for w in design['windows'] if set(w['dates']) <= set(dates)]
            state.update(stage='censored_persistence', completed_windows=0, total_windows=len(windows))
            atomic_json(status, state)
            reports = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                for report in pool.map(summarize_window, [spec]*len(windows), windows):
                    reports.append(report)
                    state.update(completed_windows=len(reports), updated_utc=now())
                    atomic_json(status, state)
                    print(f'censored_persistence: {len(reports)}/{len(windows)}', flush=True)
            source_unchanged(spec)
            atomic_json(args.out_dir/'summary.json', {'state': 'complete', 'signature': spec['signature'],
                'days': len(records), 'reused_days': sum(r['provenance']['mode'] == 'verified_existing_daily_support' for r in records),
                'windows': reports, 'claim_limits': design['claim_limits'], 'scientific_reviewer_closure': False,
                'completed_utc': now()})
            state.update(state='complete', stage=None, completed_utc=now())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}', updated_utc=now())
            raise
        finally:
            atomic_json(status, state)


if __name__ == '__main__':
    main()
