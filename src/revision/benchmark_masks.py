"""Materialise frozen real/circular masks and verify removal from every fragment."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .build_daily_features import LAT, LON, SHAPE, atomic_json, sha256_file
from src.core.spatial_oi import great_circle_distance_km

PROJECT = Path(__file__).resolve().parents[2]
POPCOUNT = np.array([int(x).bit_count() for x in range(256)], dtype=np.uint8)
STATE = {}


def pack(mask):
    return np.packbits(np.asarray(mask, dtype=bool).ravel(), bitorder='little')


def count_bits(packed, axis=None):
    return POPCOUNT[packed].sum(axis=axis, dtype=np.int64)


def transplant(target_geometry, donor_geometry, donor_observed):
    if not (target_geometry.shape == donor_geometry.shape == donor_observed.shape):
        raise ValueError('Mismatched mask shapes')
    if any(x.dtype != np.uint8 for x in [target_geometry, donor_geometry, donor_observed]):
        raise ValueError('Expected packed uint8 masks')
    if np.any(donor_observed & ~donor_geometry):
        raise ValueError('Donor observation outside geometry')
    return target_geometry & donor_geometry & ~donor_observed


def partition_fragments(observed, mask):
    if observed.ndim != 2 or mask.ndim != 1 or observed.shape[1] != len(mask):
        raise ValueError('Expected a spatial mask shared by all fragments')
    if observed.dtype != np.uint8 or mask.dtype != np.uint8:
        raise ValueError('Expected packed uint8 masks')
    return observed & mask[None, :], observed & ~mask[None, :]


def circle_distances(lat, lon, centre_lat, centre_lon):
    return great_circle_distance_km(centre_lat, centre_lon, np.asarray(lat)[:, None], np.asarray(lon)[None, :])


def init_worker(plan):
    global STATE
    source = PROJECT / plan['support_source']
    summary = json.loads((source / 'summary.json').read_text())
    base = PROJECT / plan['calendar_design']
    with np.load(base / 'spatial_masks.npz', allow_pickle=False) as z:
        if not np.array_equal(z['lat'], LAT) or not np.array_equal(z['lon'], LON):
            raise ValueError('Mask grid changed')
        primary = pack(~z['primary_excluded'])
    mapping = pd.read_parquet(PROJECT / plan['donor_source'] / 'donor_dates.parquet')
    circles = pd.read_parquet(base / 'circle_recipes.parquet')
    STATE = {'plan': plan, 'source': source, 'summary': summary, 'primary': primary,
             'mapping': {d: p for d, p in mapping.groupby('target_date')},
             'circles': {d: p for d, p in circles[circles.phase == 'development'].groupby('date')}}
    load_daily.cache_clear()


@lru_cache(maxsize=64)
def load_daily(day):
    root = STATE['source'] / 'days' / day
    expected = STATE['summary']['day_manifest_sha256'][day]
    if sha256_file(root / 'manifest.json') != expected:
        raise ValueError('Source daily manifest changed: ' + day)
    manifest = json.loads((root / 'manifest.json').read_text())
    digest = manifest['output_sha256']['daily_support.npz']
    if sha256_file(root / 'daily_support.npz') != digest:
        raise ValueError('Source daily support changed: ' + day)
    with np.load(root / 'daily_support.npz', allow_pickle=False) as z:
        if not np.array_equal(z['lat'], LAT) or not np.array_equal(z['lon'], LON):
            raise ValueError('Daily grid changed')
        geometry, observed = z['geometry_present'], z['retrieval_present']
        if geometry.shape != SHAPE or observed.shape != SHAPE or np.any(observed & ~geometry):
            raise ValueError('Invalid daily geometry/retrieval support')
        if np.any(geometry & (z['native_pixel_count'] == 0)):
            raise ValueError('Geometry outside source support')
        if not np.array_equal(pack(~z['spatial_exclusion']), STATE['primary']):
            raise ValueError('Primary exclusion differs')
        return pack(geometry), pack(observed), {'manifest_sha256': expected, 'daily_support_sha256': digest}


def expected_masks(day):
    target_geometry, _, target_reference = load_daily(day)
    references = {day: target_reference}
    masks, cases = [], []
    for row in STATE['mapping'][day].sort_values(['arm', 'rank']).to_dict('records'):
        geometry, observed, reference = load_daily(row['donor_date'])
        references[row['donor_date']] = reference
        cases.append({'case_id': f"{row['arm']}_{row['rank']}", 'arm': row['arm'],
                      'rank': row['rank'], 'donor_date': row['donor_date'], 'block_id': row['block_id'],
                      'candidate_rank': row['candidate_rank'], 'offset': row['offset'],
                      'repeat': -1, 'radius_km': None, 'centre_grid_index': -1, 'seed': ''})
        masks.append(transplant(target_geometry, geometry, observed))
    for repeat, group in STATE['circles'][day].groupby('repeat', sort=True):
        if not group.phase_eligible.all() or group.centre_grid_index.nunique() != 1:
            raise ValueError('Circle eligibility or common centre differs')
        row = group.iloc[0];index = int(row.centre_grid_index)
        if row.lat != LAT[index // SHAPE[1]] or row.lon != LON[index % SHAPE[1]]:
            raise ValueError('Circle centre is not the frozen grid point')
        distances = circle_distances(LAT, LON, row.lat, row.lon)
        for item in group.sort_values('radius_km').to_dict('records'):
            radius = item['radius_km']
            cases.append({'case_id': f'circle_{repeat}_{radius:g}', 'arm': 'circle', 'rank': -1,
                          'donor_date': '', 'block_id': '', 'candidate_rank': -1, 'offset': -1,
                          'repeat': int(repeat), 'radius_km': float(radius), 'centre_grid_index': index,
                          'seed': str(item['seed'])})
            masks.append(pack(distances <= radius))
    return np.stack(masks), pd.DataFrame(cases), references


def source_fragments(day):
    root = STATE['source'] / 'days' / day
    manifest = json.loads((root / 'manifest.json').read_text())
    digest = manifest['output_sha256']['fragment_support.npz']
    if sha256_file(root / 'fragment_support.npz') != digest:
        raise ValueError('Source fragments changed')
    with np.load(root / 'fragment_support.npz', allow_pickle=False) as z:
        tokens, observed, geometry = z['tokens'], z['observed'], z['geometry']
    if len(tokens) != len(set(tokens)) or observed.shape != geometry.shape or observed.shape != (len(tokens), np.prod(SHAPE) // 8):
        raise ValueError('Invalid fragment identity/shape')
    if np.any(observed & ~geometry):
        raise ValueError('Fragment observation outside geometry')
    daily_geometry, daily_observed, _ = load_daily(day)
    if not np.array_equal(np.bitwise_or.reduce(observed, axis=0), daily_observed) or not np.array_equal(np.bitwise_or.reduce(geometry, axis=0), daily_geometry):
        raise ValueError('Fragment unions differ from daily support')
    return tokens, observed, digest


def measure_cases(masks, cases, tokens, observed):
    primary = STATE['primary']
    initial = count_bits(observed & primary, axis=1)
    counts = []
    cases = cases.copy()
    for i, mask in enumerate(masks):
        withheld, retained = partition_fragments(observed, mask)
        if np.any(retained & mask) or np.any(withheld & retained) or not np.array_equal(withheld | retained, observed):
            raise ValueError('Mask leaked into retained support')
        wh = count_bits(withheld & primary, axis=1)
        re = count_bits(retained & primary, axis=1)
        if not np.array_equal(wh + re, initial):
            raise ValueError('Fragment accounting differs')
        case = cases.iloc[i].case_id
        counts.extend({'case_id': case, 'orbit_token': str(t), 'initial_primary': int(a),
                       'withheld_primary': int(b), 'retained_primary': int(c)} for t, a, b, c in zip(tokens, initial, wh, re))
        cases.loc[i, 'mask_grid_cells'] = int(count_bits(mask))
        cases.loc[i, 'withheld_primary_fragment_rows'] = int(wh.sum())
        cases.loc[i, 'retained_primary_fragment_rows'] = int(re.sum())
        cases.loc[i, 'withheld_primary_daily_union'] = int(count_bits(np.bitwise_or.reduce(withheld, axis=0) & primary))
        cases.loc[i, 'retained_primary_daily_union'] = int(count_bits(np.bitwise_or.reduce(retained, axis=0) & primary))
    columns = ['case_id', 'orbit_token', 'initial_primary', 'withheld_primary', 'retained_primary']
    numeric = [c for c in cases if c.endswith(('_rows', '_union')) or c == 'mask_grid_cells']
    cases[numeric] = cases[numeric].astype('int64')
    cases['empty_primary_target'] = cases.withheld_primary_fragment_rows == 0
    return cases, pd.DataFrame(counts, columns=columns)


def run_day(day, out):
    started = time.monotonic();plan = STATE['plan']
    folder = Path(out) / 'days' / day
    partial = folder.with_name('.' + day + '.partial')
    if folder.exists() or partial.exists():
        raise FileExistsError('Daily output already exists: ' + day)
    partial.mkdir(parents=True)
    masks, cases, references = expected_masks(day)
    tokens, observed, fragment_hash = source_fragments(day)
    cases, counts = measure_cases(masks, cases, tokens, observed)
    np.savez_compressed(partial / 'masks.npz', case_ids=cases.case_id.to_numpy(dtype='U32'), masks=masks)
    cases.to_parquet(partial / 'cases.parquet', index=False)
    counts.to_parquet(partial / 'fragment_counts.parquet', index=False)
    atomic_json(partial / 'source_references.json', {'days': references, 'target_fragment_sha256': fragment_hash})
    with np.load(partial / 'masks.npz', allow_pickle=False) as z:
        if not np.array_equal(z['masks'], masks) or list(z['case_ids']) != cases.case_id.tolist():
            raise ValueError('Mask readback differs')
    pd.testing.assert_frame_equal(pd.read_parquet(partial / 'cases.parquet'), cases)
    pd.testing.assert_frame_equal(pd.read_parquet(partial / 'fragment_counts.parquet'), counts)
    record = {'date': day, 'signature': plan['signature'], 'cases': len(cases),
              'cases_by_arm': cases.groupby('arm').size().to_dict(),
              'empty_cases': int(cases.empty_primary_target.sum()), 'fragment_count_rows': len(counts),
              'output_data_bytes': sum(p.stat().st_size for p in partial.iterdir()),
              'output_sha256': {p.name: sha256_file(p) for p in partial.iterdir()},
              'seconds': time.monotonic() - started, 'completed_utc': datetime.now(timezone.utc).isoformat(),
              'all_fragment_partition_checked': True, 'readback_checked': True,
              'model_fit_performed': False, 'scientific_closure': False}
    atomic_json(partial / 'manifest.json', record)
    os.replace(partial, folder)
    return record


def build_plan(config, only_dates=None):
    design = json.loads(config.read_text())
    if design['phase'] != 'development':
        raise ValueError('Development masks only')
    base = PROJECT / design['calendar_design'];source = PROJECT / design['support_source'];donor = PROJECT / design['donor_source']
    paths = [config, Path(__file__), PROJECT / 'src/revision/build_daily_features.py', PROJECT / 'src/core/spatial_oi.py',
             PROJECT / 'config/revision_protocol.json', PROJECT / 'scripts/audit_benchmark_masks.py',
             PROJECT / 'scripts/run_benchmark_masks_pipeline.py']
    for root, names in [(base, ['calendar.csv', 'spatial_masks.npz', 'circle_recipes.parquet', 'completion_audit.json']),
                        (source, ['summary.json', 'completion_audit.json']),
                        (donor, ['summary.json', 'completion_audit.json', 'donor_dates.parquet'])]:
        audit = json.loads((root / 'completion_audit.json').read_text())
        if audit['state'] != 'passed' or not all(audit['checks'].values()):
            raise ValueError('Unaudited predecessor: ' + str(root))
        if root != base and sha256_file(root / 'summary.json') != audit['summary_sha256']:
            raise ValueError('Predecessor summary changed')
        if root == base:
            expected = audit['outputs_sha256']
        elif root == donor:
            expected = json.loads((root / 'summary.json').read_text())['outputs_sha256']
        else:
            expected = {}
        for name in names:
            if name in expected and sha256_file(root / name) != expected[name]:
                raise ValueError('Predecessor artifact changed: ' + name)
        paths.extend(root / n for n in names)
    calendar = pd.read_csv(base / 'calendar.csv')
    dates = calendar.loc[(calendar.phase == 'development') & calendar.phase_eligible, 'date'].tolist()
    if only_dates:
        if len(set(only_dates)) != len(only_dates) or not set(only_dates) <= set(dates):
            raise ValueError('Smoke dates must be unique eligible development dates')
        dates = sorted(only_dates)
    identities = {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in paths}
    plan = {**design, 'dates': dates, 'smoke_subset': bool(only_dates), 'input_and_code_sha256': identities}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def run(config, out, workers, only_dates=None):
    if not 1 <= workers <= 8:
        raise ValueError('Use 1 to 8 workers')
    plan = build_plan(config, only_dates)
    # The wrapper may have created only its own pipeline status file.
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'pipeline_status.json' for p in out.iterdir()):
        raise FileExistsError('Refusing to overwrite existing mask artifacts')
    atomic_json(out / 'plan.json', plan)
    state = {'state': 'running', 'signature': plan['signature'], 'started_utc': datetime.now(timezone.utc).isoformat(),
             'total_dates': len(plan['dates']), 'completed_dates': [], 'workers': workers, 'model_fit_performed': False,
             'scientific_closure': False, 'final_test_values_opened': False}
    atomic_json(out / 'status.json', state)
    records = [];pending = {};iterator = iter(plan['dates'])
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(plan,)) as pool:
            for _ in range(workers):
                day = next(iterator, None)
                if day:
                    pending[pool.submit(run_day, day, str(out))] = day
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not all(sha256_file(PROJECT / name) == digest for name, digest in plan['input_and_code_sha256'].items()):
                    raise ValueError('Scientific input/code changed during run')
                for future in done:
                    day = pending.pop(future)
                    try:
                        record = future.result()
                    except Exception as exc:
                        state.update(state='failed', failed_date=day, error=str(exc))
                        atomic_json(out / 'status.json', state)
                        for job in pending:
                            job.cancel()
                        raise
                    records.append(record);state['completed_dates'].append(day)
                    print(f'COMPLETE {day} ({len(records)}/{len(plan["dates"])}): {record["cases"]} masks', flush=True)
                    day = next(iterator, None)
                    if day:
                        pending[pool.submit(run_day, day, str(out))] = day
                state.update(current_dates=sorted(pending.values()), updated_utc=datetime.now(timezone.utc).isoformat())
                atomic_json(out / 'status.json', state)
        records.sort(key=lambda r: r['date'])
        summary = {'state': 'complete', 'signature': plan['signature'], 'days': len(records),
                   'cases': sum(x['cases'] for x in records), 'empty_cases': sum(x['empty_cases'] for x in records),
                   'output_data_bytes': sum(x['output_data_bytes'] for x in records),
                   'day_manifest_sha256': {x['date']: sha256_file(out / 'days' / x['date'] / 'manifest.json') for x in records},
                   'full_development_calendar': not plan['smoke_subset'], 'model_fit_performed': False,
                   'scientific_closure': False, 'completed_utc': datetime.now(timezone.utc).isoformat()}
        atomic_json(out / 'summary.json', summary)
        state.update(state='complete', completed_utc=summary['completed_utc'], current_dates=[])
        atomic_json(out / 'status.json', state)
    except Exception as exc:
        state.update(state='failed', error=str(exc), updated_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(out / 'status.json', state)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=PROJECT / 'config/development_benchmark_masks_v1.json')
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--only-dates', nargs='+')
    a = p.parse_args()
    run(a.config.resolve(), a.out_dir.resolve(), a.workers, a.only_dates)
