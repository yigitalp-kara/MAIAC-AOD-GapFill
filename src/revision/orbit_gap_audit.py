"""Audit frozen orbit inputs and build development-only daily gap experiments.

No model is fitted and no AOD magnitude selects donors, centres or target cells.
Daily support is explicitly any observed pass on the date, not synchronous
support for an orbit reconstruction. These masks are a geometry diagnostic;
subsequent orbit experiments must remove masked cells from EVERY fragment and
recompute support distances within their declared temporal support window.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .build_daily_features import LAT, LON, SHAPE, atomic_json, identity_hash, sha256_file
from .native_collocation import parse_orbit_timestamps
from .run_experiments import derived_seed, training_exclusion
from src.core.spatial_oi import great_circle_distance_km
from src.models.model_registry import get_feature_lists
from src.validation.natural_gap_experiment import nearest_support_km

PROJECT = Path(__file__).resolve().parents[2]
VERSION = 'orbit_gap_development_v1'
FEATURES = get_feature_lists()['all_derived']
SUPPORT = 'Any same-calendar-day strict-QA observation; not synchronous orbit support.'
LIMITATIONS = [
    'Development dates only; no model fit, tuning, final validation or reviewer closure.',
    '75 nonconsecutive dates do not measure persistent multi-day missingness.',
    'Same-season other-year donors are calendar-matched, not meteorology-matched.',
    'Transferred masks on retrieval-valid targets do not establish true MNAR accuracy.',
    'Daily union support can understate distances relevant to individual overpasses.',
    'Missing source files and absent geometry are not labelled cloud retrieval failures.',
    'Counts refer to cell-date or orbit-fragment rows, not independent observations.',
    'Component boundaries clipped by domain/geometry/exclusion are not complete cloud extents.',
]


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def season(day):
    return (datetime.strptime(day, '%Y-%m-%d').month % 12) // 3


def donor_plan(dates, count, seed):
    """Calendar-only selection, stable under input ordering; no retries for poor overlap."""
    result = {}
    for day in sorted(dates):
        candidates = sorted(x for x in dates if x[:4] != day[:4] and season(x) == season(day))
        require(len(candidates) >= count, 'Too few same-season other-year donors')
        rng = np.random.default_rng(derived_seed(seed, day, 'donors'))
        result[day] = sorted(rng.choice(candidates, count, replace=False).tolist())
    return result


def validate_design(design, source, protocol, dates):
    require(design['version'] == VERSION, 'Wrong gap-audit design')
    require(source['state'] == 'complete', 'Orbit-grid source is not complete')
    require(design['input_signature'] == source['signature'], 'Input signature mismatch')
    require(set(source['dates']) == set(source['completed_dates']), 'Incomplete source dates')
    require(set(design['dates']) == set(source['dates']), 'Design must preserve the source calendar')
    require(len(set(design['dates'])) == len(design['dates']), 'Duplicate design dates')
    require(dates and len(set(dates)) == len(dates) and set(dates) <= set(design['dates']),
            'Dates must be unique design members')
    low, high = protocol['phase_years']['development']
    for day in design['dates']:
        stamp = datetime.strptime(day, '%Y-%m-%d')
        require(stamp.strftime('%Y-%m-%d') == day and low <= stamp.year <= high,
                'Only development dates are allowed')
    require(design['donors_per_date'] >= 1 and design['max_sampled_targets'] >= 1,
            'Positive donor and sample counts required')
    radii = design['circle_radii_km']
    require(radii and all(np.isfinite(r) and r > 0 for r in radii) and len(set(radii)) == len(radii),
            'Circle radii must be unique positive finite values')


def load_support(path):
    with np.load(path, allow_pickle=False) as data:
        result = {k: data[k] for k in data.files}
    require(np.array_equal(result['lat'], LAT) and np.array_equal(result['lon'], LON),
            'Daily grid coordinates changed')
    for key in ('native_pixel_count', 'geometry_present', 'retrieval_present',
                'spatial_exclusion', 'nearest_daily_observation_km'):
        require(result[key].shape == SHAPE, 'Daily support shape differs')
    result['source'] = result['native_pixel_count'] > 0
    result['domain'] = result['source'] & ~result['spatial_exclusion']
    return result


def transferred_masks(target, donor):
    """Only donor retrieval failures in valid geometry are transferred.

    Unknown donor coverage leaves target support unchanged. The complete shape
    is removed before sampling; no target in the transferred shape can support
    another withheld target.
    """
    require(target['domain'].shape == donor['domain'].shape, 'Mask grid mismatch')
    observation = target['domain'] & target['geometry_present'] & target['retrieval_present']
    donor_eligible = donor['domain'] & donor['geometry_present']
    transferred = target['domain'] & target['geometry_present'] & donor_eligible & ~donor['retrieval_present']
    return transferred, observation & transferred, observation & ~transferred


def geometry_centre(geometry_domain, seed):
    eligible = np.flatnonzero(geometry_domain)
    require(len(eligible) > 0, 'No geometry for circle centre')
    return int(np.random.default_rng(seed).choice(eligible))


def sample_targets(withheld, maximum, seed):
    population = np.flatnonzero(withheld)
    size = min(maximum, len(population))
    chosen = np.sort(np.random.default_rng(seed).choice(population, size, replace=False))
    return chosen.astype('i4'), size / len(population) if len(population) else 0.


def distance_summary(distance):
    distance = np.asarray(distance)
    require(not np.isnan(distance).any() and np.all(distance >= 0), 'Invalid support distance')
    finite = distance[np.isfinite(distance)]
    bins = {'0_25': (0, 25), '25_50': (25, 50), '50_100': (50, 100),
            '100_200': (100, 200), 'over_200_finite': (200, np.inf)}
    counts = {}
    for name, (lo, hi) in bins.items():
        counts[name] = int(((finite >= lo if lo == 0 else finite > lo) & (finite <= hi)).sum())
    counts['no_support'] = int(np.isinf(distance).sum())
    require(sum(counts.values()) == len(distance), 'Distance bins do not partition targets')
    return {'cells': len(distance), 'distance_bins_km': counts,
            'finite_quantiles_km': dict(zip(['q25', 'q50', 'q75', 'q90', 'q95', 'q99', 'max'],
                np.quantile(finite, [.25, .5, .75, .9, .95, .99, 1]).tolist())) if len(finite) else {}}


def check_fragment(frame, token, excluded):
    ids = frame.flat_grid_index.to_numpy(dtype='i8')
    require(len(ids) > 0 and np.all((ids >= 0) & (ids < np.prod(SHAPE))), 'Invalid cell indices')
    require(np.all(np.diff(ids) > 0), 'Fragment cell indices must be unique and sorted')
    require(np.allclose(frame.lat, LAT[ids // SHAPE[1]], atol=3e-6, rtol=0) and
            np.allclose(frame.lon, LON[ids % SHAPE[1]], atol=4e-6, rtol=0), 'Cell coordinate mismatch')
    require(np.isfinite(frame[FEATURES].to_numpy()).all(), 'Nonfinite predictor')
    eligible = ~excluded.ravel()[ids]
    require(np.array_equal(frame.training_eligible.to_numpy(), eligible.astype('u1')), 'Holdout eligibility mismatch')
    geometry = frame.geometry_native_pixels.to_numpy()
    observed = frame.observed_native_pixels.to_numpy()
    cloudy = frame.cloudy_native_pixels.to_numpy()
    possible = frame.possible_cloud_native_pixels.to_numpy()
    require(np.all(geometry > 0) and np.all(observed + cloudy + possible <= geometry),
            'Invalid mutually exclusive native counts')
    valid = eligible & (observed > 0)
    require(np.array_equal(np.isfinite(frame.maiac_aod), valid), 'Target missingness/holdout leak')
    require(np.array_equal(np.isfinite(frame.residual), valid), 'Residual missingness/holdout leak')
    require(np.allclose(frame.loc[valid, 'residual'],
                        frame.loc[valid, 'maiac_aod'] - frame.loc[valid, 'cams_aod550'], atol=1e-6),
            'Residual target differs from MAIAC minus aligned CAMS')
    require(np.allclose(frame.c_obs, observed / geometry, atol=1e-7), 'Coverage proxy mismatch')
    require(np.array_equal(frame.retrieval_missing, (observed == 0).astype('u1')), 'Retrieval flag mismatch')
    stamp, platform, _ = parse_orbit_timestamps(token, 1)[0]
    require(np.all(frame.overpass_utc_ns == stamp.value) and
            np.all(frame.platform_terra == int(platform == 'Terra')), 'Timestamp/platform mismatch')
    require(not any('12utc' in c or c.startswith('noon_') for c in frame), 'Unexpected noon comparison branch')
    require(frame.loc[valid, 'maiac_aod'].between(-.100001, 6.000001).all(), 'Scaled target outside valid range')
    return ids, valid


def missingness_counts(frame, token):
    """Descriptive associations, not a missingness model or causal attribution."""
    eligible = frame.training_eligible.to_numpy() == 1
    missing = frame.retrieval_missing.to_numpy() == 1
    schemes = {
        'surface': [('water', frame.is_land.to_numpy() == 0), ('land', frame.is_land.to_numpy() == 1)],
        'era5_total_cloud_cover': [('le_0.2', frame.era5_tcc.to_numpy() <= .2),
             ('0.2_to_0.8', (frame.era5_tcc.to_numpy() > .2) & (frame.era5_tcc.to_numpy() <= .8)),
             ('gt_0.8', frame.era5_tcc.to_numpy() > .8)],
        'cams_aod550': [('le_0.2', frame.cams_aod550.to_numpy() <= .2),
             ('0.2_to_0.8', (frame.cams_aod550.to_numpy() > .2) & (frame.cams_aod550.to_numpy() <= .8)),
             ('gt_0.8', frame.cams_aod550.to_numpy() > .8)]}
    rows = []
    for variable, bins in schemes.items():
        require(sum(int((eligible & mask).sum()) for _, mask in bins) == int(eligible.sum()),
                'Missingness strata must partition eligible rows')
        for label, mask in bins:
            selected = eligible & mask
            rows.append({'platform': token[-1], 'variable': variable, 'stratum': label,
                         'geometry_rows': int(selected.sum()), 'missing_rows': int((selected & missing).sum())})
    return rows


def verified_record(spec, day):
    folder = Path(spec['input_dir'])/'days'/day
    require(sha256_file(folder/'manifest.json') == spec['manifest_sha256'][day], 'Source manifest changed')
    record = json.loads((folder/'manifest.json').read_text())
    require(record['date'] == day and record['signature'] == spec['input_signature'], 'Wrong day identity')
    return folder, record


def read_verified_support(spec, day):
    folder, record = verified_record(spec, day)
    require(sha256_file(folder/'daily_support.npz') == record['output_sha256']['daily_support.npz'],
            'Daily support checksum mismatch')
    return load_support(folder/'daily_support.npz')


def cached_record(path, signature):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    require(record['signature'] == signature, 'Output signature changed; use a new directory')
    for name, digest in record.get('output_sha256', {}).items():
        require(sha256_file(path.parent/name) == digest, 'Cached audit artifact checksum mismatch')
    return record


def audit_day(spec, day):
    started = time.monotonic()
    out = Path(spec['out_dir'])/'audit'; out.mkdir(exist_ok=True)
    record_path = out/f'{day}.json'
    cached = cached_record(record_path, spec['signature'])
    if cached:
        # Recheck source bytes even when resuming a previously completed audit.
        folder, record = verified_record(spec, day)
        for name, digest in record['output_sha256'].items():
            require(sha256_file(folder/name) == digest, 'Source checksum changed after audit')
        return cached
    folder, record = verified_record(spec, day)
    expected = {x['token']+'.parquet' for x in record['orbit_fragments']} | {'daily_support.npz', 'gap_components.parquet'}
    require(set(record['output_sha256']) == expected, 'Incomplete day file manifest')
    require({p.name for p in folder.glob('*.parquet')} == expected - {'daily_support.npz'}, 'Unrecorded parquet file')
    support = read_verified_support(spec, day)
    lat, lon = np.meshgrid(LAT, LON, indexing='ij')
    excluded = training_exclusion(lat, lon, spec['spatial_holdout'])
    require(np.array_equal(excluded, support['spatial_exclusion']), 'Daily holdout differs from protocol')
    observed = np.zeros(np.prod(SHAPE), bool); geometry = observed.copy()
    rows = valid_rows = missing = negative = 0
    associations = []
    totals = {k: 0 for k in ['geometry_native_pixels', 'observed_native_pixels', 'cloudy_native_pixels', 'possible_cloud_native_pixels']}
    for item in record['orbit_fragments']:
        token = item['token']; name = token+'.parquet'
        require(sha256_file(folder/name) == record['output_sha256'][name], 'Fragment checksum mismatch')
        frame = pq.read_table(folder/name, use_threads=False).to_pandas()
        ids, valid = check_fragment(frame, token, excluded)
        require(len(frame) == item['rows'] and int(valid.sum()) == item['eligible_observed_cells'], 'Fragment counts differ')
        geometry[ids] = True
        observed[ids[frame.observed_native_pixels.to_numpy() > 0]] = True
        rows += len(frame); valid_rows += int(valid.sum())
        missing += int(frame.retrieval_missing.sum())
        negative += int((frame.maiac_aod < 0).sum())
        for key in totals:
            totals[key] += int(frame.loc[frame.training_eligible == 1, key].sum())
        associations.extend(missingness_counts(frame, token))
    require(rows == record['geometry_grid_rows'] and valid_rows == record['eligible_observed_rows'], 'Daily row counts differ')
    require(np.array_equal(geometry.reshape(SHAPE), support['geometry_present']) and
            np.array_equal(observed.reshape(SHAPE), support['retrieval_present']), 'Daily/orbit support mismatch')
    require(not (support['retrieval_present'] & ~support['geometry_present']).any(), 'Observation without geometry')
    require(not (support['geometry_present'] & ~support['source']).any(), 'Geometry without source')
    gaps = support['domain'] & support['geometry_present'] & ~support['retrieval_present']
    distances = support['nearest_daily_observation_km']
    require(np.isnan(distances[~gaps]).all(), 'Distance outside the gap domain')
    require(int(gaps.sum()) == record['daily_gap_summary']['retrieval_gap_cells'], 'Daily gap count differs')
    ds = distance_summary(distances[gaps])
    require(sha256_file(folder/'gap_components.parquet') == record['output_sha256']['gap_components.parquet'],
            'Component checksum mismatch')
    components = pq.read_table(folder/'gap_components.parquet', use_threads=False).to_pandas()
    require(int(components.cells.sum()) == int(gaps.sum()) and
            len(components) == record['daily_gap_summary']['components'], 'Component/gap counts differ')
    # Independent spot-check of stored spherical distances using the full support.
    chosen, _ = sample_targets(gaps, 256, derived_seed(spec['seed'], day, 'distance_audit'))
    sy, sx = np.nonzero(support['domain'] & support['retrieval_present'])
    actual = nearest_support_km(LAT[chosen // SHAPE[1]], LON[chosen % SHAPE[1]], LAT[sy], LON[sx])
    require(np.allclose(actual, distances.ravel()[chosen], rtol=1e-6, atol=1e-4), 'Stored spherical distances differ')
    assoc = pd.DataFrame(associations).groupby(['platform', 'variable', 'stratum'], as_index=False)[['geometry_rows', 'missing_rows']].sum()
    result = {'date': day, 'signature': spec['signature'], 'state': 'passed', 'rows': rows,
              'eligible_observed_rows': valid_rows, 'rows_without_retrieval': missing,
              'valid_negative_targets_retained': negative, 'native_counts_outside_holdout': totals,
              'fragments': len(record['orbit_fragments']), 'verified_files': len(expected),
              'gap_distances': ds, 'daily_gap_summary': record['daily_gap_summary'],
              'component_area_km2_sum': float(components.area_km2.sum()),
              'components_touching_boundary': int(components.touches_analysis_or_geometry_boundary.sum()),
              'missingness_associations': assoc.to_dict('records'),
              'seconds': time.monotonic()-started, 'completed_utc': now()}
    atomic_json(record_path, result)
    return result


def write_case(spec, day, case_id, mask, withheld, retained, metadata):
    out = Path(spec['out_dir'])/'cases'/day; out.mkdir(parents=True, exist_ok=True)
    record_path = out/f'{case_id}.json'
    cached = cached_record(record_path, spec['signature'])
    if cached:
        return cached
    require(not (withheld & retained).any() and not (mask & retained).any(), 'Withheld/support overlap')
    population = np.flatnonzero(withheld)
    sy, sx = np.nonzero(retained)
    distance = nearest_support_km(LAT[population // SHAPE[1]], LON[population % SHAPE[1]], LAT[sy], LON[sx])
    sampled, probability = sample_targets(withheld, spec['max_sampled_targets'],
                                          derived_seed(spec['seed'], day, case_id, 'targets'))
    sampled_distance = distance[np.searchsorted(population, sampled)]
    name = case_id+'.npz'; temp = out/(name+'.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, mask=mask, withheld=withheld, retained=retained,
            sampled_flat_grid_index=sampled, sampled_nearest_daily_support_km=sampled_distance.astype('f4'),
            inclusion_probability=np.float64(probability), lat=LAT, lon=LON)
    os.replace(temp, out/name)
    result = {'signature': spec['signature'], 'target_date': day, 'case_id': case_id,
              'mask_cells': int(mask.sum()), 'withheld_cells': len(population), 'retained_cells': int(retained.sum()),
              'sampled_cells': len(sampled), 'inclusion_probability': probability,
              'inverse_inclusion_weight': 1/probability if probability else None,
              'empty_case_retained': len(population) == 0, 'distances': distance_summary(distance),
              'support_definition': SUPPORT, **metadata, 'output_sha256': {name: sha256_file(out/name)}}
    atomic_json(record_path, result)
    return result


def mask_day(spec, day):
    target = read_verified_support(spec, day)
    observation = target['domain'] & target['geometry_present'] & target['retrieval_present']
    geometry = target['domain'] & target['geometry_present']
    result = []
    for donor_day in spec['donors'][day]:
        donor = read_verified_support(spec, donor_day)
        mask, withheld, retained = transferred_masks(target, donor)
        result.append(write_case(spec, day, 'donor_'+donor_day, mask, withheld, retained,
                                 {'kind': 'real_transplant', 'donor_date': donor_day,
                                  'donor_geometry_overlap_cells': int((geometry & donor['domain'] & donor['geometry_present']).sum())}))
    centre = geometry_centre(geometry, derived_seed(spec['seed'], day, 'circle_centre'))
    lat, lon = np.meshgrid(LAT, LON, indexing='ij')
    radius = great_circle_distance_km(lat, lon, LAT[centre // SHAPE[1]], LON[centre % SHAPE[1]])
    for r in spec['circle_radii_km']:
        mask = geometry & (radius <= r)
        result.append(write_case(spec, day, f'circle_{r:g}km', mask, observation & mask, observation & ~mask,
                                 {'kind': 'circle', 'radius_km': r, 'centre_flat_grid_index': centre,
                                  'centre_selected_from': 'Geometry domain, independently of target AOD and retrieval success'}))
    return result


def source_unchanged(spec):
    for relative, digest in spec['source_sha256'].items():
        require(sha256_file(PROJECT/relative) == digest, 'Audit source/design/protocol changed during execution')
    for day, digest in spec['manifest_sha256'].items():
        require(sha256_file(Path(spec['input_dir'])/'days'/day/'manifest.json') == digest, 'Source manifest changed')


def parallel_stage(function, dates, spec, state, stage):
    state.update(stage=stage, completed_dates=[], current_dates=[])
    status = Path(spec['out_dir'])/'status.json'
    atomic_json(status, state)
    records = []
    with ProcessPoolExecutor(max_workers=state['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(function, spec, day): day for day in dates}
        for future in as_completed(pending):
            records.append(future.result())
            state['completed_dates'] = sorted([*state['completed_dates'], pending[future]])
            state['updated_utc'] = now()
            atomic_json(status, state)
            print(f'{stage}: {len(records)}/{len(dates)} {pending[future]}', flush=True)
    source_unchanged(spec)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/orbit_gap_development_v1.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only-dates', nargs='+')
    args = parser.parse_args(argv)
    require(1 <= args.workers <= 4, 'Use one to four workers')
    design = json.loads(args.design.read_text())
    input_dir = PROJECT/design['input_dir']
    source = json.loads((input_dir/'status.json').read_text())
    protocol_path = PROJECT/'config/revision_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    dates = sorted(args.only_dates or design['dates'])
    # Validate all requested and donor dates before opening any daily arrays.
    validate_design(design, source, protocol, dates)
    require(sha256_file(protocol_path) == source['protocol_sha256'], 'Frozen protocol changed')
    for relative, digest in source['source_sha256'].items():
        require(sha256_file(PROJECT/relative) == digest, 'Scientific input-builder source changed')
    names = ['src/revision/orbit_gap_audit.py', 'config/revision_protocol.json', str(args.design.relative_to(PROJECT)),
             'src/revision/run_experiments.py', 'src/revision/build_daily_features.py',
             'src/revision/native_collocation.py', 'src/core/spatial_oi.py',
             'src/models/model_registry.py', 'src/validation/natural_gap_experiment.py']
    spec = {**design, 'input_dir': str(input_dir), 'out_dir': str(args.out_dir),
            'dates': dates, 'spatial_holdout': protocol['spatial_holdout'],
            'source_sha256': {name: sha256_file(PROJECT/name) for name in names},
            'manifest_sha256': {day: sha256_file(input_dir/'days'/day/'manifest.json') for day in design['dates']},
            'donors': donor_plan(design['dates'], design['donors_per_date'], design['seed'])}
    spec['signature'] = identity_hash({k: v for k, v in spec.items() if k != 'out_dir'})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = args.out_dir/'plan.json'
        if plan_path.exists():
            require(json.loads(plan_path.read_text())['signature'] == spec['signature'], 'Different run already exists')
        else:
            atomic_json(plan_path, spec)
        state = {'state': 'running', 'signature': spec['signature'], 'workers': args.workers,
                 'total_dates': len(dates), 'started_utc': now(), 'model_fit_performed': False,
                 'final_test_values_opened': False, 'scientific_reviewer_closure': False}
        try:
            audits = parallel_stage(audit_day, dates, spec, state, 'input_audit')
            atomic_json(args.out_dir/'input_audit.json', {'signature': spec['signature'],
                        'state': 'passed', 'dates': sorted(audits, key=lambda x: x['date']), 'limitations': LIMITATIONS})
            cases = [r for group in parallel_stage(mask_day, dates, spec, state, 'gap_geometry_experiments') for r in group]
            cases.sort(key=lambda x: (x['target_date'], x['case_id']))
            # No predictions or model metrics are produced by this stage.
            atomic_json(args.out_dir/'case_summary.json', {'signature': spec['signature'], 'cases': cases,
                                                          'support_definition': SUPPORT, 'limitations': LIMITATIONS})
            flat = []
            for r in cases:
                flat.append({**{k: r.get(k) for k in ['target_date', 'case_id', 'kind', 'radius_km', 'donor_date',
                                                    'withheld_cells', 'retained_cells', 'sampled_cells', 'inclusion_probability']},
                             **r['distances']['distance_bins_km']})
            pd.DataFrame(flat).to_csv(args.out_dir/'case_counts.csv', index=False)
            summary = {'state': 'complete', 'signature': spec['signature'], 'days': len(audits),
                'orbit_rows_checked': sum(r['rows'] for r in audits),
                'eligible_observed_rows': sum(r['eligible_observed_rows'] for r in audits),
                'files_verified': sum(r['verified_files'] for r in audits),
                'case_count': len(cases), 'empty_cases': sum(r['empty_case_retained'] for r in cases),
                'cases_by_kind': {kind: sum(r['kind'] == kind for r in cases) for kind in ['real_transplant', 'circle']},
                'limitations': LIMITATIONS, 'scientific_reviewer_closure': False, 'completed_utc': now()}
            atomic_json(args.out_dir/'summary.json', summary)
            state.update(state='complete', stage=None, completed_utc=now())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}', updated_utc=now())
            raise
        finally:
            atomic_json(args.out_dir/'status.json', state)


if __name__ == '__main__':
    main()
