"""Development grid cells at nominal satellite orbit times, before daily averaging.

Geometry supplies the row universe, including failed AOD retrievals. AOD/QA
never selects the predictor time. Exact tile orbit tokens are kept separate;
adjacent tile fragments are not asserted to be independent satellite passes.
This is an input candidate for development experiments, not a selected product.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import ndimage

from .build_daily_features import (LAT, LON, SHAPE, atomic_json, cell_indices,
                                  identity_hash, packed_valid, sha256_file)
from .geometry_clock import geometry_mask
from .native_collocation import TO_GEO, parse_orbit_timestamps, strict_qa, tile_bounds
from .run_experiments import training_exclusion
from .subdaily import SubdailyReader, load_sources, stat_identity
from .time_alignment_experiment import raw_files
from src.features.feature_engineering import build_feature_dict
from src.models.model_registry import get_feature_lists
from src.validation.natural_gap_experiment import nearest_support_km

PROJECT = Path(__file__).resolve().parents[2]
VERSION = 'geometry_orbit_grid_development_v1'
COUNT_NAMES = ('geometry_native_pixels', 'observed_native_pixels',
               'cloudy_native_pixels', 'possible_cloud_native_pixels')


def expand_geometry(mask, target_shape):
    """Map nested 5 km geometry footprints to their 1 km children exactly.

    Repetition preserves footprint edges; image-resizing endpoint conventions
    can shift those edges. No interpolation of the binary footprint is used.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or any(t % s for t, s in zip(target_shape, mask.shape)):
        raise ValueError('Geometry must nest exactly inside the native grid')
    fy, fx = (t // s for t, s in zip(target_shape, mask.shape))
    return np.repeat(np.repeat(mask, fy, axis=0), fx, axis=1)


@lru_cache(maxsize=2)
def grid_mapping(bounds, shape):
    ulx, uly, lrx, lry = bounds
    ny, nx = shape
    x = ulx + (np.arange(nx) + .5) * (lrx-ulx) / nx
    y = uly + (np.arange(ny) + .5) * (lry-uly) / ny
    xx, yy = np.meshgrid(x, y)
    lon, lat = TO_GEO.transform(xx.ravel(), yy.ravel())
    in_roi, ids = cell_indices(lat, lon)
    indices = np.flatnonzero(in_roi)
    unique, inverse = np.unique(ids, return_inverse=True)
    return indices, unique, inverse


def aggregate_fragment(raw, qa, geometry, aod_attrs, qa_attrs, positions, cells, inverse):
    """Counts and AOD sums on a geometry-defined support, for one tile/orbit."""
    raw, qa, geometry = np.asarray(raw), np.asarray(qa), np.asarray(geometry, bool)
    if raw.shape != qa.shape or raw.shape != geometry.shape:
        raise ValueError('Native AOD, QA and expanded geometry shapes differ')
    if np.asarray(qa_attrs['valid_range']).ravel()[1] < 65535:
        raise ValueError('Truncated 16-bit QA valid range')
    if 'scale_factor' not in aod_attrs:
        raise ValueError('AOD scaling metadata required')
    qa_valid = packed_valid(qa, qa_attrs)
    target_valid = packed_valid(raw, aod_attrs) & qa_valid & strict_qa(qa)
    g = geometry.ravel()[positions]
    v = target_valid.ravel()[positions]
    q = qa.ravel()[positions]
    qv = qa_valid.ravel()[positions]
    scaled = ((raw.ravel()[positions].astype(float)-aod_attrs.get('add_offset', 0))
              * aod_attrs['scale_factor'])
    def count(mask):
        return np.bincount(inverse[mask], minlength=len(cells)).astype('u4')
    counts = {'geometry_native_pixels': count(g), 'observed_native_pixels': count(g & v),
              'cloudy_native_pixels': count(g & qv & ((q & 7) == 3)),
              'possible_cloud_native_pixels': count(g & qv & ((q & 7) == 2))}
    sums = np.bincount(inverse[g & v], weights=scaled[g & v], minlength=len(cells))
    keep = counts['geometry_native_pixels'] > 0
    frame = pd.DataFrame({'flat_grid_index': cells[keep].astype('i4'),
                          'aod_sum': sums[keep],
                          **{k: x[keep] for k, x in counts.items()}})
    return frame, int((v & ~g).sum())


def tile_fragments(path):
    from pyhdf.SD import SD, SDC
    hdf = SD(str(path), SDC.READ)
    try:
        attrs = hdf.attributes()
        aod, qa = hdf.select('Optical_Depth_055'), hdf.select('AOD_QA')
        shape = tuple(aod.info()[2])
        if tuple(qa.info()[2]) != shape:
            raise ValueError('AOD/QA orbit dimensions differ')
        norbits, ny, nx = shape
        stamps = parse_orbit_timestamps(attrs.get('Orbit_time_stamp'), norbits)
        if int(attrs.get('Orbit_amount', norbits)) != norbits:
            raise ValueError('Orbit_amount mismatch')
        vza, sza = hdf.select('cosVZA'), hdf.select('cosSZA')
        geometry = geometry_mask(vza.get(), vza.attributes(), sza.get(), sza.attributes())
        if geometry.shape[0] != norbits:
            raise ValueError('Geometry/AOD orbit count mismatch')
        positions, cells, inverse = grid_mapping(tuple(tile_bounds(attrs['StructMetadata.0'])), (ny, nx))
        native_counts = np.bincount(inverse, minlength=len(cells)).astype('u4')
        parts, rejected = [], 0
        for orbit, (stamp, platform, token) in enumerate(stamps):
            if not len(positions):
                continue
            raw = aod.get(start=(orbit, 0, 0), count=(1, ny, nx))[0]
            raw_qa = qa.get(start=(orbit, 0, 0), count=(1, ny, nx))[0]
            frame, n = aggregate_fragment(raw, raw_qa, expand_geometry(geometry[orbit], (ny, nx)),
                                         aod.attributes(), qa.attributes(), positions, cells, inverse)
            rejected += n
            if len(frame):
                frame['orbit_token'] = token
                parts.append(frame)
        return parts, cells, native_counts, rejected
    finally:
        hdf.end()


def finalize_fragment(frame, excluded):
    """Combine equal nominal tokens across tiles before interpolating predictors."""
    sums = frame.groupby('flat_grid_index', sort=True)[['aod_sum', *COUNT_NAMES]].sum()
    idx = sums.index.to_numpy(dtype='i4')
    g = sums.geometry_native_pixels.to_numpy()
    n = sums.observed_native_pixels.to_numpy()
    if np.any(n > g) or np.any(g <= 0):
        raise ValueError('Invalid native observation/geometry counts')
    values = np.divide(sums.aod_sum.to_numpy(), n, out=np.full(len(n), np.nan), where=n > 0)
    values[excluded[idx]] = np.nan
    result = pd.DataFrame({'flat_grid_index': idx,
                           'lat': LAT[idx // SHAPE[1]], 'lon': LON[idx % SHAPE[1]],
                           'maiac_aod': values.astype('f4'),
                           'training_eligible': (~excluded[idx]).astype('u1'),
                           'c_obs': (n/g).astype('f4')})
    for key in COUNT_NAMES:
        result[key] = sums[key].to_numpy(dtype='u4')
    result['retrieval_missing'] = (n == 0).astype('u1')
    return result


def add_features(frame, token, reader):
    from global_land_mask import globe
    stamp, platform, _ = parse_orbit_timestamps(token, 1)[0]
    raw, provenance = reader.raw_features(stamp, frame.lat.to_numpy(), frame.lon.to_numpy())
    features = build_feature_dict(raw['cams'], raw['era5'], frame.lat.to_numpy(), frame.lon.to_numpy(),
                                  globe.is_land(frame.lat.to_numpy(), frame.lon.to_numpy()).astype('u1'),
                                  stamp.dayofyear)
    if set(features) != set(get_feature_lists()['all_derived']):
        raise ValueError('Incomplete predictor schema')
    result = frame.copy()
    for key, values in features.items():
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite overpass predictor: {key}, {token}')
        result[key] = np.asarray(values, dtype='f4')
    result['residual'] = result.maiac_aod-result.cams_aod550
    result['overpass_utc_ns'] = stamp.value
    result['platform_terra'] = np.uint8(platform == 'Terra')
    return result, provenance


def gap_statistics(geometry, observed, source, excluded, lat=LAT, lon=LON):
    """Four-neighbour components and spherical nearest-observation distances.

    Retrieval gaps and absent overpass geometry are distinct. A boundary flag
    marks components cut by ROI/holdout/source boundaries; component extent is
    not interpreted as the complete extent of a cloud system.
    """
    geometry, observed, source, excluded = [np.asarray(x, bool) for x in (geometry, observed, source, excluded)]
    shape = (len(lat), len(lon))
    if any(x.shape != shape for x in (geometry, observed, source, excluded)):
        raise ValueError('Gap grid dimensions differ')
    domain = source & ~excluded
    support = observed & domain
    gaps = geometry & ~observed & domain
    labels, number = ndimage.label(gaps, structure=ndimage.generate_binary_structure(2, 1))
    distance = np.full(shape, np.nan, dtype='f4')
    qy, qx = np.nonzero(gaps); sy, sx = np.nonzero(support)
    if len(qy):
        distance[qy, qx] = nearest_support_km(lat[qy], lon[qx], lat[sy], lon[sx])
    spacing_lat = float(np.diff(lat)[0]); spacing_lon = float(np.diff(lon)[0])
    area = 6371.0**2 * np.deg2rad(spacing_lon) * (
        np.sin(np.deg2rad(lat+spacing_lat/2))-np.sin(np.deg2rad(lat-spacing_lat/2)))
    area_grid = np.broadcast_to(area[:, None], shape)
    boundary = ~ndimage.binary_erosion(domain & geometry, structure=ndimage.generate_binary_structure(2, 1), border_value=0)
    ids = np.arange(1, number+1)
    component_area = ndimage.sum(area_grid, labels, ids)
    table = pd.DataFrame({'component': ids, 'cells': ndimage.sum(gaps, labels, ids).astype('i8'),
                          'area_km2': component_area,
                          'equivalent_radius_km': np.sqrt(component_area/np.pi),
                          'maximum_nearest_observation_km': ndimage.maximum(distance, labels, ids) if number else [],
                          'touches_analysis_or_geometry_boundary': ndimage.maximum(boundary, labels, ids).astype(bool) if number else []})
    summary = {'source_cells': int(domain.sum()), 'geometry_cells': int((geometry & domain).sum()),
               'observed_cells': int(support.sum()), 'retrieval_gap_cells': int(gaps.sum()),
               'no_geometry_cells': int((~geometry & domain).sum()), 'components': int(number),
               'gap_cells_beyond_100km': int((distance[gaps] > 100).sum()),
               'gap_cells_beyond_200km': int((distance[gaps] > 200).sum()),
               'gap_cells_without_any_observed_support': int(np.isinf(distance[gaps]).sum()),
               'support_definition': 'Any strict-QA geometry-supported retrieval on this nominal calendar day, outside held-out region/buffer. Not synchronous overpass support.'}
    return table, distance, summary


def verify_catalog(day, catalog):
    record = json.loads((catalog/'days'/f'{day}.json').read_text())
    files = raw_files(day)
    identities = {x['path']: x for x in record['sources']}
    if set(map(str, files)) != set(identities):
        raise ValueError('Raw HDF file inventory changed since completed source catalogue')
    for path in files:
        actual, old = stat_identity(path), identities[str(path)]
        if actual['bytes'] != old['size'] or actual['mtime_ns'] != old['mtime_ns']:
            raise ValueError(f'Raw HDF identity changed: {path.name}')
    return files, record['sources']


def build_day(day, directory, catalog, reader, excluded, signature):
    start = time.monotonic()
    files, identities = verify_catalog(day, catalog)
    record_path = directory/'manifest.json'
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record['signature'] != signature or record['source_identities'] != identities:
            raise ValueError('Existing day has different input identity')
        for name, h in record['output_sha256'].items():
            if sha256_file(directory/name) != h:
                raise ValueError(f'Output checksum mismatch: {name}')
        return record
    directory.mkdir(parents=True, exist_ok=True)
    fragments, native = [], np.zeros(np.prod(SHAPE), dtype='u4')
    rejected = 0
    for i, path in enumerate(files, 1):
        parts, cells, counts, count_rejected = tile_fragments(path)
        native[cells] += counts
        fragments.extend(parts); rejected += count_rejected
        if i % 10 == 0 or i == len(files):
            print(f'{day}: native tiles {i}/{len(files)}', flush=True)
    verify_catalog(day, catalog)
    if not fragments:
        raise ValueError('No geometry-supported rows; explicit source/geometry investigation required')
    combined = pd.concat(fragments, ignore_index=True)
    del fragments
    observed, geometry = np.zeros(len(native), bool), np.zeros(len(native), bool)
    output_hashes, orbit_info = {}, []
    for token, block in combined.groupby('orbit_token', sort=True):
        frame = finalize_fragment(block, excluded)
        idx = frame.flat_grid_index.to_numpy()
        geometry[idx] = True
        observed[idx[frame.observed_native_pixels.to_numpy() > 0]] = True
        frame, provenance = add_features(frame, token, reader)
        name = f'{token}.parquet'; temp = directory/(name+'.partial')
        frame.to_parquet(temp, index=False); os.replace(temp, directory/name)
        output_hashes[name] = sha256_file(directory/name)
        orbit_info.append({'token': token, 'rows': len(frame),
                           'eligible_observed_cells': int(frame.maiac_aod.notna().sum()),
                           'predictor_provenance': provenance})
        print(f'{day}: aligned {token}, {len(frame)} cells', flush=True)
    del combined
    shape = SHAPE
    table, distance, summary = gap_statistics(geometry.reshape(shape), observed.reshape(shape),
                                              (native > 0).reshape(shape), excluded.reshape(shape))
    table.to_parquet(directory/'gap_components.parquet', index=False)
    np.savez_compressed(directory/'daily_support.npz', lat=LAT, lon=LON,
                        native_pixel_count=native.reshape(shape), geometry_present=geometry.reshape(shape),
                        retrieval_present=observed.reshape(shape), spatial_exclusion=excluded.reshape(shape),
                        nearest_daily_observation_km=distance)
    for name in ('gap_components.parquet', 'daily_support.npz'):
        output_hashes[name] = sha256_file(directory/name)
    record = {'date': day, 'signature': signature, 'source_identities': identities,
              'source_hash_policy': 'Reuse measured hashes from completed 75-day catalogue after matching inventory, file size and nanosecond mtime before/after reads.',
              'output_sha256': output_hashes, 'orbit_fragments': orbit_info,
              'geometry_grid_rows': sum(x['rows'] for x in orbit_info),
              'eligible_observed_rows': sum(x['eligible_observed_cells'] for x in orbit_info),
              'qa_valid_native_measurements_without_daylight_geometry': rejected,
              'daily_gap_summary': summary, 'seconds': time.monotonic()-start,
              'completed_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(record_path, record)
    return record


def validate_design(design, protocol, dates):
    if design['version'] != VERSION or design['purpose'] != 'development_grid_inputs':
        raise ValueError('Wrong grid-input design')
    low, high = protocol['phase_years']['development']
    if not dates or len(set(dates)) != len(dates) or not set(dates) <= set(design['dates']):
        raise ValueError('Dates must be unique members of the design')
    for day in dates:
        d = datetime.strptime(day, '%Y-%m-%d')
        if d.strftime('%Y-%m-%d') != day or not low <= d.year <= high:
            raise ValueError('Only development dates may be processed')
    return set(range(low, high+1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/orbit_grid_development_v1.json')
    parser.add_argument('--out-dir', type=Path, default=PROJECT/'results/rebuild_2026_12_05/orbit_grid_development_v1')
    parser.add_argument('--only-dates', nargs='+')
    args = parser.parse_args(argv)
    design = json.loads(args.design.read_text())
    protocol_path = PROJECT/'config/revision_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    dates = sorted(args.only_dates or design['dates'])
    years = validate_design(design, protocol, dates)
    catalog = PROJECT/design['source_catalog']
    catalogue_status = json.loads((catalog/'status.json').read_text())
    if catalogue_status['state'] != 'complete' or not set(dates) <= set(catalogue_status['completed_dates']):
        raise ValueError('Source catalogue must be complete')
    code_names = ['src/revision/orbit_grid_builder.py', 'src/revision/subdaily.py',
                  'src/revision/geometry_clock.py', 'src/revision/native_collocation.py',
                  'src/revision/build_daily_features.py', 'src/revision/time_alignment_experiment.py',
                  'src/revision/run_experiments.py', 'src/features/feature_engineering.py',
                  'src/models/model_registry.py', 'src/validation/natural_gap_experiment.py',
                  'src/core/spatial_oi.py']
    fingerprints = {p: sha256_file(PROJECT/p) for p in code_names}
    inputs = {'design_sha256': sha256_file(args.design), 'protocol_sha256': sha256_file(protocol_path),
              'catalogue_manifest_sha256': sha256_file(catalog/'manifest.json'),
              'source_sha256': fingerprints, 'dates': dates}
    signature = identity_hash(inputs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    state = {'state': 'running', 'signature': signature, **inputs, 'completed_dates': [],
             'total_dates': len(dates), 'started_utc': datetime.now(timezone.utc).isoformat(),
             'final_test_values_opened': False, 'model_selection_performed': False}
    status = args.out_dir/'status.json'
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status.exists() and json.loads(status.read_text())['signature'] != signature:
            raise ValueError('Output directory belongs to a different run; use a new output directory')
        atomic_json(status, state)
        try:
            lat, lon = np.meshgrid(LAT, LON, indexing='ij')
            excluded = training_exclusion(lat.ravel(), lon.ravel(), protocol['spatial_holdout'])
            sources = load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json',
                PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
            records = []
            with SubdailyReader(sources, PROJECT/'data/subdaily_predictors/header_index_v1',
                                allowed_years=years, cache_fields=384) as reader:
                for day in dates:
                    if any(sha256_file(PROJECT/p) != h for p, h in fingerprints.items()):
                        raise ValueError('Source code changed during run')
                    if sha256_file(args.design) != inputs['design_sha256'] or sha256_file(protocol_path) != inputs['protocol_sha256']:
                        raise ValueError('Design or protocol changed during run')
                    state.update(current_date=day, updated_utc=datetime.now(timezone.utc).isoformat())
                    atomic_json(status, state)
                    record = build_day(day, args.out_dir/'days'/day, catalog, reader, excluded, signature)
                    records.append({k: record[k] for k in ('date', 'geometry_grid_rows', 'eligible_observed_rows', 'daily_gap_summary', 'seconds')})
                    state['completed_dates'].append(day)
                    state.update(last_day=records[-1], updated_utc=datetime.now(timezone.utc).isoformat())
                    atomic_json(status, state)
                    print(f'COMPLETE {day} ({len(records)}/{len(dates)}): {record["geometry_grid_rows"]} orbit-grid rows', flush=True)
            atomic_json(args.out_dir/'summary.json', {'days': records, 'design': design,
                                                      'scientific_reviewer_closure': False})
            state.update(state='complete', current_date=None, completed_utc=datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            state['updated_utc'] = datetime.now(timezone.utc).isoformat()
            atomic_json(status, state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
