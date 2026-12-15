"""Development native/grid weighting ablations on fixed geometry clocks.

Reads raw MAIAC station neighbourhoods and completed overpass reference rows.
The reference clock/value is identical across all factors. No RF is fitted and
no daily target is selected. File edges are unknown, not invented swath edges.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from . import native_collocation as nc
from .build_daily_features import atomic_json, identity_hash, sha256_file, packed_valid
from .geometry_clock import geometry_mask
from .orbit_grid_builder import expand_geometry, verify_catalog
from .run_experiments import training_exclusion
from .time_alignment_experiment import point_metrics

PROJECT = Path(__file__).resolve().parents[2]
VERSION = 'development_target_weight_ablation_v1'


def now():
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=8192)
def station_bounds(lat, lon):
    return nc.station_crop_bounds(lat, lon, 25, .05)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_design(design, source, protocol, dates):
    require(design['version'] == VERSION and source['state'] == 'complete', 'Wrong or incomplete source/design')
    require(source['signature'] == design['source_signature'], 'Source signature differs')
    require(set(design['dates']) == set(source['completed_dates']), 'Source calendar differs')
    require(dates and len(set(dates)) == len(dates) and set(dates) <= set(design['dates']), 'Invalid date subset')
    low, high = protocol['phase_years']['development']
    for day in design['dates']:
        parsed = datetime.strptime(day, '%Y-%m-%d')
        require(parsed.strftime('%Y-%m-%d') == day and low <= parsed.year <= high, 'Only development dates allowed')
    variants = design['variants']
    require(len({v['id'] for v in variants}) == len(variants) and variants[0]['id'] == 'equal', 'Invalid variant identities')
    for v in variants:
        require(v['edge_width_pixels'] >= 0 and v['uncertainty_scale'] > 0 and
                v['transform'] in ['raw', 'one_minus_exp_negative_weight'], 'Invalid weighting parameters')


def scaled_valid(raw, attributes):
    raw = np.asarray(raw)
    valid = packed_valid(raw, attributes)
    values = (raw.astype('f8') - attributes.get('add_offset', 0)) * attributes['scale_factor']
    return np.where(valid, values, np.nan)


def edge_fields(geometry, maximum_width):
    """Distance to known invalid geometry; first unknown pixel is beyond tile.

    True padding prevents an implicit exterior zero influencing distances within
    the largest taper. Entirely valid tiles have no known edge (infinite D).
    B is distance in native pixel-centre units to the nearest unknown location.
    """
    geometry = np.asarray(geometry, bool)
    require(geometry.ndim == 2, '2-D geometry required')
    if geometry.all():
        distance = np.full(geometry.shape, np.inf)
    else:
        pad = int(np.ceil(maximum_width))+2
        distance = distance_transform_edt(np.pad(geometry, pad, constant_values=True))[pad:-pad, pad:-pad]
    r, c = np.indices(geometry.shape)
    boundary = np.minimum.reduce([r+1, c+1, geometry.shape[0]-r, geometry.shape[1]-c]).astype(float)
    return distance, boundary


def edge_factor(distance, unknown_distance, width):
    if width == 0:
        return np.ones_like(distance, dtype=float)
    distance, unknown_distance = np.broadcast_arrays(distance, unknown_distance)
    determinate = (unknown_distance >= width) | (distance <= unknown_distance)
    x = np.clip(distance/width, 0, 1)
    return np.where(determinate, x*x*(3-2*x), np.nan)


def weight_matrix(pixels, variants):
    weights = []
    for v in variants:
        value = np.ones(len(pixels), dtype=float)
        if v['angle']:
            value *= pixels.cos_vza.to_numpy()**2
        if v['uncertainty']:
            value *= np.exp(-np.clip(pixels.uncertainty470.to_numpy(), 0, 1)/v['uncertainty_scale'])
        if v['edge_width_pixels']:
            value *= edge_factor(pixels.edge_distance.to_numpy(), pixels.unknown_distance.to_numpy(),
                                 v['edge_width_pixels'])
        if v['transform'] == 'one_minus_exp_negative_weight':
            value = -np.expm1(-value)
        weights.append(value)
    return np.column_stack(weights)


def select_geometry_measurement(pixels, clock):
    """Deduplicate native locations before inspecting retrieval success."""
    p = pixels.copy()
    p['clock_distance_ns'] = np.abs(p.timestamp_ns.to_numpy()-pd.Timestamp(clock).value)
    p = p.sort_values(['pixel_id', 'clock_distance_ns', 'token'], kind='stable')
    duplicated_locations = int(p.loc[p.duplicated('pixel_id', keep=False), 'pixel_id'].nunique())
    return p.drop_duplicates('pixel_id', keep='first').drop(columns='clock_distance_ns'), duplicated_locations


def tile_pixels(path, rows, protocol, maximum_width):
    """Read complete tile geometry but only cropped native AOD/QA/uncertainty."""
    from pyhdf.SD import SD, SDC
    hdf = SD(str(path), SDC.READ)
    outputs, diagnostics = [], []
    try:
        attrs = hdf.attributes()
        aod, qa, uncertainty = [hdf.select(k) for k in ['Optical_Depth_055', 'AOD_QA', 'AOD_Uncertainty']]
        shape = tuple(aod.info()[2]); norbits, ny, nx = shape
        require(tuple(qa.info()[2]) == shape and tuple(uncertainty.info()[2]) == shape, 'Native SDS dimensions differ')
        require(np.asarray(qa.attributes()['valid_range']).max() == 65535, 'QA range truncated')
        stamps = nc.parse_orbit_timestamps(attrs['Orbit_time_stamp'], norbits)
        require(int(attrs['Orbit_amount']) == norbits, 'Orbit amount differs')
        bounds = nc.tile_bounds(attrs['StructMetadata.0'])
        crops = {}
        for row_id, row in rows.iterrows():
            crop = nc.crop_indices(bounds, (ny, nx), station_bounds(row.station_lat, row.station_lon))
            if crop is not None:
                crops[row_id] = crop
        if not crops:
            return outputs, diagnostics
        vsds, ssds = hdf.select('cosVZA'), hdf.select('cosSZA')
        raw_v, raw_s = vsds.get(), ssds.get()
        valid_geometry = geometry_mask(raw_v, vsds.attributes(), raw_s, ssds.attributes())
        require(valid_geometry.shape[0] == norbits, 'Geometry orbit dimension differs')
        cosines = scaled_valid(raw_v, vsds.attributes())
        ulx, uly, lrx, lry = bounds
        dx, dy = (lrx-ulx)/nx, (lry-uly)/ny
        tile = path.name.split('.')[2]
        coordinates = {}
        for row_id, (r0, r1, c0, c1) in crops.items():
            rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
            lon, lat = nc.TO_GEO.transform(ulx+(cc+.5)*dx, uly+(rr+.5)*dy)
            gi, gj = nc.grid_indices(lat, lon, .05)
            held = training_exclusion(lat, lon, protocol['spatial_holdout'])
            roi = (lat >= 10) & (lat < 50) & (lon >= -30) & (lon < 70)
            identifiers = np.array([f'{tile}:{r}:{c}' for r, c in zip(rr.ravel(), cc.ravel())]).reshape(rr.shape)
            coordinates[row_id] = (lat, lon, gi, gj, identifiers, roi & ~held)
        for orbit, (timestamp, platform, token) in enumerate(stamps):
            selected = [row_id for row_id in crops if token in rows.loc[row_id, 'orbit_tokens'].split('|')]
            if not selected:
                continue
            geom = expand_geometry(valid_geometry[orbit], (ny, nx))
            fy, fx = ny//cosines.shape[1], nx//cosines.shape[2]
            view = np.repeat(np.repeat(cosines[orbit], fy, axis=0), fx, axis=1)
            distance, boundary = edge_fields(geom, maximum_width)
            for row_id in selected:
                row = rows.loc[row_id]
                r0, r1, c0, c1 = crops[row_id]
                start, count = (orbit, r0, c0), (1, r1-r0, c1-c0)
                araw = aod.get(start=start, count=count)[0]
                qraw = qa.get(start=start, count=count)[0]
                uraw = uncertainty.get(start=start, count=count)[0]
                values = scaled_valid(araw, aod.attributes())
                valid = packed_valid(qraw, qa.attributes()) & nc.strict_qa(qraw)
                values[~valid] = np.nan
                u = scaled_valid(uraw, uncertainty.attributes())
                lat, lon, gi, gj, identifiers, allowed = coordinates[row_id]
                keep = geom[r0:r1, c0:c1] & allowed
                if keep.any():
                    f = pd.DataFrame({'pixel_id': identifiers[keep], 'timestamp_ns': timestamp.value,
                        'token': token, 'aod': values[keep], 'uncertainty470': u[keep],
                        'cos_vza': view[r0:r1, c0:c1][keep], 'edge_distance': distance[r0:r1, c0:c1][keep],
                        'unknown_distance': boundary[r0:r1, c0:c1][keep],
                        'grid_i': gi[keep], 'grid_j': gj[keep],
                        'distance_km': nc.distances_km(lat[keep], lon[keep], row.station_lat, row.station_lon)})
                    outputs.append((row_id, f))
            diagnostics.append({'tile': tile, 'token': token, 'native_pixel_metres_x': dx,
                                'native_pixel_metres_y': -dy,
                                'uncertainty_long_name': uncertainty.attributes().get('long_name'),
                                'aod_packed_valid_range': list(map(int, aod.attributes()['valid_range']))})
    finally:
        hdf.end()
    return outputs, diagnostics


def aggregate_predictions(pixels, row, design):
    """Two pixel policies and seven explicitly different spatial estimands."""
    variants = design['variants']
    if len(pixels):
        weights = weight_matrix(pixels, variants)
        target = np.isfinite(pixels.aod.to_numpy())
        eligible = target[:, None] & np.isfinite(weights) & (weights > 0)
        common = eligible.all(axis=1)
        codes, inverse = np.unique(pixels[['grid_i', 'grid_j']].to_numpy(), axis=0, return_inverse=True)
        grid_distance = nc.distances_km(10+(codes[:, 0]+.5)*.05, -30+(codes[:, 1]+.5)*.05,
                                        row.station_lat, row.station_lon)
        ci, cj = nc.grid_indices(row.station_lat, row.station_lon, .05)
        cell = (pixels.grid_i.to_numpy() == ci) & (pixels.grid_j.to_numpy() == cj)
    else:
        weights = np.empty((0, len(variants))); target = np.zeros(0, bool)
        eligible = np.zeros_like(weights, dtype=bool); common = target.copy()
        inverse = np.zeros(0, int); codes = np.zeros((0, 2)); grid_distance = np.zeros(0); cell = target.copy()
    invalid_uncertainty = ~np.isfinite(pixels.uncertainty470.to_numpy()) if len(pixels) else target.copy()
    edge_unknown = {width: ~np.isfinite(edge_factor(pixels.edge_distance.to_numpy(), pixels.unknown_distance.to_numpy(), width))
                    if len(pixels) else target.copy()
                    for width in sorted({v['edge_width_pixels'] for v in variants if v['edge_width_pixels']})}
    supports = [('single_cell', cell, 1)]
    for radius in design['radii_km']:
        supports.append((f'native_{radius:g}km', pixels.distance_km.to_numpy() <= radius if len(pixels) else target,
                         design['minimum_native_pixels']))
        supports.append((f'grid_{radius:g}km', grid_distance <= radius, 1))
    results = []
    values = np.nan_to_num(pixels.aod.to_numpy(), nan=0.) if len(pixels) else np.zeros(0)
    for policy in ['method_available_pixels', 'common_pixels']:
        for j, variant in enumerate(variants):
            valid = eligible[:, j] if policy == 'method_available_pixels' else common
            w = np.where(valid, weights[:, j], 0)
            cell_w = np.bincount(inverse, weights=w, minlength=len(codes))
            cell_sum = np.bincount(inverse, weights=w*values, minlength=len(codes))
            cell_n = np.bincount(inverse, weights=valid.astype(int), minlength=len(codes))
            for name, mask, minimum in supports:
                spatial = mask[inverse] if name.startswith('grid_') else mask
                candidate = target & spatial
                if name.startswith('grid_'):
                    cells = mask & (cell_w > 0)
                    n = int(cell_n[cells].sum())
                    prediction = float(np.mean(cell_sum[cells]/cell_w[cells])) if cells.any() else np.nan
                    ncells = int(cells.sum())
                else:
                    selected = valid & mask
                    n = int(selected.sum())
                    prediction = float(np.average(values[selected], weights=w[selected])) if n >= minimum else np.nan
                    ncells = len(np.unique(inverse[selected]))
                results.append({'variant': variant['id'], 'pixel_policy': policy, 'support': name,
                                'prediction': prediction, 'used_native_pixels': n, 'used_grid_cells': ncells,
                                'geometry_native_pixels': len(pixels), 'valid_target_pixels': int(target.sum()),
                                'common_valid_pixels': int(common.sum()),
                                'support_geometry_native_pixels': int(spatial.sum()),
                                'support_valid_target_pixels': int(candidate.sum()),
                                'support_common_valid_pixels': int((common & spatial).sum()),
                                'support_invalid_uncertainty_pixels': int((candidate & invalid_uncertainty).sum()),
                                **{f'support_unknown_edge_pixels_w{width:g}': int((candidate & missing).sum())
                                   for width, missing in edge_unknown.items()}})
    return results


def source_unchanged(spec):
    for name, digest in spec['source_sha256'].items():
        require(sha256_file(PROJECT/name) == digest, 'Weight-ablation source/design changed during run')


def validate_reference(base):
    # Terra and Aqua can have equal nominal UTC labels; platform is part of identity.
    require(not base.duplicated(['AERONET_Site', 'overpass_utc', 'platform']).any(),
            'Duplicate station-platform-overpass reference')
    require(not base.clock_uses_aod_or_qa.any(), 'Reference clock depends on target availability')


def process_day(spec, day):
    source_unchanged(spec)
    start = time.monotonic()
    catalog = Path(spec['source_catalog']); out = Path(spec['out_dir'])/'days'
    record_path = out/(day+'.json')
    reference_record = catalog/'days'/(day+'.json')
    require(sha256_file(reference_record) == spec['reference_day_sha256'][day], 'Reference manifest changed')
    original = json.loads(reference_record.read_text())
    reference = catalog/'days'/(day+'.parquet')
    require(sha256_file(reference) == original['parquet_sha256'], 'Reference parquet changed')
    files, identities = verify_catalog(day, catalog)
    if record_path.exists():
        r = json.loads(record_path.read_text())
        require(r['signature'] == spec['signature'] and r['sources'] == identities, 'Existing weight run identity differs')
        require(sha256_file(out/(day+'.parquet')) == r['parquet_sha256'], 'Existing weight output checksum differs')
        return r
    base = pd.read_parquet(reference)
    validate_reference(base)
    pieces = {index: [] for index in base.index}; diagnostics = []
    for path in files:
        blocks, info = tile_pixels(path, base, spec['protocol'], max(v['edge_width_pixels'] for v in spec['variants']))
        for row_id, pixels in blocks:
            pieces[row_id].append(pixels)
        diagnostics.extend(info)
    verify_catalog(day, catalog)
    all_rows = []; duplicate_locations = 0
    for row_id, row in base.iterrows():
        if pieces[row_id]:
            pixels, duplicates = select_geometry_measurement(pd.concat(pieces[row_id], ignore_index=True), row.overpass_utc)
        else:
            pixels, duplicates = pd.DataFrame(), 0
        duplicate_locations += duplicates
        identity = {k: row[k] for k in ['date', 'AERONET_Site', 'overpass_utc', 'platform',
                                       'station_geometry_covered', 'aeronet_n', 'aeronet_aod550']}
        identity.update(duplicate_geometry_locations=duplicates)
        for result in aggregate_predictions(pixels, row, spec):
            all_rows.append({**identity, **result})
    frame = pd.DataFrame(all_rows)
    frame.to_parquet(out/(day+'.parquet'), index=False)
    source_unchanged(spec)
    record = {'date': day, 'signature': spec['signature'], 'sources': identities,
              'source_hash_policy': 'Reuse measured HDF SHA256 after current inventory/size/mtime verification before/after reads.',
              'reference_day_sha256': spec['reference_day_sha256'][day],
              'reference_rows': len(base), 'result_rows': len(frame), 'duplicate_geometry_locations': duplicate_locations,
              'geometry_and_scaling': diagnostics, 'seconds': time.monotonic()-start,
              'parquet_sha256': sha256_file(out/(day+'.parquet')), 'completed_utc': now()}
    atomic_json(record_path, record)
    print(f'{day}: {len(base)} fixed overpasses, {len(frame)} weighting rows', flush=True)
    return record


def summarize(frame, design, out):
    metrics, contrasts = [], []
    variant_ids = [v['id'] for v in design['variants']]
    keys = ['date', 'AERONET_Site', 'overpass_utc', 'platform', 'station_geometry_covered', 'aeronet_aod550']
    for (support, policy), block in frame.groupby(['support', 'pixel_policy'], sort=True):
        wide = block.pivot(index=keys, columns='variant', values='prediction').reset_index()
        finite_reference = np.isfinite(wide.aeronet_aod550)
        common = finite_reference & np.isfinite(wide[variant_ids]).all(axis=1)
        subsets = [('overall', 'all', np.ones(len(wide), bool)),
                   ('station_geometry', 'centre_covered', wide.station_geometry_covered.to_numpy()),
                   ('station_geometry', 'centre_not_covered', ~wide.station_geometry_covered.to_numpy())]
        subsets += [('platform', p, (wide.platform == p).to_numpy()) for p in ['Terra', 'Aqua']]
        truth = wide.aeronet_aod550.to_numpy()
        for label, lo, hi in [('le_0.2', -np.inf, .2), ('0.2_0.8', .2, .8), ('0.8_1.5', .8, 1.5), ('gt_1.5', 1.5, np.inf)]:
            subsets.append(('aod_regime', label, (truth > lo) & (truth <= hi)))
        for variant in variant_ids:
            for sample, valid in [('method_available_rows', finite_reference & np.isfinite(wide[variant])),
                                  ('all_method_common_rows', common)]:
                for stratum, label, selected in subsets:
                    use = valid & selected; f = wide.loc[use]
                    result = {'support': support, 'pixel_policy': policy, 'variant': variant,
                              'sample': sample, 'stratum': stratum, 'group': label,
                              'geometry_clock_rows': int(np.sum(selected)),
                              'reference_rows': int(np.sum(selected & finite_reference)),
                              'excluded_estimator_rows': int(np.sum(selected & finite_reference & ~valid)),
                              'dates': f.date.nunique(), 'stations': f.AERONET_Site.nunique()}
                    result.update(point_metrics(f.aeronet_aod550, f[variant]) if len(f) else
                                  {'n': 0, 'rmse': np.nan, 'mae': np.nan, 'bias': np.nan, 'pearson_r': np.nan, 'r2': np.nan})
                    metrics.append(result)
        # Paired weighting effects: identical pixels AND station-overpass rows.
        if policy == 'common_pixels' and common.any():
            f = wide.loc[common].copy()
            errors = f[variant_ids].to_numpy()-f.aeronet_aod550.to_numpy()[:, None]
            codes, days = pd.factorize(f.date, sort=True)
            n = np.bincount(codes)
            sse = np.stack([np.bincount(codes, weights=errors[:, j]**2) for j in range(len(variant_ids))], axis=1)
            rng = np.random.default_rng(design['seed'])
            draw = rng.integers(0, len(days), (design['bootstrap_repetitions'], len(days)))
            sampled_rmse = np.sqrt(sse[draw].sum(axis=1)/n[draw].sum(axis=1)[:, None])
            point = np.sqrt(np.mean(errors**2, axis=0))
            for j, variant in enumerate(variant_ids[1:], 1):
                interval = np.percentile(sampled_rmse[:, j]-sampled_rmse[:, 0], [2.5, 97.5])
                contrasts.append({'support': support, 'variant': variant, 'baseline': variant_ids[0],
                    'pixel_policy': policy, 'sample': 'all_method_common_rows', 'n': len(f), 'dates': len(days),
                    'delta_rmse_variant_minus_equal': float(point[j]-point[0]),
                    'date_bootstrap_95_interval': interval.tolist(), 'repetitions': design['bootstrap_repetitions'],
                    'fewer_than_30_dates_warning': len(days) < 30,
                    'interpretation': 'Development-only paired diagnostic; unadjusted exploratory intervals, not final selection evidence.'})
    pd.DataFrame(metrics).to_csv(out/'metrics.csv', index=False)
    atomic_json(out/'paired_contrasts.json', {'cluster_unit': 'calendar_date', 'contrasts': contrasts,
                'scientific_closure': False, 'multiplicity': 'No confirmatory familywise claim; exploratory development contrasts.'})
    return {'metric_rows': len(metrics), 'paired_contrasts': len(contrasts)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/target_weight_development_v1.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--only-dates', nargs='+')
    args = parser.parse_args(argv)
    args.design = args.design.resolve()
    args.out_dir = args.out_dir.resolve()
    require(1 <= args.workers <= 4, 'Use one to four workers')
    design = json.loads(args.design.read_text()); catalog = PROJECT/design['source_catalog']
    source = json.loads((catalog/'manifest.json').read_text())
    protocol = json.loads((PROJECT/'config/revision_protocol.json').read_text())
    dates = sorted(args.only_dates or design['dates'])
    validate_design(design, source, protocol, dates)
    for name, digest in source['source_sha256'].items():
        require(sha256_file(PROJECT/name) == digest, 'Original source changed')
    require(sha256_file(PROJECT/'config/revision_protocol.json') == source['protocol_sha256'], 'Frozen protocol changed')
    code = {**source['source_sha256']}
    for name in ['src/revision/target_weight_ablation.py', 'src/revision/orbit_grid_builder.py',
                 'src/revision/run_experiments.py', 'src/core/spatial_oi.py',
                 'config/revision_protocol.json', str(args.design.relative_to(PROJECT))]:
        code[name] = sha256_file(PROJECT/name)
    spec = {**design, 'dates': dates, 'source_catalog': str(catalog), 'protocol': protocol,
            'out_dir': str(args.out_dir), 'source_sha256': code,
            'reference_manifest_sha256': sha256_file(catalog/'manifest.json'),
            'reference_day_sha256': {day: sha256_file(catalog/'days'/(day+'.json')) for day in dates}}
    spec['signature'] = identity_hash({k: v for k, v in spec.items() if k != 'out_dir'})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.out_dir/'days').mkdir(exist_ok=True)
        plan = args.out_dir/'plan.json'
        if plan.exists():
            require(json.loads(plan.read_text())['signature'] == spec['signature'], 'Different weight experiment already exists')
        else:
            atomic_json(plan, spec)
        state = {'state': 'running', 'stage': 'raw_weight_ablations', 'signature': spec['signature'],
                 'started_utc': now(), 'total_dates': len(dates), 'completed_dates': [], 'workers': args.workers,
                 'model_fit_performed': False, 'target_selected': False, 'final_test_values_opened': False,
                 'scientific_reviewer_closure': False}
        status = args.out_dir/'status.json'; atomic_json(status, state)
        try:
            records = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                pending = {pool.submit(process_day, spec, day): day for day in dates}
                for future in as_completed(pending):
                    try:
                        record = future.result()
                    except Exception as exc:
                        # Publish the failure before executor shutdown waits for active workers.
                        state.update(state='failed', failed_date=pending[future],
                                     error=f'{type(exc).__name__}: {exc}', updated_utc=now())
                        atomic_json(status, state)
                        for other in pending:
                            other.cancel()
                        raise
                    records.append(record)
                    state.update(completed_dates=sorted(r['date'] for r in records), updated_utc=now())
                    atomic_json(status, state)
                    print(f'weight_ablations: {len(records)}/{len(dates)}', flush=True)
            source_unchanged(spec)
            state.update(stage='paired_development_analysis', updated_utc=now()); atomic_json(status, state)
            frames = []
            for record in sorted(records, key=lambda r: r['date']):
                path = args.out_dir/'days'/(record['date']+'.parquet')
                require(sha256_file(path) == record['parquet_sha256'], 'Completed weighting result changed')
                frames.append(pd.read_parquet(path))
            frame = pd.concat(frames, ignore_index=True)
            frame.to_parquet(args.out_dir/'station_overpass_weights.parquet', index=False)
            summary = summarize(frame, design, args.out_dir)
            atomic_json(args.out_dir/'summary.json', {'state': 'complete', 'signature': spec['signature'],
                'days': len(records), 'reference_rows': sum(r['reference_rows'] for r in records),
                'result_rows': len(frame), 'variants': len(design['variants']), **summary,
                'claim_limits': design['claim_limits'], 'scientific_reviewer_closure': False,
                'completed_utc': now()})
            state.update(state='complete', stage=None, completed_utc=now())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}', updated_utc=now())
            raise
        finally:
            atomic_json(status, state)


if __name__ == '__main__':
    main()
