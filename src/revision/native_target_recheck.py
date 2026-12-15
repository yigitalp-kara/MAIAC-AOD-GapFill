"""Recheck geometry-owned training targets against independent raw station crops."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import native_collocation as nc
from .build_daily_features import LAT, LON, SHAPE, atomic_json, packed_valid, sha256_file
from .geometry_clock import geometry_mask
from .geometry_unique import geometry_unique
from .orbit_grid_builder import verify_catalog

PROJECT = Path(__file__).resolve().parents[2]
STATE = {}
KEYS = ['date', 'AERONET_Site', 'platform', 'overpass_utc']


@lru_cache(maxsize=4096)
def local_cells(lat, lon):
    ii = np.flatnonzero(np.abs(LAT-lat) < .4)
    jj = np.flatnonzero(np.abs(LON-lon) < .4/np.cos(np.radians(lat)))
    i, j = np.meshgrid(ii, jj, indexing='ij')
    distances = nc.distances_km(LAT[i], LON[j], lat, lon)
    keep = distances <= 25.
    return (i*SHAPE[1]+j)[keep], distances[keep]


def aggregate_native(pixels):
    """Independent pandas aggregation; not the streaming bincount implementation."""
    columns = ['orbit_token', 'flat_grid_index', 'geometry_native_pixels', 'observed_native_pixels', 'maiac_aod']
    if pixels.empty:
        return pd.DataFrame(columns=columns)
    if pixels.duplicated(['orbit_token', 'pixel_id']).any():
        raise ValueError('Duplicated native measurement')
    g = pixels.groupby(['orbit_token', 'flat_grid_index'], sort=True).aod.agg(['size', 'count', 'mean']).reset_index()
    return g.rename(columns={'size': 'geometry_native_pixels', 'count': 'observed_native_pixels', 'mean': 'maiac_aod'})


def predictions(pixels, row, cells, distances, excluded):
    values = pixels.aod.to_numpy(float) if len(pixels) else np.empty(0)
    valid = np.isfinite(values)
    native_distance = pixels.distance_km.to_numpy(float) if len(pixels) else np.empty(0)
    station_i, station_j = nc.grid_indices(row.station_lat, row.station_lon, .05)
    station_id = int(station_i*SHAPE[1]+station_j)
    grids = pixels.groupby('flat_grid_index').aod.agg(['count', 'mean']) if len(pixels) else pd.DataFrame(columns=['count', 'mean'])
    output = []
    for minimum in [1, 5]:
        for radius in [5, 10, 25]:
            use = valid & (native_distance <= radius)
            n = int(use.sum())
            output.append({'support': f'native_{radius}km', 'minimum_native_support': minimum,
                           'prediction': float(values[use].mean()) if n >= minimum else np.nan,
                           'used_native_pixels': n, 'used_grid_cells': 0})
            ids = cells[(distances <= radius) & ~excluded[cells]]
            block = grids.reindex(ids);good = block['count'] >= minimum
            output.append({'support': f'grid_{radius}km', 'minimum_native_support': minimum,
                           'prediction': float(block.loc[good, 'mean'].mean()) if good.any() else np.nan,
                           'used_native_pixels': int(block.loc[good, 'count'].sum()), 'used_grid_cells': int(good.sum())})
        block = grids.reindex([station_id]);n = int(block['count'].fillna(0).iloc[0])
        output.append({'support': 'single_cell', 'minimum_native_support': minimum,
                       'prediction': float(block['mean'].iloc[0]) if n >= minimum else np.nan,
                       'used_native_pixels': n, 'used_grid_cells': int(n >= minimum)})
    return output


def init_worker(plan):
    global STATE
    base = PROJECT/plan['calendar_design']
    with np.load(base/'spatial_masks.npz', allow_pickle=False) as z:
        excluded = z['primary_excluded'].ravel()
    groups = pd.read_csv(base/'station_groups.csv')
    held_sites = set(groups.loc[groups.held_station, 'site'])
    training = PROJECT/plan['training_source']
    STATE = {'plan': plan, 'excluded': excluded, 'held_sites': held_sites,
             'training_summary': json.loads((training/'summary.json').read_text())}


def read_tile(path, refs):
    from pyhdf.SD import SD, SDC
    h = SD(str(path), SDC.READ);pieces = [];centre = set()
    try:
        attrs = h.attributes();aod = h.select('Optical_Depth_055');qa = h.select('AOD_QA')
        norbits, ny, nx = tuple(aod.info()[2])
        if tuple(qa.info()[2]) != (norbits, ny, nx) or max(qa.attributes()['valid_range']) != 65535:
            raise ValueError('Invalid target or QA dimensions/range')
        stamps = nc.parse_orbit_timestamps(attrs['Orbit_time_stamp'], norbits)
        bounds = nc.tile_bounds(attrs['StructMetadata.0']);ulx, uly, lrx, lry = bounds
        dx, dy = (lrx-ulx)/nx, (lry-uly)/ny
        crops = {}
        for row_id, row in refs.iterrows():
            crop = nc.crop_indices(bounds, (ny, nx), nc.station_crop_bounds(row.station_lat, row.station_lon, 25, .05))
            if crop is not None:
                crops[row_id] = crop
        if not crops:
            return pieces, centre
        v, s = h.select('cosVZA'), h.select('cosSZA');raw_v = v.get()
        old = geometry_mask(raw_v, v.attributes(), s.get(), s.attributes())
        cosine = (raw_v.astype(float)-v.attributes().get('add_offset', 0))*v.attributes()['scale_factor']
        owned, _ = geometry_unique(old, cosine, stamps, STATE['plan']['maximum_minutes'])
        if ny % owned.shape[1] or nx % owned.shape[2]:
            raise ValueError('Non-nested geometry grid')
        fy, fx = ny//owned.shape[1], nx//owned.shape[2]
        tile = path.name.split('.')[2]
        for row_id, (r0, r1, c0, c1) in crops.items():
            row = refs.loc[row_id]
            rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
            lon, lat = nc.TO_GEO.transform(ulx+(cc+.5)*dx, uly+(rr+.5)*dy)
            gi, gj = nc.grid_indices(lat, lon, .05)
            inside = (gi >= 0)&(gi < SHAPE[0])&(gj >= 0)&(gj < SHAPE[1])
            ids = gi*SHAPE[1]+gj
            allowed = np.zeros(inside.shape, bool);allowed[inside] = ~STATE['excluded'][ids[inside]]
            pixel_ids = np.array([f'{tile}:{r}:{c}' for r, c in zip(rr.ravel(), cc.ravel())]).reshape(rr.shape)
            distance = nc.distances_km(lat, lon, row.station_lat, row.station_lon)
            sx, sy = nc.TO_SINU.transform(row.station_lon, row.station_lat)
            sr, sc = int(np.floor((sy-uly)/dy)), int(np.floor((sx-ulx)/dx))
            tokens = set(row.orbit_tokens.split('|'))
            for orbit, (_, platform, token) in enumerate(stamps):
                if token not in tokens:
                    continue
                if platform != row.platform:
                    raise ValueError('Reference token has wrong platform')
                if 0 <= sr < ny and 0 <= sc < nx and owned[orbit, sr//fy, sc//fx]:
                    centre.add(row_id)
                keep = owned[orbit, rr//fy, cc//fx] & allowed
                if not keep.any():
                    continue
                raw = aod.get(start=(orbit, r0, c0), count=(1, r1-r0, c1-c0))[0]
                q = qa.get(start=(orbit, r0, c0), count=(1, r1-r0, c1-c0))[0]
                good = packed_valid(raw, aod.attributes()) & packed_valid(q, qa.attributes()) & nc.strict_qa(q)
                value = (raw.astype(float)-aod.attributes().get('add_offset', 0))*aod.attributes()['scale_factor']
                value[~good] = np.nan
                pieces.append((row_id, pd.DataFrame({'pixel_id': pixel_ids[keep], 'orbit_token': token,
                    'flat_grid_index': ids[keep], 'aod': value[keep], 'distance_km': distance[keep]})))
    finally:
        h.end()
    return pieces, centre


def bit_at(packed, ids):
    return ((packed[ids//8] >> (ids % 8)) & 1).astype(bool)


def process_day(day, out):
    start = time.monotonic();plan = STATE['plan'];excluded = STATE['excluded']
    catalog = PROJECT/plan['reference_source'];training = PROJECT/plan['training_source']/'days'/day
    reference_record = json.loads((catalog/'days'/f'{day}.json').read_text())
    if sha256_file(catalog/'days'/f'{day}.json') != plan['reference_days_sha256'][day] or sha256_file(catalog/'days'/f'{day}.parquet') != reference_record['parquet_sha256']:
        raise ValueError('Reference identity changed')
    metadata = ['date', 'AERONET_Site', 'platform', 'overpass_utc', 'station_lat', 'station_lon', 'orbit_tokens', 'station_geometry_covered']
    base = pd.read_parquet(catalog/'days'/f'{day}.parquet', columns=metadata)
    ii, jj = nc.grid_indices(base.station_lat, base.station_lon, .05)
    ids = ii*SHAPE[1]+jj
    base['reserved_reference'] = base.AERONET_Site.isin(STATE['held_sites']).to_numpy() | excluded[ids]
    refs = base[~base.reserved_reference].copy()
    # Filter rows before decoding reference scientific values; held rows remain metadata only.
    truth = pd.read_parquet(catalog/'days'/f'{day}.parquet', columns=KEYS+['aeronet_n', 'aeronet_aod550'],
                            filters=[('AERONET_Site', 'in', refs.AERONET_Site.unique().tolist())]) if len(refs) else pd.DataFrame(columns=KEYS+['aeronet_n', 'aeronet_aod550'])
    refs = refs.merge(truth, on=KEYS, how='left', validate='one_to_one')
    if sha256_file(training/'manifest.json') != STATE['training_summary']['day_manifest_sha256'][day]:
        raise ValueError('Training day identity changed')
    tm = json.loads((training/'manifest.json').read_text())
    for name in ['samples.parquet', 'fragment_support.npz']:
        if sha256_file(training/name) != tm['output_sha256'][name]:
            raise ValueError('Training sample/support changed')
    files, identities = verify_catalog(day, catalog)
    if set(map(str, files)) != {x['path'] for x in tm['source_identities']}:
        raise ValueError('Reference and training source sets differ')
    pieces = {i: [] for i in refs.index};centre = set()
    for path in files:
        blocks, covered = read_tile(path, refs);centre.update(covered)
        for i, pixels in blocks:
            pieces[i].append(pixels)
    verify_catalog(day, catalog)
    sampled = pd.read_parquet(training/'samples.parquet', columns=['orbit_token', 'flat_grid_index', 'geometry_native_pixels', 'observed_native_pixels', 'maiac_aod'])
    with np.load(training/'fragment_support.npz', allow_pickle=False) as z:
        fragments = {token: (g, o) for token, g, o in zip(z['tokens'], z['geometry'], z['observed'])}
    prediction_rows, grid_rows = [], []
    empty = pd.DataFrame(columns=['pixel_id', 'orbit_token', 'flat_grid_index', 'aod', 'distance_km'])
    for i, row in refs.iterrows():
        pixels = pd.concat(pieces[i], ignore_index=True) if pieces[i] else empty.copy()
        if len(pixels) and pixels.pixel_id.duplicated().any():
            raise ValueError('Near-time ownership retained repeated native location')
        cells, distances = local_cells(row.station_lat, row.station_lon)
        complete = bool(not excluded[cells].any())
        eligible_cells = cells[~excluded[cells]]
        aggregated = aggregate_native(pixels)
        for token in row.orbit_tokens.split('|'):
            index = pd.Index(eligible_cells, name='flat_grid_index')
            part = aggregated[aggregated.orbit_token == token].set_index('flat_grid_index').reindex(index)
            part['orbit_token'] = token
            for col in ['geometry_native_pixels', 'observed_native_pixels']:
                part[col] = part[col].fillna(0).astype('int64')
            expected_geometry = part.geometry_native_pixels.to_numpy() > 0
            expected_observed = part.observed_native_pixels.to_numpy() > 0
            if token in fragments:
                g, o = fragments[token]
                if not np.array_equal(bit_at(g, eligible_cells), expected_geometry) or not np.array_equal(bit_at(o, eligible_cells), expected_observed):
                    raise ValueError(f'Independent cropped support differs: {day} {row.AERONET_Site} {token}')
            elif expected_geometry.any():
                raise ValueError('Cropped token absent from full support')
            part = part.reset_index();part['reference_row'] = i;grid_rows.append(part)
        identity = {k: row[k] for k in KEYS+['station_geometry_covered', 'aeronet_n', 'aeronet_aod550']}
        identity.update(revised_centre_geometry=i in centre, complete_25km_grid_neighbourhood=complete)
        for prediction in predictions(pixels, row, cells, distances, excluded):
            prediction_rows.append({**identity, **prediction})
    grid = pd.concat(grid_rows, ignore_index=True) if grid_rows else pd.DataFrame(columns=['flat_grid_index','orbit_token','geometry_native_pixels','observed_native_pixels','maiac_aod','reference_row'])
    common = grid.merge(sampled, on=['orbit_token','flat_grid_index'], suffixes=('_raw','_stored'), validate='many_to_one')
    for col in ['geometry_native_pixels','observed_native_pixels']:
        if not np.array_equal(common[col+'_raw'], common[col+'_stored']):
            raise ValueError('Independent native counts differ from sampled training target')
    if not np.allclose(common.maiac_aod_raw.to_numpy(float), common.maiac_aod_stored.to_numpy(float), rtol=1e-6, atol=2e-7, equal_nan=True):
        raise ValueError('Independent native mean differs from training target')
    folder = Path(out)/'days'/day;partial = folder.with_name('.'+day+'.partial');partial.mkdir(parents=True, exist_ok=False)
    base.to_parquet(partial/'reference_accounting.parquet', index=False)
    pd.DataFrame(prediction_rows).to_parquet(partial/'predictions.parquet', index=False)
    grid.to_parquet(partial/'raw_grid_checks.parquet', index=False)
    common.to_parquet(partial/'training_sample_checks.parquet', index=False)
    record = {'date': day, 'signature': plan['signature'], 'reference_rows': len(base), 'eligible_reference_rows': len(refs),
              'reserved_reference_rows': int(base.reserved_reference.sum()), 'grid_support_checks': len(grid),
              'sample_row_comparisons': len(common), 'distinct_sample_rows_checked': len(common[['orbit_token','flat_grid_index']].drop_duplicates()),
              'prediction_rows': len(prediction_rows), 'source_identities': identities,
              'training_manifest_sha256': STATE['training_summary']['day_manifest_sha256'][day],
              'source_policy': 'Previously measured raw SHA256 reused after path/size/ns-mtime verification; no new whole-HDF digest pass.',
              'output_sha256': {p.name: sha256_file(p) for p in partial.iterdir()},
              'all_raw_support_and_sample_checks_passed': True, 'seconds': time.monotonic()-start,
              'completed_utc': datetime.now(timezone.utc).isoformat(), 'model_fit_performed': False}
    atomic_json(partial/'manifest.json', record);os.replace(partial, folder)
    return record


def run(config, out, workers, only_dates=None):
    plan = json.loads(config.read_text());catalog = PROJECT/plan['reference_source'];training = PROJECT/plan['training_source'];base = PROJECT/plan['calendar_design']
    reference = json.loads((catalog/'manifest.json').read_text())
    training_audit = json.loads((training/'completion_audit.json').read_text())
    if reference['state'] != 'complete' or training_audit['state'] != 'passed' or not all(training_audit['checks'].values()):
        raise ValueError('Inputs not completed/audited')
    if sha256_file(training/'summary.json') != training_audit['summary_sha256']:
        raise ValueError('Training summary changed')
    dates = sorted(reference['completed_dates'])
    if only_dates:
        if len(set(only_dates)) != len(only_dates) or not set(only_dates) <= set(dates):
            raise ValueError('Invalid engineering subset')
        dates = sorted(only_dates)
    plan.update(dates=dates, full_reference_calendar=not bool(only_dates),
                reference_days_sha256={d: sha256_file(catalog/'days'/f'{d}.json') for d in dates})
    files = [config, Path(__file__), PROJECT/'scripts/audit_native_target_recheck.py',
             *[PROJECT/('src/revision/'+name+'.py') for name in ['native_collocation','build_daily_features','geometry_clock','geometry_unique','orbit_grid_builder','time_alignment_experiment','run_experiments']],
             PROJECT/'config/revision_protocol.json', training/'summary.json', training/'completion_audit.json', catalog/'manifest.json',
             base/'spatial_masks.npz', base/'station_groups.csv', base/'completion_audit.json']
    plan['source_sha256'] = {str(p.resolve().relative_to(PROJECT)): sha256_file(p) for p in files}
    plan['signature'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=False);atomic_json(out/'plan.json', plan)
    state = {'state':'running','started_utc':datetime.now(timezone.utc).isoformat(),'signature':plan['signature'],
             'total_dates':len(dates),'completed_dates':[],'workers':workers,'model_fit_performed':False,'scientific_closure':False}
    atomic_json(out/'status.json',state);records=[]
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(plan,)) as pool:
            pending = {pool.submit(process_day, day, str(out)): day for day in dates}
            for future in as_completed(pending):
                day = pending[future]
                try:
                    record = future.result()
                except Exception as exc:
                    state.update(state='failed',failed_date=day,error=str(exc));atomic_json(out/'status.json',state)
                    for f in pending:f.cancel()
                    raise
                records.append(record);state['completed_dates'].append(day)
                state['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(out/'status.json',state)
                if not all(sha256_file(PROJECT/name)==h for name,h in plan['source_sha256'].items()):
                    raise ValueError('Recheck code/input changed')
                print(f'RECHECKED {day} ({len(records)}/{len(dates)}): {record["grid_support_checks"]} cells, {record["sample_row_comparisons"]} training comparisons',flush=True)
        summary={'state':'complete','signature':plan['signature'],'days':len(records),'full_reference_calendar':plan['full_reference_calendar'],
                 **{k:sum(r[k] for r in records) for k in ['reference_rows','eligible_reference_rows','reserved_reference_rows','grid_support_checks','sample_row_comparisons','distinct_sample_rows_checked','prediction_rows']},
                 'day_manifest_sha256':{r['date']:sha256_file(out/'days'/r['date']/'manifest.json') for r in records},
                 'model_fit_performed':False,'scientific_closure':False,'completed_utc':datetime.now(timezone.utc).isoformat()}
        atomic_json(out/'summary.json',summary);state.update(state='complete',completed_utc=summary['completed_utc']);atomic_json(out/'status.json',state)
    except Exception as exc:
        state.update(state='failed',error=str(exc));atomic_json(out/'status.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--config',type=Path,default=PROJECT/'config/native_target_recheck_v1.json')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--only-dates',nargs='+');a=p.parse_args()
    run(a.config.resolve(),a.out_dir.resolve(),a.workers,a.only_dates)
