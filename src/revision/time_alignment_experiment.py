"""Development E01/E02 diagnostics with geometry-defined orbit clocks.

Only geometry-aligned CAMS/ERA5 predictors are evaluated. CAMS and native/grid
MAIAC are assessed against AERONET at nominal overpasses. The user excluded a
fixed-noon comparison from the manuscript; no such branch is computed here.
No RF is selected; daily aggregation remains a separate decision.
"""
from __future__ import annotations

import argparse
from dataclasses import replace, asdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import native_collocation as nc
from .build_daily_features import atomic_json, file_identity, identity_hash
from .geometry_clock import extract_geometry, clocks_for_site
from .subdaily import SubdailyReader, load_sources, digest, stat_identity

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT/'results/rebuild_2026_12_05/overpass_development_v2'
EMPTY_PIXELS = ['pixel_id', 'aod', 'legacy_confidence', 'distance_km', 'grid_i', 'grid_j']


def validate_dates(design, protocol):
    lo, hi = protocol['phase_years']['development']
    dates = design['dates']
    if not dates or len(dates) != len(set(dates)):
        raise ValueError('Nonempty unique development dates required')
    for day in dates:
        if not lo <= datetime.strptime(day, '%Y-%m-%d').year <= hi:
            raise ValueError(f'Non-development date forbidden: {day}')
    if design['purpose'] != 'development_e01_e02_diagnostics':
        raise ValueError('Unexpected design purpose')
    if design.get('predictor_mode') != 'overpass_only':
        raise ValueError('This runner requires the overpass_only design; the v1 comparison is superseded')
    return sorted(dates), set(range(lo, hi+1))


def select_sites(observations, day, protocol, settings):
    frame = observations[observations.datetime_utc.dt.strftime('%Y-%m-%d') == day]
    sites = frame.groupby('AERONET_Site').agg(lat=('station_lat', 'first'), lon=('station_lon', 'first'))
    sites = sites[sites.lat.between(10, 50, inclusive='left') & sites.lon.between(-30, 70, inclusive='left')]
    holdout = protocol['spatial_holdout']
    dlat = (holdout['buffer_km']+settings.radius_km)/110
    dlon = (holdout['buffer_km']+settings.radius_km)/(110*np.cos(np.deg2rad(max(abs(holdout['lat_min']), abs(holdout['lat_max']))+dlat)))
    held = sites.lat.between(holdout['lat_min']-dlat, holdout['lat_max']+dlat) & sites.lon.between(holdout['lon_min']-dlon, holdout['lon_max']+dlon)
    excluded = sites.index[held].tolist()
    sites = sites[~held]
    return [{'name': name, 'lat': row.lat, 'lon': row.lon,
             'crop_bounds': nc.station_crop_bounds(row.lat, row.lon, settings.radius_km, settings.grid_degrees)}
            for name, row in sites.iterrows()], excluded


def raw_files(day):
    dt = pd.Timestamp(day)
    primary = nc.RAW_ROOT/'MAIAC'/str(dt.year)
    recovery = PROJECT/'data/raw_recovery/MAIAC'/str(dt.year)
    files = sorted(primary.glob(f'MCD19A2.A{dt.strftime("%Y%j")}.*.hdf'))
    tile_ids = [p.name.split('.')[2] for p in files]
    if len(set(tile_ids)) != len(files):
        raise ValueError('Ambiguous primary tile versions')
    present = set(tile_ids)
    for path in sorted(recovery.glob(f'MCD19A2.A{dt.strftime("%Y%j")}.*.hdf')):
        if path.name.split('.')[2] not in present:
            files.append(path)
            present.add(path.name.split('.')[2])
    if not files:
        raise FileNotFoundError(f'No raw MAIAC for {day}')
    return files


def collect_day(day, observations, protocol, design):
    settings = nc.Settings(radius_km=max(design['radii_km']), window_minutes=design['window_minutes'],
                           max_sites=0, max_seconds=3600., min_native_pixels=design['minimum_native_pixels'],
                           min_aeronet_observations=design['minimum_aeronet_observations'],
                           merge_minutes=design['merge_minutes'])
    sites, excluded = select_sites(observations, day, protocol, settings)
    all_geometry, all_pixels, identities = [], [], []
    for path in raw_files(day):
        before = stat_identity(path)
        geometry = extract_geometry(path, sites, settings.radius_km)
        all_geometry.extend(geometry)
        if geometry:
            pixels, _, _ = nc.extract_tile(path, sites, settings, time.monotonic()+3600)
            all_pixels.extend(pixels)
        identity = file_identity(path)
        if any(before[k] != identity['size' if k == 'bytes' else k] for k in before):
            raise ValueError('Raw HDF changed while read')
        identities.append(identity)
    rows = []
    for site in sites:
        reference = observations[observations.AERONET_Site == site['name']]
        for group in clocks_for_site(all_geometry, site['name'], settings.merge_minutes):
            timestamps = sorted({p['time'] for p in group})
            center = pd.Timestamp(int(np.median([t.value for t in timestamps])), tz='UTC')
            allowed = {(p['path'], p['token']) for p in group}
            pieces = [p['pixels'] for p in all_pixels if p['site'] == site['name'] and (p['path'], p['token']) in allowed]
            pixels = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=EMPTY_PIXELS)
            ref = nc.window_reference(reference, center, settings.window_minutes, settings.min_aeronet_observations)
            row = {'date': day, 'AERONET_Site': site['name'], 'station_lat': site['lat'], 'station_lon': site['lon'],
                   'platform': group[0]['platform'], 'overpass_utc': center.isoformat(),
                   'first_tile_timestamp_utc': timestamps[0].isoformat(), 'last_tile_timestamp_utc': timestamps[-1].isoformat(),
                   'geometry_pixels_5km': sum(p['geometry_pixels_5km'] for p in group),
                   'station_geometry_covered': any(p['station_geometry_covered'] for p in group),
                   'orbit_tokens': '|'.join(sorted({p['token'] for p in group})),
                   'overpass_hour_utc': (center-center.normalize()).total_seconds()/3600,
                   'overpass_local_mean_solar_hour': ((center-center.normalize()).total_seconds()/3600+site['lon']/15) % 24,
                   'clock_uses_aod_or_qa': False, **ref}
            for radius in design['radii_km']:
                if len(pixels):
                    values = nc.overpass_values(pixels, site['lat'], site['lon'], replace(settings, radius_km=radius))
                else:
                    values = {k: (0 if k.endswith(('pixels', 'cells')) else np.nan) for k in
                              ['native_pixels', 'native_aod550', 'native_aod_std', 'single_cell_pixels',
                               'single_cell_equal_aod550', 'grid_neighbourhood_cells', 'grid_neighbourhood_equal_aod550',
                               'single_cell_legacy_weighted_aod550', 'single_cell_legacy_weighted_pixels']}
                row.update({f'{k}_r{radius:g}': v for k, v in values.items()})
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame, {'date': day, 'sources': identities, 'settings': asdict(settings),
                   'selected_sites': [s['name'] for s in sites], 'excluded_holdout_sites': excluded,
                   'geometry_clock_rows': len(frame), 'sites_without_geometry_clock': sorted(
                       set(s['name'] for s in sites)-set(frame.AERONET_Site if len(frame) else []))}


def add_predictors(frame, reader):
    if frame.empty:
        return frame, {}
    frame = frame.copy()
    evidence = {}
    for stamp, indices in frame.overpass_utc.groupby(frame.overpass_utc).groups.items():
        block = frame.loc[indices]
        raw, provenance = reader.raw_features(stamp, block.station_lat.to_numpy(), block.station_lon.to_numpy())
        evidence[f'aligned:{stamp}'] = provenance
        for dataset, variables in raw.items():
            for name, values in variables.items():
                frame.loc[indices, f'aligned_{dataset}_{name}'] = values
    return frame, evidence


def point_metrics(truth, prediction):
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    error = prediction-truth
    denominator = np.sum((truth-truth.mean())**2)
    return {'n': len(error), 'rmse': float(np.sqrt(np.mean(error**2))),
            'mae': float(np.mean(np.abs(error))), 'bias': float(np.mean(error)),
            'pearson_r': float(np.corrcoef(truth, prediction)[0, 1]) if len(truth) > 1 and np.std(truth) > 0 and np.std(prediction) > 0 else np.nan,
            'r2': float(1-np.sum(error**2)/denominator) if denominator > 0 else np.nan}


def paired_metrics(frame, design):
    if frame.empty:
        return pd.DataFrame()
    f = frame.copy()
    f['year'] = f.date.str[:4]
    f['longitude_bin'] = pd.cut(f.station_lon, [-30, 0, 35, 70], labels=['-30:0', '0:35', '35:70'], right=False)
    f['aod_regime'] = pd.cut(f.aeronet_aod550, [-np.inf, .2, .8, 1.5, np.inf], labels=['<=0.2', '0.2:0.8', '0.8:1.5', '>1.5'])
    f['native_availability'] = np.where(np.isfinite(f.native_aod550_r25), 'available_25km', 'insufficient_25km')
    comparisons = [('cams_overpass', ['aligned_cams_aod550'])]
    for radius in design['radii_km']:
        comparisons.append((f'native_grid_r{radius:g}', [f'native_aod550_r{radius:g}', f'single_cell_equal_aod550_r{radius:g}',
                                                       f'grid_neighbourhood_equal_aod550_r{radius:g}', f'single_cell_legacy_weighted_aod550_r{radius:g}']))
    rows = []
    strata = [('overall', 'all', f)]
    for column in ['year', 'platform', 'longitude_bin', 'aod_regime', 'native_availability']:
        strata.extend((column, str(key), group) for key, group in f.groupby(column, observed=True))
    for stratum, label, block in strata:
        for comparison, columns in comparisons:
            common = block[np.isfinite(block[['aeronet_aod550', *columns]].astype(float)).all(axis=1)]
            for column in columns:
                available = block[np.isfinite(block[['aeronet_aod550', column]].astype(float)).all(axis=1)]
                for sample_name, sample in [('common', common), ('method_available', available)]:
                    n_reference = int(np.isfinite(block.aeronet_aod550).sum())
                    record = {'comparison': comparison, 'stratum': stratum, 'group': label, 'method': column,
                              'sample_definition': sample_name, 'dates': sample.date.nunique(),
                              'stations': sample.AERONET_Site.nunique(), 'total_geometry_rows': len(block),
                              'excluded_reference_rows': len(block)-n_reference,
                              'excluded_estimator_rows': n_reference-len(sample),
                              'common_sample_required': sample_name == 'common'}
                    record.update(point_metrics(sample.aeronet_aod550, sample[column]) if len(sample) else
                                  {'n': 0, 'rmse': np.nan, 'mae': np.nan, 'bias': np.nan, 'pearson_r': np.nan, 'r2': np.nan})
                    rows.append(record)
    return pd.DataFrame(rows)


def date_bootstrap(frame, reps, seed):
    columns = ['aeronet_aod550', 'aligned_cams_aod550']
    f = frame[np.isfinite(frame[columns].astype(float)).all(axis=1)].copy()
    if not len(f):
        return {'status': 'no_reference_pairs'}
    f['aligned_sse'] = (f.aligned_cams_aod550-f.aeronet_aod550)**2
    by_date = f.groupby('date').agg(n=('aeronet_aod550', 'size'), aligned=('aligned_sse', 'sum'))
    if len(by_date) < 30:
        return {'status': 'fewer_than_30_development_dates', 'dates': len(by_date), 'n': len(f)}
    rng, values = np.random.default_rng(seed), []
    for _ in range(reps):
        sample = by_date.iloc[rng.integers(0, len(by_date), size=len(by_date))].sum()
        values.append(float(np.sqrt(sample.aligned/sample.n)))
    return {'status': 'development_diagnostic_only', 'cluster_unit': 'date', 'repetitions': reps,
            'dates': len(by_date), 'n': len(f), 'statistic': 'Overpass-aligned CAMS RMSE against AERONET',
            'estimate': float(np.sqrt(f.aligned_sse.mean())),
            'percentile_95_interval': np.percentile(values, [2.5, 97.5]).tolist(),
            'limitations': 'Development dates; spatial and multiday dependence remains, not independent final validation.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/time_alignment_development_v2.json')
    parser.add_argument('--protocol', type=Path, default=PROJECT/'config/revision_protocol.json')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--index-dir', type=Path, default=PROJECT/'data/subdaily_predictors/header_index_v1')
    parser.add_argument('--only-dates', nargs='+', help='Recorded subset for smoke tests; use a distinct output root')
    args = parser.parse_args(argv)
    protocol, design = json.loads(args.protocol.read_text()), json.loads(args.design.read_text())
    dates, years = validate_dates(design, protocol)
    if args.only_dates:
        if not set(args.only_dates) <= set(dates):
            raise ValueError('Smoke dates must already be in the frozen development design')
        dates = sorted(set(args.only_dates))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/'days').mkdir(exist_ok=True)
    code_paths = [Path(__file__), PROJECT/'src/revision/subdaily.py', PROJECT/'src/revision/geometry_clock.py',
                  PROJECT/'src/revision/native_collocation.py', PROJECT/'src/revision/build_daily_features.py']
    original_noon = json.loads((PROJECT/'results/rebuild_2026_11_30/feature_build_manifest.json').read_text())['identity']['ERA5']
    current_noon = stat_identity(original_noon['path'])
    if current_noon['bytes'] != original_noon['size'] or current_noon['mtime_ns'] != original_noon['mtime_ns']:
        raise ValueError('Original ERA5 archive changed since the recorded baseline identity')
    inputs = {'protocol_sha256': digest(args.protocol), 'design_sha256': digest(args.design),
              'reused_noon_source': original_noon,
              'acquisition_manifest_sha256': digest(PROJECT/'config/subdaily_download_plan_by_utc_v1.json'),
              'acquisition_evidence_sha256': digest(PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json'),
              'source_sha256': {str(p.relative_to(PROJECT)): digest(p) for p in code_paths}, 'dates': dates}
    signature = identity_hash(inputs)
    state = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(), 'signature': signature,
             **inputs, 'completed_dates': [], 'total_dates': len(dates), 'final_test_values_opened': False,
             'purpose': design['purpose'], 'model_selection_performed': False}
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = args.out_dir/'status.json'
        if status_path.exists() and json.loads(status_path.read_text())['signature'] != signature:
            raise ValueError('Output belongs to different code/design; use a new output root')
        atomic_json(status_path, state)
        try:
            sources = load_sources(PROJECT/'config/subdaily_download_plan_by_utc_v1.json',
                PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
            frames, aeronet_identities = [], {}
            with SubdailyReader(sources, args.index_dir, allowed_years=years, cache_fields=384) as reader:
                for day in dates:
                    if any(digest(p) != inputs['source_sha256'][str(p.relative_to(PROJECT))] for p in code_paths):
                        raise ValueError('Code changed during run')
                    if digest(args.design) != inputs['design_sha256'] or digest(args.protocol) != inputs['protocol_sha256']:
                        raise ValueError('Design or protocol changed during run')
                    state.update(current_date=day, updated_utc=datetime.now(timezone.utc).isoformat())
                    atomic_json(status_path, state)
                    parquet, metadata = args.out_dir/'days'/f'{day}.parquet', args.out_dir/'days'/f'{day}.json'
                    if metadata.exists() and parquet.exists():
                        record = json.loads(metadata.read_text())
                        if record['signature'] != signature or record['parquet_sha256'] != digest(parquet):
                            raise ValueError('Stale/inconsistent day output')
                        for source in record['sources']+record['aeronet']['source_identities']:
                            current = stat_identity(source['path'])
                            if current['bytes'] != source['size'] or current['mtime_ns'] != source['mtime_ns']:
                                raise ValueError('Raw source changed since day publication')
                        frame = pd.read_parquet(parquet)
                    else:
                        observations, aeron = nc.load_aeronet([day], nc.RAW_ROOT/'AERONET_V3_L2', years)
                        for source in aeron['files']:
                            path = source['path']
                            if path not in aeronet_identities:
                                aeronet_identities[path] = file_identity(path)
                            current = stat_identity(path)
                            expected = aeronet_identities[path]
                            if current['bytes'] != expected['size'] or current['mtime_ns'] != expected['mtime_ns']:
                                raise ValueError('AERONET source changed during run')
                        aeron['source_identities'] = [aeronet_identities[s['path']] for s in aeron['files']]
                        frame, record = collect_day(day, observations, protocol, design)
                        frame, predictor_sources = add_predictors(frame, reader)
                        record.update(signature=signature, aeronet=aeron, predictors=predictor_sources)
                        temporary = parquet.with_suffix('.parquet.partial')
                        frame.to_parquet(temporary, index=False)
                        temporary.replace(parquet)
                        record['parquet_sha256'] = digest(parquet)
                        atomic_json(metadata, record)
                    frames.append(frame)
                    state['completed_dates'].append(day)
                    state.update(current_day_rows=len(frame), updated_utc=datetime.now(timezone.utc).isoformat())
                    atomic_json(status_path, state)
                    print(f"Completed {day}: {len(frame)} geometry-defined station/overpasses ({len(frames)}/{len(dates)} days)", flush=True)
            combined = pd.concat(frames, ignore_index=True)
            combined.to_parquet(args.out_dir/'station_overpasses.parquet', index=False)
            metrics = paired_metrics(combined, design)
            metrics.to_csv(args.out_dir/'paired_metrics.csv', index=False)
            bootstrap = date_bootstrap(combined, design['bootstrap_repetitions'], design['seed']) if len(combined) else {'status': 'empty'}
            atomic_json(args.out_dir/'date_bootstrap.json', bootstrap)
            state.update(state='complete', current_date=None, station_overpasses=len(combined),
                         reference_pairs=int(np.isfinite(combined.aeronet_aod550).sum()) if len(combined) else 0,
                         completed_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(args.out_dir/'manifest.json', {**state, 'design': design, 'grib_sources': sources,
                'limitations': ['Development diagnostics; no final performance or model-selection conclusion.',
                    'Nominal tile timestamps and 5 km geometry do not supply exact 1 km scan times.',
                    'Both common and method-available metrics and exclusion counts are reported; only common rows support paired estimator comparisons.',
                    'CAMS timing metrics include all usable AERONET geometry clocks, even absent MAIAC retrievals.',
                    'ERA5 temporal changes are predictor diagnostics, not a measured RF accuracy improvement.',
                    'Daily target aggregation, weighting ablations and full-domain clock coverage remain open.']})
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            state['updated_utc'] = datetime.now(timezone.utc).isoformat()
            atomic_json(status_path, state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
