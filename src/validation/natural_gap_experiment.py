"""Transfer real daily MAIAC missingness onto observed targets and compare OI versions.

This diagnoses existing RF backgrounds. It does not refit an independent RF or tune
parameters, and its output must not be reported as a withheld-year experiment.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import netCDF4
import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

from src.core.provenance import sha256_file
from src.core.spatial_oi import apply_oi_gaussian_grid

PROJECT = Path(__file__).resolve().parents[2]
EARTH_RADIUS_KM = 6371.0


def unit_vectors(lat, lon):
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)))


def nearest_support_km(lat, lon, support_lat, support_lon):
    if not len(support_lat):
        return np.full(len(lat), np.inf)
    chord, _ = cKDTree(unit_vectors(support_lat, support_lon)).query(unit_vectors(lat, lon))
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord/2, 0, 1))


def transplanted_masks(target, donor, valid_background):
    """Remove the complete donor missingness shape, not only sampled test cells."""
    target, donor, valid_background = np.asarray(target), np.asarray(donor), np.asarray(valid_background)
    if target.shape != donor.shape or target.shape != valid_background.shape:
        raise ValueError('Target, donor and background grids must match')
    observation = np.isfinite(target) & valid_background.astype(bool)
    transferred_gap = ~np.isfinite(donor)
    withheld = observation & transferred_gap
    retained = observation & ~transferred_gap
    return withheld, retained


def read_grid(path, fields):
    with netCDF4.Dataset(path) as ds:
        lat, lon = np.asarray(ds['lat'][:]), np.asarray(ds['lon'][:])
        values = {}
        for name in fields:
            if name not in ds.variables:
                raise ValueError(f'{path}: required explicit field {name} absent')
            values[name] = np.ma.filled(ds[name][:], np.nan).squeeze().astype(np.float64)
            if values[name].shape != (len(lat), len(lon)):
                raise ValueError(f'{path}: unexpected dimensions for {name}')
        attributes = {name: str(ds.getncattr(name)) for name in
                      ['pipeline_version', 'model_sha256', 'oi_algorithm_version'] if name in ds.ncattrs()}
    return lat, lon, values, attributes


def summarize(predictions):
    output = []
    bins = [('all', 0, np.inf), ('0-25km', 0, 25), ('25-50km', 25, 50),
            ('50-100km', 50, 100), ('100-200km', 100, 200), ('>200km', 200, np.inf)]
    model_columns = ['cams', 'rf_background', 'legacy_grid_v1', 'spherical_gaussian_v2']
    common = np.isfinite(predictions[['maiac_true', *model_columns]]).all(axis=1)
    for name, lo, hi in bins:
        selected = common & (predictions.distance_km >= lo)
        if np.isfinite(hi):
            selected &= predictions.distance_km < hi
        # Infinite distance is a legitimate no-support condition in the final bin.
        part = predictions.loc[selected]
        for model in model_columns:
            error = part[model] - part.maiac_true
            output.append({'distance_bin': name, 'model': model, 'n': len(part),
                           'rmse': float(np.sqrt(np.mean(error**2))) if len(part) else None,
                           'mae': float(np.mean(np.abs(error))) if len(part) else None,
                           'bias': float(np.mean(error)) if len(part) else None})
    return output


def run_pair(target_date, donor_date, archive, out, max_targets, seed):
    implementation = {name: sha256_file(PROJECT/name) for name in
                      ['src/validation/natural_gap_experiment.py', 'src/core/spatial_oi.py']}
    if target_date == donor_date:
        raise ValueError('Donor and target dates must differ')
    target_path = archive/f'AOD_CF_RF_OI_{target_date}.nc'
    donor_path = archive/f'AOD_CF_RF_OI_{donor_date}.nc'
    lat, lon, fields, attrs = read_grid(target_path, ['raw_maiac', 'raw_cams', 'cf_rf_oi', 'c_obs'])
    dlat, dlon, donors, _ = read_grid(donor_path, ['raw_maiac'])
    if not (np.array_equal(lat, dlat) and np.array_equal(lon, dlon)):
        raise ValueError('Donor coordinates do not exactly match target coordinates')
    valid = np.isfinite(fields['raw_cams']) & np.isfinite(fields['cf_rf_oi'])
    withheld, retained = transplanted_masks(fields['raw_maiac'], donors['raw_maiac'], valid)
    # Zero/nonfinite confidence observations cannot serve as OI support.
    retained &= np.isfinite(fields['c_obs']) & (fields['c_obs'] > 0)
    all_targets = np.flatnonzero(withheld)
    if not len(all_targets):
        raise ValueError(f'No observable withheld targets for {target_date}/{donor_date}')
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(all_targets, size=min(max_targets, len(all_targets)), replace=False))
    full_lat, full_lon = np.meshgrid(lat, lon, indexing='ij')
    qlat, qlon = full_lat.ravel()[chosen], full_lon.ravel()[chosen]
    slat, slon = full_lat[retained], full_lon[retained]
    cams, background = fields['raw_cams'].ravel()[chosen], fields['cf_rf_oi'].ravel()[chosen]
    result = pd.DataFrame({'date': target_date, 'donor_date': donor_date, 'flat_grid_index': chosen,
                           'lat': qlat, 'lon': qlon, 'maiac_true': fields['raw_maiac'].ravel()[chosen],
                           'cams': cams, 'rf_background': np.maximum(background, 0),
                           'distance_km': nearest_support_km(qlat, qlon, slat, slon)})
    elapsed = {}
    for version in ['legacy_grid_v1', 'spherical_gaussian_v2']:
        start = time.perf_counter()
        if len(slat):
            analysis, confidence = apply_oi_gaussian_grid(
                qlat, qlon, cams, slat, slon,
                (fields['raw_maiac']-fields['raw_cams'])[retained], fields['c_obs'][retained],
                L_km=40.0, max_radius_km=50.0, algorithm_version=version,
            )
        else:
            analysis, confidence = cams.copy(), np.zeros_like(cams)
        result[version] = np.maximum(confidence*analysis + (1-confidence)*background, 0)
        result[f'confidence_{version}'] = confidence
        elapsed[version] = time.perf_counter()-start
    stem = f'{target_date}_donor_{donor_date}'
    # Saving the complete masks and selected indices makes the experiment replayable.
    np.savez_compressed(out/f'{stem}_masks.npz', withheld=withheld, retained=retained,
                        sampled_flat_indices=chosen, lat=lat, lon=lon)
    result.to_parquet(out/f'{stem}_predictions.parquet', index=False)
    pd.DataFrame(summarize(result)).to_csv(out/f'{stem}_metrics.csv', index=False)
    info = {'target_date': target_date, 'donor_date': donor_date, 'seed': seed,
            'n_withheld_grid_cells': len(all_targets), 'n_sampled_targets': len(chosen),
            'n_retained_support': int(retained.sum()), 'n_sampled_beyond_100km': int((result.distance_km>100).sum()),
            'sampling': 'Uniform without replacement from observable targets; all retained daily grid cells support OI',
            'estimand': 'Unweighted grid-cell error under uniform target sampling; not area-weighted',
            'implementation_sha256': implementation,
            'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'target_on_historical_modelling_calendar': pd.Timestamp(target_date).day in [5,12,19,26],
            'rf_refitted': False, 'validation_status': 'diagnostic_only_not_independent_year_or_region_validation',
            'target_metadata': attrs, 'source_sha256': {str(target_path): sha256_file(target_path),
                                                       str(donor_path): sha256_file(donor_path)},
            'oi_seconds': elapsed, 'L_km': 40, 'taper_start_km': 40, 'taper_end_km': 50,
            'confidence_scale': .35, 'parameters_tuned_on_this_experiment': False,
            'limitations': ['Existing RF background is reused; past model selection is not undone.',
                           'Transferred missingness geometry does not reproduce all MNAR mechanisms.',
                           'This experiment targets MAIAC; it is not independent AERONET validation.',
                           'Spatial fusion density definition differs between versions and needs sensitivity analysis.']}
    (out/f'{stem}_metadata.json').write_text(json.dumps(info, indent=2)+'\n')
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-date', required=True)
    parser.add_argument('--donor-date', required=True)
    parser.add_argument('--archive', type=Path, default=PROJECT/'results/production_2003_2025')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--max-targets', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.max_targets < 1:
        parser.error('--max-targets must be positive')
    for date in [args.target_date, args.donor_date]:
        datetime.strptime(date, '%Y-%m-%d')
    # Avoid overwriting an earlier experimental result or the production archive.
    args.out_dir.mkdir(parents=True, exist_ok=False)
    info = run_pair(args.target_date, args.donor_date, args.archive, args.out_dir, args.max_targets, args.seed)
    info['generated_utc'] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
