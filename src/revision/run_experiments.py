"""Fresh-data development/tuning pilot. Calibration and final-test arrays stay closed.

Run from the project root with ``python -m src.revision.run_experiments --help``.
No historical model, V2 sample, prediction cache, or production array is loaded.
Target rows are uniform samples of retrieval-valid grid cells, not area samples.
Inverse sampling fractions restore each selected date/mask's grid-cell population.
Tuning scores and their descriptive date bootstrap are not final validation.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import netCDF4
import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree
import sklearn
from sklearn.ensemble import RandomForestRegressor

from src.core.provenance import sha256_file
from src.core.spatial_oi import apply_oi_gaussian_grid, great_circle_distance_km
from src.models.model_registry import get_registry, get_rf_parameters


PROJECT = Path(__file__).resolve().parents[2]
PHASE_YEARS = {'development': [2003, 2016], 'tuning': [2017, 2019],
               'calibration': [2020, 2021], 'final_test': [2022, 2025]}
FEATURES = tuple(get_registry()['M6_DirectRF_AllDerived']['features'])
CF_FEATURES = tuple(get_registry()['S1_CoordinateFree']['features'])
RF_EXTRA = [
    {'id': 'rf300_d15_l1', 'n_estimators': 300, 'max_depth': 15, 'min_samples_leaf': 1},
    {'id': 'rf100_dnone_l1', 'n_estimators': 100, 'max_depth': None, 'min_samples_leaf': 1},
    {'id': 'rf100_d15_l5', 'n_estimators': 100, 'max_depth': 15, 'min_samples_leaf': 5},
]
OI_SETTINGS = [
    {'id': 'oi_L40_f40_50', 'L_km': 40., 'taper_start_km': 40., 'taper_end_km': 50.},
    {'id': 'oi_L80_f80_120', 'L_km': 80., 'taper_start_km': 80., 'taper_end_km': 120.},
    {'id': 'oi_L120_f120_200', 'L_km': 120., 'taper_start_km': 120., 'taper_end_km': 200.},
]
EARTH_RADIUS_KM = 6371.0088
TIMING_FIELD = 'maiac_predictor_offset_hours'


def derived_seed(seed, *labels):
    value = '|'.join([str(seed), *(str(label) for label in labels)])
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], 'little')


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate_plan(protocol, manifest):
    """Validate *all* dates before even resolving a daily input filename."""
    if protocol.get('phase_years') != PHASE_YEARS:
        raise ValueError('This stage requires the frozen development/tuning/calibration/final year split')
    if manifest.get('calibration_dates') or manifest.get('final_test_dates'):
        raise ValueError('Calibration and final-test dates are forbidden in this stage')
    development = manifest.get('development_dates', [])
    cases = manifest.get('tuning_cases', [])
    if not development or not cases or len(set(development)) != len(development):
        raise ValueError('Provide unique development_dates and nonempty tuning_cases')

    def check_date(value, phase):
        parsed = datetime.strptime(value, '%Y-%m-%d')
        if parsed.strftime('%Y-%m-%d') != value:
            raise ValueError('Dates must use canonical YYYY-MM-DD')
        first, last = PHASE_YEARS[phase]
        if not first <= parsed.year <= last:
            raise ValueError(f'{value} is not permitted in the {phase} phase')

    for date in development:
        check_date(date, 'development')
    identities = []
    for case in cases:
        target, donor = case['target_date'], case['donor_date']
        check_date(target, 'tuning')
        check_date(donor, 'tuning')
        if target == donor:
            raise ValueError('A donor must differ from its target date')
        identities.append((target, donor))
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate tuning cases are not allowed')
    bounds = protocol['spatial_holdout']
    if not (-90 <= bounds['lat_min'] < bounds['lat_max'] <= 90
            and -180 <= bounds['lon_min'] < bounds['lon_max'] <= 180
            and np.isfinite(bounds.get('buffer_km', 0)) and bounds.get('buffer_km', 0) >= 0):
        raise ValueError('Invalid spatial holdout bounds or buffer')
    return sorted(development), cases


def inside_region(lat, lon, bounds):
    return ((lat >= bounds['lat_min']) & (lat < bounds['lat_max'])
            & (lon >= bounds['lon_min']) & (lon < bounds['lon_max']))


def training_exclusion(lat, lon, bounds):
    """Distance to the lat/lon rectangle's parallel/meridian edges on a sphere.

    Latitude edges are parallels, longitude edges meridian segments. This avoids
    treating one longitude degree as a fixed number of kilometres.
    """
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    lo_lat, hi_lat = bounds['lat_min'], bounds['lat_max']
    lo_lon, hi_lon = bounds['lon_min'], bounds['lon_max']
    clipped_lon = np.clip(lon, lo_lon, hi_lon)
    distance = np.minimum(great_circle_distance_km(lat, lon, lo_lat, clipped_lon),
                          great_circle_distance_km(lat, lon, hi_lat, clipped_lon))
    for edge_lon in [lo_lon, hi_lon]:
        phi = np.deg2rad(lat)
        closest_lat = np.rad2deg(np.arctan2(np.sin(phi), np.cos(phi) * np.cos(np.deg2rad(lon-edge_lon))))
        closest_lat = np.clip(closest_lat, lo_lat, hi_lat)
        distance = np.minimum(distance, great_circle_distance_km(lat, lon, closest_lat, edge_lon))
    return inside_region(lat, lon, bounds) | (distance <= bounds.get('buffer_km', 0.))


@dataclass
class DailyGrid:
    lat: np.ndarray
    lon: np.ndarray
    fields: dict
    identity: dict

    @property
    def shape(self):
        return len(self.lat), len(self.lon)

    def coordinates(self):
        return np.meshgrid(self.lat, self.lon, indexing='ij')

    def feature(self, name):
        if name == 'lat':
            return np.broadcast_to(self.lat[:, None], self.shape)
        if name == 'lon':
            return np.broadcast_to(self.lon[None, :], self.shape)
        return self.fields[name]


def read_daily(daily_dir, date, allowed_dates, *, donor_only=False):
    if date not in allowed_dates:
        raise ValueError(f'Date not authorised for this reader: {date}')
    path = Path(daily_dir) / f'{date}.nc'
    names = ['maiac_aod', 'observation_count'] if donor_only else list(dict.fromkeys(
        [name for name in FEATURES if name not in ['lat', 'lon']]
        + ['maiac_aod', 'legacy_maiac_aod', 'c_obs', 'observation_count']))
    with netCDF4.Dataset(path) as ds:
        lat = np.ma.asarray(ds['lat'][:], dtype=float).filled(np.nan)
        lon = np.ma.asarray(ds['lon'][:], dtype=float).filled(np.nan)
        if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 2 or len(lon) < 2:
            raise ValueError(f'{path}: require nontrivial one-dimensional latitude/longitude axes')
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()
                and (np.diff(lat) > 0).all() and (np.diff(lon) > 0).all()):
            raise ValueError(f'{path}: invalid coordinate axes')
        step = float(np.diff(lat).mean())
        if not (np.allclose(np.diff(lat), step, atol=1e-7)
                and np.allclose(np.diff(lon), step, atol=1e-7)):
            raise ValueError(f'{path}: spherical OI needs a regular grid with equal degree spacing')
        if 'date' in ds.ncattrs() and str(ds.getncattr('date')) != date:
            raise ValueError(f'{path}: date attribute disagrees with manifest')
        if not donor_only and TIMING_FIELD in ds.variables:
            names.append(TIMING_FIELD)
        fields = {}
        for name in names:
            if name not in ds.variables:
                raise ValueError(f'{path}: missing fresh daily field {name}')
            # Integer count variables cannot accept NaN until converted to float.
            values = np.ma.asarray(ds[name][:], dtype=np.float32).filled(np.nan).squeeze()
            if values.shape != (len(lat), len(lon)):
                raise ValueError(f'{path}: unexpected dimensions for {name}')
            fields[name] = values
        attributes = {name: str(ds.getncattr(name)) for name in ds.ncattrs()}
    identity = {'date': date, 'path': str(path.resolve()), 'sha256': sha256_file(path),
                'grid_resolution_deg': step, 'attributes': attributes,
                'timing_offset_status': ('not_read_for_donor' if donor_only else
                                         'available' if TIMING_FIELD in fields else 'not_available')}
    return DailyGrid(lat, lon, fields, identity)


def observed(grid):
    return (np.isfinite(grid.fields['maiac_aod']) & np.isfinite(grid.fields['observation_count'])
            & (grid.fields['observation_count'] > 0))


def finite_features(grid):
    valid = np.ones(grid.shape, dtype=bool)
    for name in FEATURES:
        valid &= np.isfinite(grid.feature(name))
    return valid


def sample_indices(eligible, limit, seed):
    population = np.flatnonzero(eligible)
    if limit < 1:
        raise ValueError('Sample limit must be positive')
    if not len(population):
        return np.array([], dtype=np.int64), 0., 0
    indices = np.sort(np.random.default_rng(seed).choice(population, min(limit, len(population)), replace=False))
    return indices, float(len(population)/len(indices)), len(population)


def assemble_training(daily_dir, dates, bounds, samples_per_day, seed, out):
    parts, identities = [], []
    for date in dates:
        print(f'Training sample: {date}', flush=True)
        grid = read_daily(daily_dir, date, set(dates))
        lat, lon = grid.coordinates()
        excluded = training_exclusion(lat, lon, bounds)
        eligible = observed(grid) & finite_features(grid) & ~excluded
        sample_seed = derived_seed(seed, 'training', date)
        selected, weight, population = sample_indices(eligible, samples_per_day, sample_seed)
        identity = {**grid.identity, 'population_size': population, 'sample_size': len(selected),
                    'sample_weight': weight, 'sampling_seed': sample_seed,
                    'excluded_spatial_cells': int(excluded.sum())}
        identities.append(identity)
        np.savez_compressed(out / 'masks' / f'training_{date}.npz',
                            sampled_flat_indices=selected, excluded_region_and_buffer=excluded,
                            lat=grid.lat, lon=grid.lon)
        if not len(selected):
            continue
        rows = {name: grid.feature(name).ravel()[selected] for name in FEATURES}
        rows.update(date=date, flat_grid_index=selected, sample_weight=weight,
                    maiac_aod=grid.fields['maiac_aod'].ravel()[selected])
        parts.append(pd.DataFrame(rows))
    if not parts:
        raise ValueError('No training observations remain outside the spatial holdout and buffer')
    frame = pd.concat(parts, ignore_index=True)
    frame.to_parquet(out / 'training_samples.parquet', index=False)
    json_write(out / 'training_sampling_manifest.json', identities)
    return frame, identities


def candidate_settings(protocol, candidate_set):
    first = protocol['initial_candidates']
    expected = [(30, 15, 1), (100, 15, 1), (100, None, 5)]
    actual = [(c['n_estimators'], c['max_depth'], c['min_samples_leaf']) for c in first]
    if actual != expected:
        raise ValueError('Fast candidates must match the three preregistered RF recipes')
    return [dict(c) for c in first] + ([dict(c) for c in RF_EXTRA] if candidate_set == 'full' else [])


def fit_models(training, input_identity, candidates, seed, jobs, out, run_identity):
    fitted = {}
    for candidate in candidates:
        parameters = get_rf_parameters(candidate['n_estimators'], candidate['max_depth'],
                                       candidate['min_samples_leaf'], .25, seed, jobs)
        for family, features in [('M6', FEATURES), ('S1', CF_FEATURES)]:
            name = f'{family}__{candidate["id"]}'
            target = training.maiac_aod.to_numpy(dtype=float)
            if family == 'S1':
                target = target - training.cams_aod550.to_numpy(dtype=float)
            start = time.perf_counter()
            forest = RandomForestRegressor(**parameters)
            print(f'Fitting {name}: {len(training)} sampled observations', flush=True)
            forest.fit(training[list(features)].to_numpy(dtype=np.float32), target,
                       sample_weight=training.sample_weight.to_numpy())
            metadata = {
                'model_name': name, 'family': family, 'target': 'maiac_aod' if family == 'M6' else 'residual',
                'target_definition': 'maiac_aod' if family == 'M6' else 'maiac_aod-cams_aod550',
                'rf_parameters': forest.get_params(), 'features': list(features), 'seed': seed,
                'training_dates': sorted(training.date.unique().tolist()), 'training_sample_count': len(training),
                'represented_observed_grid_cells': float(training.sample_weight.sum()),
                'sampling': 'uniform per date, weighted by eligible_population/sample_size; no AOD enrichment',
                'spatial_holdout': run_identity['spatial_holdout'],
                'input_daily_files': input_identity, 'fit_seconds': time.perf_counter()-start,
                'protocol_sha256': run_identity['protocol_sha256'], 'manifest_sha256': run_identity['manifest_sha256'],
                'source_sha256': run_identity['source_sha256'], 'software_versions': run_identity['software_versions'],
                'validation_status': 'Fresh development fit only; selection uses tuning, not final-test evidence',
            }
            bundle = {'model': forest, 'features': list(features), 'metadata': metadata,
                      'type': 'direct' if family == 'M6' else 'residual',
                      'hyperparameters': {**forest.get_params(), 'oi_length_scale_km': 40., 'oi_radius_km': 50.}}
            path = out / 'models' / f'{name}.joblib'
            with path.open('xb') as stream:
                joblib.dump(bundle, stream)
            json_write(path.with_suffix('.json'), {**metadata, 'bundle_sha256': sha256_file(path)})
            fitted[name] = bundle
    return fitted


def nearest_distance(lat, lon, support_lat, support_lon):
    if not len(support_lat):
        return np.full(len(lat), np.inf)
    def vectors(phi, lam):
        phi, lam = np.deg2rad(phi), np.deg2rad(lam)
        return np.column_stack((np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)))
    chord, _ = cKDTree(vectors(support_lat, support_lon)).query(vectors(lat, lon))
    return 2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2, 0, 1))


def mask_partition(target_observed, target_eligible, gap, confidence):
    """The entire mask leaves support, including withheld targets not sampled later."""
    if any(np.shape(x) != np.shape(gap) for x in [target_observed, target_eligible, confidence]):
        raise ValueError('Mask and target grids must match')
    withheld = target_eligible & gap
    retained = target_observed & ~gap & np.isfinite(confidence) & (confidence > 0)
    return withheld, retained


def evaluate_cases(daily_dir, cases, models, bounds, limit, seed, oi_settings, out):
    allowed = {case[key] for case in cases for key in ['target_date', 'donor_date']}
    all_predictions, mask_records = [], []
    for case_number, case in enumerate(cases):
        date, donor_date = case['target_date'], case['donor_date']
        print(f'Tuning case {case_number+1}/{len(cases)}: {date}, donor {donor_date}', flush=True)
        grid = read_daily(daily_dir, date, allowed)
        donor = read_daily(daily_dir, donor_date, allowed, donor_only=True)
        if not (np.array_equal(grid.lat, donor.lat) and np.array_equal(grid.lon, donor.lon)):
            raise ValueError('Donor and target grids differ')
        lat, lon = grid.coordinates()
        eligible = observed(grid) & finite_features(grid)
        support_eligible = observed(grid) & np.isfinite(grid.fields['cams_aod550'])
        center, _, _ = sample_indices(eligible, 1, derived_seed(seed, 'center', date, donor_date))
        if not len(center):
            raise ValueError(f'No retrieval-valid tuning targets on {date}')
        center_lat, center_lon = float(lat.ravel()[center[0]]), float(lon.ravel()[center[0]])
        center_dist = great_circle_distance_km(lat, lon, center_lat, center_lon)
        masks = [('natural', ~observed(donor)), ('circle100km', center_dist <= 100),
                 ('circle200km', center_dist <= 200)]
        for mask_name, gap in masks:
            identity = f'{date}_donor_{donor_date}_{mask_name}'
            withheld, retained = mask_partition(support_eligible, eligible, gap, grid.fields['c_obs'])
            sampling_seed = derived_seed(seed, 'targets', identity)
            selected, weight, population = sample_indices(withheld, limit, sampling_seed)
            record = {'case_id': identity, 'date': date, 'donor_date': donor_date, 'mask_type': mask_name,
                      'mask_population': population, 'sample_count': len(selected), 'sampling_weight': weight,
                      'sampling_seed': sampling_seed, 'retained_support_count': int(retained.sum()),
                      'target_source': grid.identity, 'donor_source': donor.identity,
                      'center_selection': 'uniform over retrieval-valid feature-complete target cells, independent of AOD value',
                      'circle_center_lat': center_lat, 'circle_center_lon': center_lon,
                      'region_holdout_scope': 'RF training excludes region plus buffer; same-day OI may use retained observations inside the region'}
            np.savez_compressed(out / 'masks' / f'{identity}.npz', full_gap=gap,
                                withheld=withheld, retained=retained, sampled_flat_indices=selected,
                                lat=grid.lat, lon=grid.lon)
            if not len(selected):
                record['status'] = 'no_observable_targets_under_mask'
                mask_records.append(record)
                continue
            qlat, qlon = lat.ravel()[selected], lon.ravel()[selected]
            slat, slon = lat[retained], lon[retained]
            cams = grid.fields['cams_aod550'].ravel()[selected].astype(float)
            predictions = pd.DataFrame({
                'date': date, 'donor_date': donor_date, 'case_id': identity, 'mask_type': mask_name,
                'flat_grid_index': selected, 'lat': qlat, 'lon': qlon,
                'region': np.where(inside_region(qlat, qlon, bounds), 'heldout_region', 'other'),
                'maiac_true': grid.fields['maiac_aod'].ravel()[selected], 'sample_weight': weight,
                'mask_population': population, 'distance_km': nearest_distance(qlat, qlon, slat, slon),
                'CAMS': cams,
            })
            offsets = grid.fields.get(TIMING_FIELD)
            predictions[TIMING_FIELD] = (offsets.ravel()[selected] if offsets is not None else np.nan)
            record['timing_offset_status'] = grid.identity['timing_offset_status']
            record['timing_offset_sampled_finite_count'] = int(np.isfinite(predictions[TIMING_FIELD]).sum())
            model_times = {}
            for name, bundle in models.items():
                matrix = np.column_stack([grid.feature(f).ravel()[selected] for f in bundle['features']]).astype(np.float32)
                start = time.perf_counter()
                prediction = bundle['model'].predict(matrix)
                predictions[name] = prediction if bundle['type'] == 'direct' else cams + prediction
                model_times[name] = time.perf_counter()-start
            oi_times = {}
            for setting in oi_settings:
                start = time.perf_counter()
                if len(slat):
                    analysis, confidence = apply_oi_gaussian_grid(
                        qlat, qlon, cams, slat, slon,
                        (grid.fields['maiac_aod']-grid.fields['cams_aod550'])[retained], grid.fields['c_obs'][retained],
                        L_km=setting['L_km'], max_radius_km=setting['taper_end_km'],
                        taper_start_km=setting['taper_start_km'], taper_end_km=setting['taper_end_km'],
                        confidence_scale=.35, truncate=3., grid_resolution_deg=grid.identity['grid_resolution_deg'],
                        chunk_size=128, workers=1, algorithm_version='spherical_gaussian_v2')
                else:
                    analysis, confidence = cams.copy(), np.zeros(len(cams))
                oi_times[setting['id']] = time.perf_counter()-start
                predictions[f'confidence__{setting["id"]}'] = confidence
                for name in models:
                    if name.startswith('S1__'):
                        predictions[f'{name}__{setting["id"]}'] = confidence*analysis + (1-confidence)*predictions[name]
            columns = prediction_columns(predictions)
            if not np.isfinite(predictions[['maiac_true', *columns]]).all().all():
                raise ValueError(f'Nonfinite matched model predictions in {identity}')
            predictions.to_parquet(out / 'predictions' / f'{identity}.parquet', index=False)
            record.update(status='complete', sampled_beyond_100km=int((predictions.distance_km > 100).sum()),
                          rf_prediction_seconds=model_times, oi_seconds=oi_times)
            mask_records.append(record)
            all_predictions.append(predictions)
    json_write(out / 'mask_manifest.json', mask_records)
    if not all_predictions:
        raise ValueError('No evaluation targets in any mask')
    return pd.concat(all_predictions, ignore_index=True)


def prediction_columns(frame):
    return [name for name in frame if name == 'CAMS' or name.startswith(('M6__', 'S1__'))]


def metric_records(frame):
    """Report mask × region with marginal distance, AOD and available timing strata."""
    records = []
    models = prediction_columns(frame)
    distances = [('0-25', 0, 25), ('25-50', 25, 50), ('50-100', 50, 100),
                 ('100-200', 100, 200), ('>=200', 200, np.inf)]
    regimes = [('<=0.2', -np.inf, .2), ('0.2-0.5', .2, .5), ('0.5-0.8', .5, .8),
               ('0.8-1.5', .8, 1.5), ('>1.5', 1.5, np.inf)]
    for scenario in ['all', *sorted(frame.mask_type.unique())]:
        scenario_rows = np.ones(len(frame), bool) if scenario == 'all' else (frame.mask_type == scenario).to_numpy()
        for region in ['all', 'heldout_region', 'other']:
            base = scenario_rows & (True if region == 'all' else (frame.region == region).to_numpy())
            strata = [('overall', 'all', base)]
            for label, lo, hi in distances:
                upper = np.ones(len(frame), bool) if np.isinf(hi) else (frame.distance_km < hi).to_numpy()
                strata.append(('distance_km', label, base & (frame.distance_km >= lo).to_numpy() & upper))
            for label, lo, hi in regimes:
                strata.append(('AOD', label, base & (frame.maiac_true > lo).to_numpy() & (frame.maiac_true <= hi).to_numpy()))
            if TIMING_FIELD in frame:
                offset = frame[TIMING_FIELD].abs().to_numpy()
                strata.extend([
                    ('absolute_timing_offset_hours', '<1', base & np.isfinite(offset) & (offset < 1)),
                    ('absolute_timing_offset_hours', '1-3', base & np.isfinite(offset) & (offset >= 1) & (offset <= 3)),
                    ('absolute_timing_offset_hours', '>3', base & np.isfinite(offset) & (offset > 3)),
                ])
            for axis, label, selected in strata:
                part = frame.loc[selected]
                weights = part.sample_weight.to_numpy(float)
                for model in models:
                    error = part[model].to_numpy(float) - part.maiac_true.to_numpy(float)
                    records.append({
                        'mask_type': scenario, 'region': region, 'stratum_axis': axis, 'stratum': label,
                        'model': model, 'n_sampled_rows': len(part), 'n_dates': part.date.nunique(),
                        'represented_grid_cell_occurrences': float(weights.sum()),
                        'weighted_RMSE': float(np.sqrt(np.average(error**2, weights=weights))) if len(part) else None,
                        'weighted_MAE': float(np.average(np.abs(error), weights=weights)) if len(part) else None,
                        'weighted_bias': float(np.average(error, weights=weights)) if len(part) else None,
                        'negative_prediction_count': int((part[model] < 0).sum()),
                    })
    return records


def weighted_date_bootstrap(truth, predictions, dates, weights, reps, seed):
    """Paired date draws, retaining all repeated masks and inverse-sampling weights."""
    truth, weights = np.asarray(truth, float), np.asarray(weights, float)
    names = list(predictions)
    matrix = np.column_stack([np.asarray(predictions[name], float) for name in names])
    if reps < 2 or truth.ndim != 1 or matrix.shape[0] != len(truth) or weights.shape != truth.shape:
        raise ValueError('Invalid bootstrap dimensions or replicate count')
    if len(dates) != len(truth) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Bootstrap requires matched dates and positive finite sampling weights')
    valid = np.isfinite(truth) & np.isfinite(matrix).all(axis=1)
    keys, groups = np.unique(np.asarray(dates)[valid], return_inverse=True)
    if len(keys) < 2:
        return {'status': 'insufficient_dates', 'n_dates': len(keys), 'n_rows': int(valid.sum()), 'models': names}
    squared = (matrix[valid]-truth[valid, None])**2
    denominator = np.bincount(groups, weights=weights[valid])
    numerator = np.column_stack([np.bincount(groups, weights=weights[valid]*squared[:, i]) for i in range(len(names))])
    point = np.sqrt(numerator.sum(axis=0)/denominator.sum())
    rng = np.random.default_rng(seed)
    samples = np.empty((reps, len(names)))
    for begin in range(0, reps, 128):
        end = min(begin+128, reps)
        draw = rng.integers(len(keys), size=(end-begin, len(keys)))
        samples[begin:end] = np.sqrt(numerator[draw].sum(axis=1)/denominator[draw].sum(axis=1, keepdims=True))
    return {'status': 'descriptive_tuning_only', 'n_dates': len(keys), 'n_rows': int(valid.sum()),
            'models': names, 'point': point, 'samples': samples}


def write_bootstrap(frame, reps, seed, minimum_dates, out):
    names = prediction_columns(frame)
    pairs = [(name, 'CAMS') for name in names if name != 'CAMS']
    pairs += [(name, name.replace('M6__', 'S1__', 1)) for name in names if name.startswith('M6__')]
    pairs += [(name, name.split('__oi_', 1)[0]) for name in names if '__oi_' in name]
    pairs += [(name.split('__oi_', 1)[0].replace('S1__', 'M6__', 1), name)
              for name in names if '__oi_' in name]
    records, summaries = [], []
    for scenario in ['all', *sorted(frame.mask_type.unique())]:
        for region in ['all', 'heldout_region', 'other']:
            selected = (True if scenario == 'all' else frame.mask_type == scenario) & (True if region == 'all' else frame.region == region)
            part = frame if isinstance(selected, bool) else frame.loc[selected]
            draw_seed = derived_seed(seed, 'bootstrap', scenario, region)
            result = weighted_date_bootstrap(part.maiac_true, {n: part[n] for n in names}, part.date,
                                             part.sample_weight, reps, draw_seed)
            common = {'mask_type': scenario, 'region': region, 'n_dates': result['n_dates'],
                      'n_sampled_rows': result['n_rows'], 'seed': draw_seed, 'replicates': reps,
                      'ci_status': result['status'], 'few_dates_caution': result['n_dates'] < minimum_dates,
                      'final_validation': False}
            if 'samples' not in result:
                summaries.append(common)
                continue
            sample, point = result['samples'], result['point']
            np.savez_compressed(out / 'bootstrap' / f'{scenario}_{region}.npz',
                                rmse=sample, models=np.asarray(names), point_rmse=point)
            for i, name in enumerate(names):
                lo, hi = np.quantile(sample[:, i], [.025, .975])
                summaries.append({**common, 'model': name, 'point_RMSE': float(point[i]),
                                  'bootstrap_mean_RMSE': float(sample[:, i].mean()),
                                  'CI_lower': float(lo), 'CI_upper': float(hi)})
            for first, second in pairs:
                i, j = names.index(first), names.index(second)
                difference = sample[:, i]-sample[:, j]
                lo, hi = np.quantile(difference, [.025, .975])
                records.append({**common, 'model_A': first, 'model_B': second,
                                'point_RMSE_difference': float(point[i]-point[j]),
                                'bootstrap_mean_difference': float(difference.mean()),
                                'CI_lower': float(lo), 'CI_upper': float(hi)})
    pd.DataFrame(summaries).to_csv(out / 'date_bootstrap_rmse.csv', index=False)
    pd.DataFrame(records).to_csv(out / 'date_bootstrap_paired.csv', index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daily-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=PROJECT / 'config/revision_protocol.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--candidate-set', choices=['fast', 'full'], default='fast')
    parser.add_argument('--train-samples-per-day', type=int, default=12000)
    parser.add_argument('--test-samples-per-mask', type=int, default=3000)
    parser.add_argument('--n-jobs', type=int, default=8)
    parser.add_argument('--bootstrap-reps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true', help='Validate plan and permitted file presence; no arrays opened or models fitted.')
    args = parser.parse_args(argv)
    if min(args.train_samples_per_day, args.test_samples_per_mask, args.n_jobs) < 1 or args.bootstrap_reps < 2:
        parser.error('Positive sample limits/jobs and at least two bootstrap replicates are required')
    protocol = json.loads(args.protocol.read_text())
    manifest = json.loads(args.manifest.read_text())
    dates, cases = validate_plan(protocol, manifest)
    candidates = candidate_settings(protocol, args.candidate_set)
    allowed = sorted(set(dates) | {case[key] for case in cases for key in ['target_date', 'donor_date']})
    missing = [date for date in allowed if not (args.daily_dir / f'{date}.nc').is_file()]
    if missing:
        raise FileNotFoundError(f'Permitted fresh daily grids are missing: {missing}')
    if args.out_dir.resolve().is_relative_to(args.daily_dir.resolve()):
        raise ValueError('Experiment output must be separate from daily input grids')
    if args.out_dir.exists():
        raise FileExistsError('Experiment outputs are immutable; choose a new out-dir')
    if args.dry_run:
        print(json.dumps({'status': 'plan_valid', 'array_files_opened': 0, 'development_dates': dates,
                          'tuning_cases': cases, 'candidate_ids': [c['id'] for c in candidates]}, indent=2))
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for directory in ['models', 'masks', 'predictions', 'bootstrap']:
        (args.out_dir / directory).mkdir()
    source_paths = [Path(__file__), PROJECT / 'src/core/spatial_oi.py', PROJECT / 'src/models/model_registry.py']
    oi_settings = OI_SETTINGS[:2] if args.candidate_set == 'fast' else OI_SETTINGS
    identity = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'experiment_stage': 'fresh_raw_development_tuning_pilot',
        'protocol_sha256': sha256_file(args.protocol), 'manifest_sha256': sha256_file(args.manifest),
        'source_sha256': {str(path): sha256_file(path) for path in source_paths},
        'software_versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                              'sklearn': sklearn.__version__, 'netCDF4': netCDF4.__version__},
        'spatial_holdout': protocol['spatial_holdout'], 'candidates': candidates, 'oi_settings': oi_settings,
        'seed': args.seed, 'n_jobs': args.n_jobs, 'training_sample_limit': args.train_samples_per_day,
        'test_sample_limit': args.test_samples_per_mask, 'bootstrap_replicates': args.bootstrap_reps,
        'primary_target': 'maiac_aod: strict-QA equal-orbit/native-grid mean freshly rebuilt',
        'primary_estimand': 'inverse-sampling-weighted retrieval-valid grid-cell occurrences per mask, not area-weighted or all-weather AOD',
        'prediction_clipping': 'none; negative counts reported',
        'bootstrap': 'paired calendar-date percentile bootstrap with sampling weights; all masks on each date travel together',
        'timing': protocol.get('predictor_timing', {}),
        'timing_diagnostic': {'optional_field': TIMING_FIELD,
                              'definition': 'equal-pixel mean valid-orbit UTC minus 12; a preliminary offset diagnostic',
                              'absolute_bins_hours': ['<1', '1-3 (inclusive)', '>3'],
                              'missing_policy': 'NaN in predictions; explicit availability per target daily file and mask'},
        'prediction_intervals': 'pending untouched calibration stage; RF/OI dispersion is not calibrated prediction uncertainty',
        'final_test_accessed': False, 'calibration_accessed': False,
        'limitations': ['Pilot tuning statistics do not validate final model superiority.',
                       'Selected years were present in the previous paper; they are held out only from this rebuilt pipeline.',
                       'Transplanted masks test geometry on observed target cells, not all MNAR mechanisms.',
                       'RF spatial holdout excludes region and buffer; same-day OI support inside the heldout region remains allowed.',
                       'Observed-grid sampling weights do not correct unobserved cloud-conditioned AOD distributions.',
                       'Fixed 12 UTC predictors remain temporally mismatched until separate timing experiments.'],
    }
    json_write(args.out_dir / 'run_identity.json', identity)
    json_write(args.out_dir / 'protocol_snapshot.json', protocol)
    json_write(args.out_dir / 'manifest_snapshot.json', manifest)
    try:
        json_write(args.out_dir / 'status.json', {'state': 'sampling_development'})
        training, inputs = assemble_training(args.daily_dir, dates, protocol['spatial_holdout'],
                                             args.train_samples_per_day, args.seed, args.out_dir)
        json_write(args.out_dir / 'status.json', {'state': 'fitting_development'})
        models = fit_models(training, inputs, candidates, args.seed, args.n_jobs, args.out_dir, identity)
        json_write(args.out_dir / 'status.json', {'state': 'evaluating_tuning'})
        predictions = evaluate_cases(args.daily_dir, cases, models, protocol['spatial_holdout'],
                                     args.test_samples_per_mask, args.seed, oi_settings, args.out_dir)
        predictions.to_parquet(args.out_dir / 'all_tuning_predictions.parquet', index=False)
        pd.DataFrame(metric_records(predictions)).to_csv(args.out_dir / 'tuning_metrics.csv', index=False)
        json_write(args.out_dir / 'status.json', {'state': 'date_bootstrap'})
        write_bootstrap(predictions, args.bootstrap_reps, args.seed,
                        protocol.get('evaluation', {}).get('min_dates_for_generalization_claim', 30), args.out_dir)
        final = {'state': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
                 'training_rows': len(training), 'training_dates': training.date.nunique(),
                 'tuning_rows': len(predictions), 'tuning_dates': predictions.date.nunique(),
                 'models_fit': len(models), 'final_test_accessed': False, 'calibration_accessed': False,
                 'interpretation': 'Engineering/development pilot; tuning evidence only; no calibrated prediction intervals'}
        json_write(args.out_dir / 'status.json', final)
        print(json.dumps(final, indent=2))
        return 0
    except Exception as exc:
        json_write(args.out_dir / 'status.json', {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
