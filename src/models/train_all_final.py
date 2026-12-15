"""Fit explicit RF bundles; fitting is not validation. Reuse the same bundle in production."""
import argparse
from datetime import datetime, timezone
import json
import os
from uuid import uuid4
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.provenance import sha256_file
from core.production_state import acquire_output_lock
from models.model_registry import get_registry, get_rf_parameters

PROJECT = Path(__file__).resolve().parents[2]


def train_and_bundle_all(data_dir, out_dir, model_names=None, train_years=None,
                         rf_parameters=None, weight_column=None):
    parameters = {**get_rf_parameters(), **(rf_parameters or {})}
    registry = get_registry()
    names = model_names or [name for name, cfg in registry.items() if cfg['type'] != 'baseline']
    if set(names)-set(registry) or 'M0_Baseline' in names:
        raise ValueError(f'Choose registered RF configurations: {names}')
    files = sorted(Path(data_dir).glob('dataset_V2_*.parquet'))
    if not files:
        raise FileNotFoundError(f'No V2 datasets in {data_dir}')
    destination = Path(out_dir)
    # Hold one lock from preflight through fitting and publication.
    with acquire_output_lock(destination):
        paths = {name: destination/f'{name}_Bundle_v2.joblib' for name in names}
        if any(path.exists() or path.with_suffix('.json').exists() for path in paths.values()):
            raise FileExistsError('Existing bundles are immutable; choose another output directory.')
        features = sorted({f for name in names for f in registry[name]['features']})
        columns = list(dict.fromkeys(features + ['year','doy','maiac_aod','residual'] +
                                    ([weight_column] if weight_column else [])))
        parts, input_identity = [], []
        for path in files:
            frame = pd.read_parquet(path, columns=columns)
            if train_years is not None:
                frame = frame[frame.year.isin(train_years)]
            if len(frame):
                parts.append(frame)
                input_identity.append({'path':str(path.resolve()), 'sha256':sha256_file(path)})
        if not parts:
            raise ValueError('No rows in the requested training years')
        data = pd.concat(parts, ignore_index=True)
        data = data[np.isfinite(data[columns]).all(axis=1)].copy()
        if not len(data):
            raise ValueError('No complete finite training rows')
        weights = None if not weight_column else data[weight_column].to_numpy()
        if weights is not None and ((weights < 0).any() or weights.sum() <= 0):
            raise ValueError('Sample weights must be nonnegative with positive total')
        dates = (pd.to_datetime(data.year.astype(int).astype(str), format='%Y') +
                 pd.to_timedelta(data.doy.astype(int)-1,unit='D')).dt.strftime('%Y-%m-%d')
        training_dates = sorted(dates.unique().tolist())
        destination.mkdir(parents=True, exist_ok=True)
        for name in names:
            config = registry[name]
            target = 'maiac_aod' if config['type'] == 'direct' else 'residual'
            forest = RandomForestRegressor(**parameters)
            print(f'Fitting {name}: {len(data)} rows, {len(training_dates)} dates', flush=True)
            forest.fit(data[config['features']], data[target], sample_weight=weights)
            fitted_parameters = forest.get_params()
            metadata = {
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'model_name': name, 'training_pixels':len(data), 'training_dates':training_dates,
                'training_years':sorted(data.year.astype(int).unique().tolist()),
                'training_files':input_identity, 'rf_parameters':fitted_parameters, 'target':target,
                'sample_weight_column':weight_column,
                'selection_status':'Explicit settings, not proof of spatially aware optimization',
                'source_sha256': {'trainer':sha256_file(__file__),
                                  'registry':sha256_file(Path(__file__).with_name('model_registry.py'))},
            }
            bundle = {'model':forest, 'features':config['features'], 'metadata':metadata,
                      'type':config['type'],
                      'hyperparameters': {**config.get('hyperparameters', {}), **fitted_parameters,
                                          'oi_length_scale_km':40.0, 'oi_radius_km':50.0}}
            path = paths[name]
            temporary = path.with_name(f'.{path.name}.{uuid4().hex}.partial')
            try:
                joblib.dump(bundle, temporary)
                # Atomic no-clobber publication also rejects a file created by a
                # writer that does not participate in our directory lock.
                os.link(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            with path.with_suffix('.json').open('x') as stream:
                json.dump({**metadata, 'bundle_sha256': sha256_file(path)}, stream, indent=2)
                stream.write('\n')
        return paths


def main(argv=None, default_models=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=PROJECT/'training_datasets/V2')
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--models',nargs='+',default=default_models or ['M6_DirectRF_AllDerived','S1_CoordinateFree'])
    parser.add_argument('--train-years',type=int,nargs='+',required=True)
    parser.add_argument('--n-estimators',type=int,default=30)
    parser.add_argument('--max-depth',type=int,default=15)
    parser.add_argument('--min-samples-leaf',type=int,default=1)
    parser.add_argument('--max-samples',type=float,default=.25)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--n-jobs',type=int,default=8)
    parser.add_argument('--weight-column',help='Recorded sampling weight column, not an inferred correction')
    args=parser.parse_args(argv)
    parameters=get_rf_parameters(args.n_estimators,args.max_depth,args.min_samples_leaf,
                                 args.max_samples,args.seed,args.n_jobs)
    train_and_bundle_all(args.data_dir,args.out_dir,args.models,args.train_years,parameters,args.weight_column)


if __name__ == '__main__':
    main()
