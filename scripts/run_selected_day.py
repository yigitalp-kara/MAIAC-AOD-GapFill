#!/usr/bin/env python3
"""Retrieve and reconstruct one UTC date with the published MAIAC RF–SF model."""

import argparse
from datetime import date
import fcntl
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import joblib
from netCDF4 import Dataset
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from download_subdaily_predictors import safe_error
from run_full_domain_extension_rf_exact import extend_fields
from run_full_production_orbits import assemble, daily_fields, ncwrite, process_tokens
from selected_day_inputs import maiac_inputs, map_inputs, model_inputs, predictor_inputs
from src.revision.build_daily_features import LAT, LON, atomic_json, identity_hash, sha256_file
from src.revision.full_development import check_sources
from src.revision.production_kernel import stencil
from src.revision.subdaily import SubdailyReader

REGISTRY = PROJECT / 'config/selected_day_v1.json'


def load_model(registry, directory, download):
    files = model_inputs(registry, directory, download)
    package = joblib.load(files['selected_residual_rf.joblib'])
    model = package['model']
    model.n_jobs = 1
    meta = package['metadata']
    identity = registry['forest_identity']
    for model_key, registry_key in [('plan_signature', 'source_signature'),
                                    ('minimum_native', 'training_minimum_native'),
                                    ('architecture', 'architecture'),
                                    ('sampling_arm', 'sampling_arm'), ('pool', 'pool')]:
        if meta[model_key] != identity[registry_key]:
            raise ValueError(f'Model identity differs for {model_key}')
    if meta['input_feature_names'] != registry['feature_names']:
        raise ValueError('Model feature order differs')
    intervals = pd.read_parquet(files['prediction_interval_calibration.parquet'])
    daily = intervals[intervals.target_kind.eq('daily_ground')]
    widths = {}
    for level in (90, 95):
        table = daily[daily.nominal_coverage.eq(level / 100)].sort_values(['aod_bin', 'support_bin'])
        widths[level] = table.half_width.to_numpy().reshape(5, 4)
    return model, meta, widths


def reproduce(args, temp, cache):
    registry = json.loads(REGISTRY.read_text())
    day = args.date.isoformat()
    directory = args.model_dir if args.model_dir is not None else args.cache_dir / registry['model_release']
    model, meta, intervals = load_model(registry, directory, args.model_dir is None)
    maiac_dir = args.maiac_dir if args.maiac_dir is not None else cache / 'maiac'
    raw, missing = maiac_inputs(args.date, registry['maiac_tiles'], maiac_dir, args.maiac_dir is None)
    print(f'Preparing nominal geometry from {len(raw)} MAIAC tiles', flush=True)
    frames = assemble(raw)
    if missing:
        print(f'Source-incomplete day. RF daylight-reference estimates for missing primary fields. '
              f'Missing tiles: {", ".join(missing)}', flush=True)
    gribs = {'cams': args.cams_dir, 'era5': args.era5_dir} if args.cams_dir is not None else None
    sources, index = predictor_inputs(args.date, frames, cache / 'predictors', gribs)
    plan = {k: registry[k] for k in ('frozen_model_signature', 'calibration_signature', 'recipe', 'feature_names')}
    plan.update(date=day, integration=False, missing_tiles=missing, maiac=raw,
                predictors=[{k: s[k] for k in ('id', 'recorded_sha256', 'dates', 'hours')} for s in sources])
    plan['signature'] = identity_hash(plan)
    years = {int(d[:4]) for source in sources for d in source['dates']}
    complete = not missing
    empty_ids = np.empty(0, dtype=int)
    output = temp / 'aod550.nc'
    with SubdailyReader(sources, index, allowed_years=years, cache_fields=192) as reader:
        print('Running the published RF and same-platform spatial fusion', flush=True)
        state = dict(p=plan, plan=plan, reader=reader, model=model, meta=meta, st=stencil(LAT, LON))
        arrays, sums, _, _, _, predictions = process_tokens(frames, state, complete, day, empty_ids)
        fields = daily_fields(arrays, sums, complete, intervals)
        ncwrite(output, day, fields, plan, complete, frames, predictions)
        print('Writing the full-domain AOD fields', flush=True)
        extend_fields(output, day, state, empty_ids)
    check_sources(raw)
    manifest = dict(date=day, origin='reconstructed', plan=plan,
                    source_complete=complete, output_sha256=sha256_file(output))
    return output, manifest


def verify(path, day):
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        if ds.date != day or not np.isfinite(ds['aod550_full_domain'][0]).all():
            raise ValueError(f'Invalid full-domain daily product {path}')


def run(args):
    day = args.date.isoformat()
    cache = args.cache_dir.resolve() / day
    out = args.out_dir.resolve()
    target = out / day
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with (cache / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            output = target / 'aod550.nc'
            manifest = json.loads((target / 'manifest.json').read_text())
            if sha256_file(output) != manifest['output_sha256']:
                raise ValueError(f'Output checksum differs for {output}')
            verify(output, day)
            return output

        with TemporaryDirectory(dir=out, prefix=f'.{day}-') as name:
            temp = Path(name)
            archived = args.archive / 'days' / day / 'aod550.nc' if args.archive else None
            if archived is not None and archived.is_file():
                print(f'Reusing the archived product for {day}', flush=True)
                output = temp / 'aod550.nc'
                shutil.copyfile(archived, output)
                checksum = sha256_file(output)
                archive_manifest = archived.with_name('manifest.json')
                if archive_manifest.is_file():
                    expected = json.loads(archive_manifest.read_text())['output_sha256']['aod550.nc']
                    if checksum != expected:
                        raise ValueError(f'Archive checksum differs for {archived}')
                manifest = dict(date=day, origin='archive', output_sha256=checksum)
            else:
                output, manifest = reproduce(args, temp, cache)
            verify(output, day)
            atomic_json(temp / 'manifest.json', manifest)
            # Publish only a complete NetCDF and its manifest as one directory.
            temp.rename(target)
    return target / 'aod550.nc'


def write_preview(output, cache):
    from plot_readme_examples import plot

    png = output.with_name(f'aod-{output.parent.name}.png')
    if not png.is_file():
        coastline, borders = map_inputs(cache / 'natural-earth-v5.1.2')
        with TemporaryDirectory(dir=output.parent, prefix='.plot-') as temporary:
            plot(output, Path(temporary), coastline, borders)
            (Path(temporary) / png.name).replace(png)
    return png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', type=date.fromisoformat, required=True)
    parser.add_argument('--out-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--cache-dir', type=Path, default=Path('data/selected_day_cache'))
    parser.add_argument('--archive', type=Path, help='Reuse a finished NetCDF from this archive when present')
    parser.add_argument('--plot', action='store_true', help='Also export the four-panel AOD and overpass PNG')
    parser.add_argument('--model-dir', type=Path, help='Local copy of the two release assets')
    parser.add_argument('--maiac-dir', type=Path, help='Local directory of original MAIAC HDF tiles')
    parser.add_argument('--cams-dir', type=Path, help='Local CAMS GRIB files, named by UTC date')
    parser.add_argument('--era5-dir', type=Path, help='Local ERA5 GRIB files, named by UTC date')
    args = parser.parse_args()
    if (args.cams_dir is None) != (args.era5_dir is None):
        parser.error('--cams-dir and --era5-dir must be supplied together')
    try:
        output = run(args)
        print(output)
        if args.plot:
            print(write_preview(output, args.cache_dir))
    except Exception as exc:
        # Third-party SDK exceptions may embed a signed data URL or credentials.
        if isinstance(exc, (FileNotFoundError, ValueError)) and exc.__class__.__module__ == 'builtins':
            print(f'Production failed: {exc}', file=sys.stderr)
        else:
            print(f"Production failed: {safe_error(exc)['error_code']} ({type(exc).__name__})",
                  file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
