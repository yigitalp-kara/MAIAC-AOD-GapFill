"""Restart-safe output and status handling for daily AOD production."""

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import netCDF4
import numpy as np


OUTPUT_VARIABLES = {
    'cf_rf_oi_maiac_blending', 'cf_rf_oi', 'aod_oi', 'raw_maiac',
    'raw_cams', 'c_obs', 'c_oi', 'tree_std',
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def acquire_output_lock(output_dir):
    """Keep the returned handle open for the entire run; never unlink the lock."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    handle = (path / '.production.lock').open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f'Another producer already holds the lock in {path}')
    handle.seek(0)
    handle.truncate()
    handle.write(f'{os.getpid()} {utc_now()}\n')
    handle.flush()
    return handle


def validate_output(path, day_str, expected_shape=(800, 2000)):
    """Require the current CF-RF-OI-MAIAC schema and readable edge chunks."""
    path = Path(path)
    if not path.is_file():
        return False, 'missing'
    try:
        with netCDF4.Dataset(path, 'r') as ds:
            sizes = {name: len(dim) for name, dim in ds.dimensions.items()}
            if (sizes.get('time'), sizes.get('lat'), sizes.get('lon')) != (1, *expected_shape):
                return False, f'unexpected dimensions: {sizes}'
            if ds.getncattr('date') != day_str:
                return False, 'date attribute does not match filename'
            time_var = ds.variables['time']
            actual_time = netCDF4.num2date(time_var[0], time_var.units,
                                         calendar=getattr(time_var, 'calendar', 'standard'))
            if actual_time.strftime('%Y-%m-%d') != day_str:
                return False, 'time coordinate does not match filename'
            for name, count in [('lat', expected_shape[0]), ('lon', expected_shape[1])]:
                coords = np.asarray(ds.variables[name][:])
                if coords.shape != (count,) or not np.isfinite(coords).all() or not (np.diff(coords) > 0).all():
                    return False, f'invalid {name} coordinate'
            missing = OUTPUT_VARIABLES.difference(ds.variables)
            if missing:
                return False, f'missing variables: {sorted(missing)}'
            for name in OUTPUT_VARIABLES:
                var = ds.variables[name]
                if var.dimensions != ('time', 'lat', 'lon'):
                    return False, f'invalid dimensions for {name}'
                var[0, :2, :2]
                var[0, -2:, -2:]
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'
    return True, 'ok'


def atomic_write_netcdf(dataset, destination, encoding):
    """Publish only after closing, validating and syncing the temporary file."""
    destination = Path(destination)
    temporary = destination.with_name(f'.{destination.name}.{uuid4().hex}.partial')
    try:
        dataset.to_netcdf(temporary, encoding=encoding)
        ok, reason = validate_output(
            temporary,
            dataset.attrs['date'],
            expected_shape=(dataset.sizes['lat'], dataset.sizes['lon']),
        )
        if not ok:
            raise RuntimeError(f'New output failed validation: {reason}')
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_status(path, **fields):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    fields.update(updated_at=utc_now(), pid=os.getpid())
    temporary.write_text(json.dumps(fields, indent=2) + '\n')
    os.replace(temporary, path)


def quarantine_invalid(path):
    """Preserve an invalid legacy file for inspection before rebuilding it."""
    path = Path(path)
    directory = path.parent / 'invalid_outputs'
    directory.mkdir(exist_ok=True)
    destination = directory / f'{path.name}.{uuid4().hex}.invalid'
    path.rename(destination)
    return destination
