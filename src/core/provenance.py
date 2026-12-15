"""Track model and source identity; prevent mixing scientific runs in one folder."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure_run_manifest(directory, identity):
    """Call while holding the production lock. Existing outputs are never relabelled."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'run_identity.json'
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        if recorded['identity'] != identity:
            raise ValueError('Model, OI settings or source identity changed; use a new output directory.')
        return recorded
    historical = next(root.glob('AOD_CF_RF_OI_*.nc'), None) is not None
    if historical:
        raise ValueError('Unversioned NetCDF files exist; their model identity cannot be verified. Use a new output directory.')
    record = {
        'identity': identity,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'existing_outputs': 'none',
        'note': 'All generated NetCDF files must contain this same identity.',
    }
    temporary = manifest.with_suffix('.json.partial')
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    temporary.replace(manifest)
    return record


def verify_netcdf_identity(path, identity):
    """Do not skip a foreign or unversioned file merely because its schema is valid."""
    import netCDF4
    with netCDF4.Dataset(path) as dataset:
        encoded = getattr(dataset, 'run_identity_json', None)
        if encoded is None or json.loads(encoded) != identity:
            raise ValueError(f'{path}: model/source identity differs or is missing; refusing to mix outputs')
