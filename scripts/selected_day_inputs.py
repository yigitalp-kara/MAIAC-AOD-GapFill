"""Materialize and validate the inputs for one day of the released RF–SF model."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

import requests

from download_subdaily_predictors import (
    CDSBackend, DownloadFailure, job_hash, quiet_sdk, run_job, safe_error, validate_grib,
)
from inventory_orbit_times import DOMAIN, FILE_RE
from plan_subdaily_downloads import make_job
from src.revision.build_daily_features import sha256_file
from src.revision.native_collocation import parse_orbit_timestamps
from src.revision.subdaily import build_index, stat_identity, temporal_support, valid_index

RELEASES = 'https://github.com/yigitalp-kara/MAIAC-AOD-GapFill/releases/download'
NATURAL_EARTH = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2'
MAP_FILES = (
    ('50m_physical/ne_50m_coastline.shp',
     '797d675af9613f80b51ab6049fa32e589974d7a97c6497ca56772965f179ed26'),
    ('50m_cultural/ne_50m_admin_0_boundary_lines_land.shp',
     '16950c1695e39b2721f0c19ecd3b4be6a13565c6c8cbe61b2b834694984a9c40'),
)


def receive(url, path, expected_sha):
    """Publish only a complete asset with the registered checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        digest = hashlib.sha256()
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha:
                raise ValueError(f'Asset checksum differs for {path.name}')
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def model_inputs(registry, directory, download):
    files = {}
    for name, digest in registry['files'].items():
        path = directory / name
        if not path.exists() and download:
            print(f'Downloading model asset {name}', flush=True)
            receive(f"{RELEASES}/{registry['model_release']}/{name}", path, digest)
        if not path.is_file():
            raise FileNotFoundError(f'Missing model asset {path}')
        if sha256_file(path) != digest:
            raise ValueError(f'Model asset checksum differs for {path}')
        files[name] = path
    return files


def map_inputs(directory):
    paths = []
    for relative, digest in MAP_FILES:
        path = directory / Path(relative).name
        if not path.is_file():
            receive(f'{NATURAL_EARTH}/{relative}', path, digest)
        elif sha256_file(path) != digest:
            raise ValueError(f'Map asset checksum differs for {path}')
        paths.append(path)
    return paths


def tile_candidates(names, day, expected_tiles):
    """Select the latest Collection 6.1 processing per study tile."""
    selected = {}
    for name in names:
        match = FILE_RE.fullmatch(name)
        if match and match[1] == day.strftime('%Y%j') and match[2] in expected_tiles:
            tile = match[2]
            if tile not in selected or name > selected[tile]:
                selected[tile] = name
    return selected


def maiac_inputs(day, expected_tiles, directory, download):
    if download:
        import earthaccess

        directory.mkdir(parents=True, exist_ok=True)
        south, north, west, east = DOMAIN
        print('Finding MAIAC Collection 6.1 tiles', flush=True)
        try:
            granules = earthaccess.search_data(
                short_name='MCD19A2', version='061', provider='LPCLOUD',
                temporal=(f'{day}T00:00:00Z', f'{day}T23:59:59Z'),
                bounding_box=(west, south, east, north), count=-1,
            )
            by_name = {
                Path(urlparse(url).path).name: granule
                for granule in granules
                for url in granule.data_links(access='external')
                if FILE_RE.fullmatch(Path(urlparse(url).path).name)
            }
        except Exception as exc:
            raise DownloadFailure(f"earthdata_search_{safe_error(exc)['error_code']}") from None
        selected = tile_candidates(by_name, day, expected_tiles)
        if not selected:
            raise ValueError(f'Earthdata found no study tiles for {day}')
        pending = [by_name[name] for name in selected.values() if not (directory / name).is_file()]
        if pending:
            print(f'Downloading {len(pending)} MAIAC tiles', flush=True)
            try:
                earthaccess.login(persist=False)
                with quiet_sdk():
                    earthaccess.download(pending, directory, threads=4)
            except Exception as exc:
                raise DownloadFailure(f"earthdata_download_{safe_error(exc)['error_code']}") from None
        for name in selected.values():
            if not (directory / name).is_file():
                raise FileNotFoundError(f'Earthdata did not finish downloading {name}')
    else:
        selected = tile_candidates((p.name for p in directory.glob('*.hdf')), day, expected_tiles)
        if not selected:
            raise FileNotFoundError(f'No study MAIAC tiles for {day} in {directory}')

    raw = []
    for tile, name in sorted(selected.items(), key=lambda item: item[1]):
        path = (directory / name).resolve()
        with path.open('rb') as stream:
            if stream.read(4) != b'\x0e\x03\x13\x01':
                raise ValueError(f'Invalid HDF4 tile {path}; retrieve a complete file')
        stat = path.stat()
        raw.append(dict(path=str(path), tile=tile, size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return raw, sorted(set(expected_tiles) - set(selected))


def predictor_jobs(day, tokens):
    """Get the valid-time brackets for the orbit tokens and reference clocks."""
    # Match the production reference-clock ceiling in the by-UTC archive.
    last_era5_reference = 18 if day.year >= 2024 else 17
    requests_by_day = {
        'cams': {day: set(range(3, 19, 3))},
        'era5': {day: set(range(3, last_era5_reference + 1))},
    }
    for token in tokens:
        stamp, _, _ = parse_orbit_timestamps(token, 1)[0]
        for dataset, step in (('cams', 3), ('era5', 1)):
            for valid, _ in temporal_support(stamp, step):
                requests_by_day[dataset].setdefault(valid.date(), set()).add(valid.hour)
    jobs = []
    for dataset, days in requests_by_day.items():
        for valid, hours in sorted(days.items()):
            job = make_job(dataset, [valid.isoformat()], 'daily', valid.isoformat())
            times = [f'{h:02d}:00' for h in sorted(hours)]
            job['request']['time'] = job['expected_hours'] = times
            # The same valid day can be requested with different support hours.
            job['id'] += '_' + job_hash(job)[:12]
            job['target_relative'] = f"{dataset}/{job['id']}.grib"
            jobs.append(job)
    return jobs


def predictor_inputs(day, tokens, directory, local_files):
    index_dir = directory / 'indices'
    sources = []
    for job in predictor_jobs(day, tokens):
        dataset = job['dataset']
        print(f"Preparing {dataset.upper()} {job['expected_dates'][0]} "
              f"({', '.join(job['expected_hours'])} UTC)", flush=True)
        if local_files:
            root = local_files[dataset]
            path = root / f"{job['expected_dates'][0]}.grib"
            validation = validate_grib(path, job)
            fingerprint = sha256_file(path)
        else:
            path = directory / job['target_relative']
            status = run_job(job, directory, CDSBackend, poll_seconds=10)
            validation, fingerprint = status['validation'], status['sha256']
        source = dict(id=job['id'], dataset=dataset, **stat_identity(path),
                      recorded_sha256=fingerprint, expected_count=validation['message_count'],
                      dates=job['expected_dates'], hours=job['expected_hours'],
                      params=job['expected_param_ids'], grid=job['expected_grid'],
                      allow_identical_duplicates=False)
        if not valid_index(source, index_dir):
            build_index(source, index_dir)
        sources.append(source)
    return sources, index_dir
