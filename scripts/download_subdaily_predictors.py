"""Download only manifest-listed subdaily predictors, with restart-safe requests.

Example: python scripts/download_subdaily_predictors.py --manifest jobs.json
         --dataset cams --output-root results/subdaily

Existing published files require matching job identity and SHA256. A submitted
remote request is reattached after restart; an ambiguous submission is never
automatically repeated. Download URLs, tokens and raw service errors are not
logged. This program does not change or consume the 12 UTC pilot products.
"""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import date, datetime, timezone
import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

import requests


SERVICES = {
    'cams': ('https://ads.atmosphere.copernicus.eu/api', 'cams-global-reanalysis-eac4'),
    'era5': ('https://cds.climate.copernicus.eu/api', 'reanalysis-era5-single-levels'),
}
GRID_KEYS = {
    'gridType', 'Ni', 'Nj', 'numberOfPoints', 'latitudeOfFirstGridPointInDegrees',
    'longitudeOfFirstGridPointInDegrees', 'latitudeOfLastGridPointInDegrees',
    'longitudeOfLastGridPointInDegrees', 'iDirectionIncrementInDegrees',
    'jDirectionIncrementInDegrees', 'iScansNegatively', 'jScansPositively',
    'jPointsAreConsecutive',
}
IDENTIFIER = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
READ_RETRY_ATTEMPTS = 5
READ_RETRY_INITIAL_SECONDS = 5
READ_RETRY_MAX_SECONDS = 30
TRANSIENT_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class DownloadFailure(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def job_hash(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_status(path, state):
    state['updated_utc'] = utc_now()
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def safe_error(exc):
    """Inspect remote text only to classify it; never return the text or URL."""
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    status = status if isinstance(status, int) else None
    message = str(exc).lower()
    if isinstance(exc, DownloadFailure):
        code = exc.code
    elif status == 401:
        code = 'authentication_required'
    elif any(word in message for word in ('licence', 'license', 'terms of use', 'terms and conditions')):
        code = 'licence_acceptance_required'
    elif status == 403:
        code = 'access_forbidden'
    elif status == 429:
        code = 'rate_limited'
    elif status in (400, 404, 422):
        code = 'request_rejected'
    elif isinstance(exc, (ModuleNotFoundError, ImportError)):
        code = 'dependency_unavailable'
    elif isinstance(exc, (TimeoutError, ConnectionError, requests.exceptions.Timeout,
                          requests.exceptions.ConnectionError)):
        code = 'network_failure'
    else:
        code = 'operation_failed'
    return {'error_code': code, 'error_type': type(exc).__name__, 'http_status': status}


def transient_read_error(exc):
    """Retry transport faults, never authentication, TLS, validation or disk errors."""
    if isinstance(exc, (DownloadFailure, requests.exceptions.SSLError)):
        return False
    error = safe_error(exc)
    if error['error_code'] in ('authentication_required', 'access_forbidden', 'licence_acceptance_required'):
        return False
    if error['http_status'] is not None:
        return error['http_status'] in TRANSIENT_HTTP_STATUS
    return isinstance(exc, (TimeoutError, ConnectionError, requests.exceptions.Timeout,
                            requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                            requests.exceptions.ContentDecodingError))


def retry_read_only(operation, call, *, sleep=time.sleep):
    """At most five attempts against the same request/result; submission is excluded.

    Delays are 5, 10, 20 and 30 seconds. SDK transfer retries may restart the
    partial local download, but cannot create another remote extraction job.
    Only controlled fields are logged; exception text and URLs stay private.
    """
    if operation not in ('resume', 'status', 'download'):
        raise ValueError('Retry is restricted to existing-request read operations')
    for attempt in range(1, READ_RETRY_ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:
            if attempt == READ_RETRY_ATTEMPTS or not transient_read_error(exc):
                raise
            delay = min(READ_RETRY_INITIAL_SECONDS * 2**(attempt-1), READ_RETRY_MAX_SECONDS)
            print(json.dumps({'event': 'retry_read_only', 'operation': operation, 'failed_attempt': attempt,
                              'max_attempts': READ_RETRY_ATTEMPTS, 'retry_after_seconds': delay,
                              **safe_error(exc)}), flush=True)
            sleep(delay)


def validate_manifest(manifest, dataset, output_root):
    """Reject ambiguous targets and non-data request fields before contacting APIs."""
    if dataset not in SERVICES or not isinstance(manifest.get('jobs'), list):
        raise DownloadFailure('invalid_manifest')
    selected, ids, targets = [], set(), set()
    output_root = Path(output_root).resolve()
    for job in manifest['jobs']:
        name, service = job.get('id'), job.get('dataset')
        if not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or service not in SERVICES:
            raise DownloadFailure('invalid_job_identity')
        identity = (service, name)
        if identity in ids:
            raise DownloadFailure('duplicate_job_identity')
        ids.add(identity)
        relative = Path(job.get('target_relative', ''))
        if relative.is_absolute() or '..' in relative.parts or not relative.name or relative.suffix.lower() not in ('.grib', '.grb'):
            raise DownloadFailure('unsafe_target_path')
        destination = (output_root / relative).resolve()
        if not destination.is_relative_to(output_root) or destination == output_root or relative.parts[0].startswith('.'):
            raise DownloadFailure('unsafe_target_path')
        if str(destination) in targets:
            raise DownloadFailure('duplicate_target_path')
        targets.add(str(destination))
        request = job.get('request')
        if not isinstance(request, dict) or not request:
            raise DownloadFailure('invalid_request')
        # Requests contain catalogue selections, never credentials or endpoints.
        def validate_values(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if any(token in key.lower() for token in ('token', 'password', 'secret', 'authorization', 'endpoint')) or key.lower() in ('key', 'url'):
                        raise DownloadFailure('forbidden_request_field')
                    validate_values(item)
            elif isinstance(value, list):
                for item in value:
                    validate_values(item)
            elif isinstance(value, str) and ('://' in value or '\n' in value or '\r' in value):
                raise DownloadFailure('forbidden_request_value')
        validate_values(request)
        dates, hours, parameters = job.get('expected_dates'), job.get('expected_hours'), job.get('expected_param_ids')
        try:
            dates_valid = (isinstance(dates, list) and bool(dates)
                           and all(date.fromisoformat(d).isoformat() == d for d in dates))
        except (ValueError, TypeError):
            dates_valid = False
        if (not dates_valid or len(set(dates)) != len(dates)
                or not isinstance(hours, list) or not hours
                or any(not isinstance(h, str) or not re.fullmatch(r'(?:[01][0-9]|2[0-3]):00', h) for h in hours)
                or len(set(hours)) != len(hours)
                or not isinstance(parameters, list) or not parameters
                or any(type(p) is not int or p < 1 for p in parameters)
                or len(set(parameters)) != len(parameters)):
            raise DownloadFailure('invalid_expected_coordinates')
        grid = job.get('expected_grid', {})
        if not isinstance(grid, dict) or not set(grid).issubset(GRID_KEYS):
            raise DownloadFailure('unsupported_grid_expectation')
        if any(not isinstance(v, (str, int, float)) or isinstance(v, bool)
               or (isinstance(v, (int, float)) and not math.isfinite(v)) for v in grid.values()):
            raise DownloadFailure('invalid_grid_expectation')
        job_hash(job)  # Also reject non-JSON and NaN before persisting any identity.
        if service == dataset:
            selected.append(job)
    if not selected:
        raise DownloadFailure('no_jobs_for_dataset')
    return selected


def read_credential(dataset, home=None):
    home = Path.home() if home is None else Path(home)
    path = home / ('.adsapirc' if dataset == 'cams' and (home / '.adsapirc').is_file() else '.cdsapirc')
    try:
        lines = path.read_text().splitlines()
    except OSError:
        raise DownloadFailure('credentials_unavailable') from None
    key = None
    for line in lines:
        if ':' in line:
            name, value = line.split(':', 1)
            if name.strip() == 'key':
                key = value.strip().strip('"\'')
    if not key:
        raise DownloadFailure('credentials_unavailable')
    # Older rc files stored UID:token; the modern datastore accepts the token.
    if ':' in key and key.split(':', 1)[0].isdigit():
        key = key.split(':', 1)[1]
    if not key or ':' in key or any(char.isspace() for char in key):
        raise DownloadFailure('unsupported_credential_format')
    return key


@contextmanager
def quiet_sdk():
    """SDK diagnostics can contain signed asset URLs; expose only our states."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            yield
    finally:
        logging.disable(previous)


class CDSBackend:
    def __init__(self, dataset):
        import cdsapi
        endpoint, self.collection = SERVICES[dataset]
        noop = lambda *args, **kwargs: None
        with quiet_sdk():
            self.client = cdsapi.Client(url=endpoint, key=read_credential(dataset), verify=True,
                                        quiet=True, debug=False, progress=False, wait_until_complete=False,
                                        delete=False, retry_max=1, sleep_max=30, timeout=60,
                                        info_callback=noop, warning_callback=noop,
                                        error_callback=noop, debug_callback=noop)
        if not callable(getattr(getattr(self.client, 'client', None), 'get_remote', None)):
            raise DownloadFailure('unsupported_sdk_resume_api')

    def submit(self, request):
        with quiet_sdk():
            return self.client.retrieve(self.collection, request)

    def resume(self, request_id):
        with quiet_sdk():
            remote = self.client.client.get_remote(request_id)
            if remote.collection_id != self.collection:
                raise DownloadFailure('remote_collection_mismatch')
            return remote

    def status(self, remote):
        with quiet_sdk():
            return remote.status

    def download(self, remote, target):
        with quiet_sdk():
            remote.download(str(target))

    def failure(self, remote):
        with quiet_sdk():
            remote.get_results()  # Raises the SDK error, classified without logging its text.
        raise DownloadFailure('remote_processing_failed')


def iter_grib_metadata(path, grid_keys):
    import eccodes
    keys = ['validityDate', 'validityTime', 'paramId', 'totalLength', 'units', 'stepType',
            'startStep', 'endStep', 'stepUnits', 'dataDate', 'dataTime', *sorted(grid_keys)]
    # ecCodes reads the file descriptor; Python buffering would hide the seek
    # after the four-byte signature check from its C FILE reader.
    with Path(path).open('rb', buffering=0) as stream:
        if stream.read(4) != b'GRIB':
            raise DownloadFailure('not_a_grib_file')
        stream.seek(0)
        while True:
            message = eccodes.codes_grib_new_from_file(stream)
            if message is None:
                break
            try:
                yield {key: eccodes.codes_get(message, key) for key in keys}
            finally:
                eccodes.codes_release(message)


def validate_grib(path, job):
    expected = set(itertools.product(job['expected_dates'], job['expected_hours'], job['expected_param_ids']))
    seen, total_bytes, metadata = set(), 0, {}
    grid = job.get('expected_grid', {})
    for item in iter_grib_metadata(path, grid):
        raw_date = str(int(item['validityDate']))
        actual_date = f'{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}'
        raw_time = int(item['validityTime'])
        key = (actual_date, f'{raw_time//100:02d}:{raw_time%100:02d}', int(item['paramId']))
        if key not in expected:
            raise DownloadFailure('unexpected_grib_coordinate')
        if key in seen:
            raise DownloadFailure('duplicate_grib_coordinate')
        seen.add(key)
        total_bytes += int(item['totalLength'])
        by_parameter = metadata.setdefault(key[2], {name: set() for name in
            ['units', 'stepType', 'startStep', 'endStep', 'stepUnits', 'reference_dates', 'reference_hours', 'valid_hours']})
        for name in ['units', 'stepType', 'startStep', 'endStep', 'stepUnits']:
            by_parameter[name].add(str(item[name]))
        by_parameter['reference_dates'].add(str(int(item['dataDate'])))
        reference_time = int(item['dataTime'])
        by_parameter['reference_hours'].add(f'{reference_time//100:02d}:{reference_time%100:02d}')
        by_parameter['valid_hours'].add(key[1])
        for name, wanted in grid.items():
            actual = item[name]
            if isinstance(wanted, (int, float)):
                if 'longitude' in name.lower():
                    matches = abs((float(actual)-wanted+180) % 360-180) <= 1e-6
                else:
                    matches = math.isclose(float(actual), wanted, rel_tol=0, abs_tol=1e-6)
            else:
                matches = actual == wanted
            if not matches:
                raise DownloadFailure('grid_metadata_mismatch')
    if seen != expected:
        raise DownloadFailure('incomplete_grib_coordinates')
    if total_bytes != Path(path).stat().st_size:
        raise DownloadFailure('unexpected_grib_trailing_bytes')
    return {'message_count': len(seen), 'byte_count': total_bytes,
            'valid_dates': sorted(job['expected_dates']), 'valid_hours': sorted(job['expected_hours']),
            'param_ids': sorted(job['expected_param_ids']), 'grid_verified': grid,
            'parameter_metadata': {str(parameter): {name: sorted(values) for name, values in fields.items()}
                                   for parameter, fields in sorted(metadata.items())}}


def run_job(job, output_root, backend_factory, *, poll_seconds=30, sleep=time.sleep):
    root = Path(output_root)
    state_dir = root / '.download_state' / job['dataset']
    state_dir.mkdir(parents=True, exist_ok=True)
    status_path = state_dir / f'{job["id"]}.json'
    target = root / job['target_relative']
    part = target.with_name(target.name + '.part')
    identity = job_hash(job)
    state = {'job_id': job['id'], 'dataset': job['dataset'], 'job_sha256': identity,
             'target_relative': job['target_relative'], 'endpoint': SERVICES[job['dataset']][0],
             'collection': SERVICES[job['dataset']][1], 'state': 'new', 'request_id': None}
    had_status = status_path.exists()
    if had_status:
        previous = json.loads(status_path.read_text())
        if previous.get('job_sha256') != identity:
            raise DownloadFailure('job_identity_changed')
        state = previous
    def save(value, **extra):
        # These are local first observations, not server start/finish times.
        # Keep them across restarts and completed-file revalidation so that a
        # batching trial can separate transfer/validation from queue latency.
        if 'timing_observation' not in state:
            state['timing_observation'] = {
                'started_utc': utc_now(),
                'request_already_existed': bool(state.get('request_id')),
                'artifact_already_existed': target.exists(),
                'scope': 'local first observations; server timestamps require remote metadata',
            }
        state.setdefault('phase_first_observed_utc', {}).setdefault(value, utc_now())
        if value not in ('failed', 'submission_uncertain', 'remote_failed'):
            for key in ('error_code', 'error_type', 'http_status'):
                state.pop(key, None)
        state.update(state=value, **extra)
        atomic_status(status_path, state)
    try:
        if part.exists() and not had_status:
            raise DownloadFailure('untracked_partial_target')
        if target.exists():
            if not state.get('sha256'):
                raise DownloadFailure('untracked_existing_target')
            if sha256(target) != state['sha256']:
                raise DownloadFailure('published_checksum_mismatch')
            summary = validate_grib(target, job)
            save('complete', validation=summary, resume_verified=True)
            return state
        if part.exists() and state.get('sha256'):
            if sha256(part) != state['sha256']:
                raise DownloadFailure('partial_checksum_mismatch')
            summary = validate_grib(part, job)
        else:
            if state['state'] in ('submitting', 'submission_uncertain') and not state.get('request_id'):
                raise DownloadFailure('submission_uncertain_manual_recovery_required')
            backend = backend_factory(job['dataset'])
            if state.get('request_id'):
                remote = retry_read_only('resume', lambda: backend.resume(state['request_id']), sleep=sleep)
                save('reattached')
            else:
                save('submitting')
                try:
                    remote = backend.submit(job['request'])
                    request_id = remote.request_id
                    if not isinstance(request_id, str) or not IDENTIFIER.fullmatch(request_id):
                        raise DownloadFailure('invalid_remote_request_id')
                    save('submitted', request_id=request_id)
                except Exception as exc:
                    error = safe_error(exc)
                    rejected = error['http_status'] in (400, 401, 403, 404, 422)
                    save('failed' if rejected else 'submission_uncertain', **error)
                    raise
            while True:
                status = retry_read_only('status', lambda: backend.status(remote), sleep=sleep)
                if status == 'successful':
                    break
                if status in ('failed', 'rejected', 'dismissed', 'deleted'):
                    save('remote_failed', remote_status=status)
                    backend.failure(remote)
                if status not in ('accepted', 'running'):
                    raise DownloadFailure('unknown_remote_status')
                save('queued' if status == 'accepted' else 'running', remote_status=status)
                sleep(poll_seconds)
            target.parent.mkdir(parents=True, exist_ok=True)
            save('downloading', remote_status='successful')
            retry_read_only('download', lambda: backend.download(remote, part), sleep=sleep)
            save('validating')
            summary = validate_grib(part, job)
            save('validated_part', sha256=sha256(part), validation=summary)
        with part.open('rb') as stream:
            os.fsync(stream.fileno())
        # Same-directory link gives atomic publication with no-clobber semantics.
        os.link(part, target)
        part.unlink()
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        save('complete', validation=summary, completed_utc=utc_now())
        return state
    except Exception as exc:
        error = safe_error(exc)
        uncertain = state['state'] == 'submission_uncertain' or error['error_code'] == 'submission_uncertain_manual_recovery_required'
        save('submission_uncertain' if uncertain else 'failed', **error)
        raise


def main(argv=None, *, backend_factory=CDSBackend):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dataset', choices=sorted(SERVICES), required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=float, default=30)
    args = parser.parse_args(argv)
    state = {'dataset': args.dataset, 'state': 'starting', 'completed_job_ids': [], 'pid': os.getpid()}
    status_path, lock = None, None
    try:
        if not math.isfinite(args.poll_seconds) or args.poll_seconds < 1:
            raise DownloadFailure('invalid_poll_interval')
        manifest = json.loads(args.manifest.read_text())
        jobs = validate_manifest(manifest, args.dataset, args.output_root)
        args.output_root.mkdir(parents=True, exist_ok=True)
        lock = (args.output_root / f'.download_{args.dataset}.lock').open('a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DownloadFailure('dataset_already_running') from None
        status_path = args.output_root / f'status_{args.dataset}.json'
        state.update(manifest_sha256=sha256(args.manifest), source_sha256=sha256(__file__), total_jobs=len(jobs))
        atomic_status(status_path, state)
        for job in jobs:
            state.update(state='running', current_job_id=job['id'])
            atomic_status(status_path, state)
            if shutil.disk_usage(args.output_root).free < 20 * 1024**3:
                raise DownloadFailure('insufficient_disk')
            print(json.dumps({'dataset': args.dataset, 'job_id': job['id'], 'state': 'starting'}), flush=True)
            run_job(job, args.output_root, backend_factory, poll_seconds=args.poll_seconds)
            state['completed_job_ids'].append(job['id'])
            atomic_status(status_path, state)
        state.update(state='complete', current_job_id=None, completed_utc=utc_now())
        atomic_status(status_path, state)
        print(json.dumps({'dataset': args.dataset, 'state': 'complete', 'jobs': len(jobs)}), flush=True)
        return 0
    except Exception as exc:
        state.update(state='failed', **safe_error(exc))
        if status_path is not None:
            atomic_status(status_path, state)
        print(json.dumps({'dataset': args.dataset, 'state': 'failed', **safe_error(exc)}), file=sys.stderr, flush=True)
        return 1
    finally:
        if lock is not None:
            lock.close()  # Keep the dataset lock through the final success/failure status write.


if __name__ == '__main__':
    raise SystemExit(main())
