"""Make a new audited UTC-hour queue while preserving existing remote identities.

This planner reads manifests, audit summaries and downloader status JSON only.
Stop both downloaders before taking this migration snapshot. Completed jobs,
submitted requests and validated partial files keep their exact old dictionaries.
Only definitely unsubmitted jobs receive new IDs, targets and narrower hours.
No request is submitted, no predictor values are read, and no old file is edited.
"""

from copy import deepcopy
from contextlib import contextmanager, ExitStack
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_subdaily_predictors import IDENTIFIER, job_hash, sha256, validate_manifest


SAFE_UNSUBMITTED_ERRORS = {
    'authentication_required', 'access_forbidden', 'licence_acceptance_required',
    'request_rejected', 'credentials_unavailable', 'unsupported_credential_format',
    'dependency_unavailable', 'unsupported_sdk_resume_api',
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def parse_period(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError('Require an explicit inclusive two-date period')
    start, end = (date.fromisoformat(item) for item in value)
    if [start.isoformat(), end.isoformat()] != value or start > end:
        raise ValueError('Invalid or noncanonical period')
    return start, end


def audit_validation(old, audit):
    first, last = parse_period(old['period'])
    if audit.get('status') != 'complete':
        raise ValueError('A complete whole-period header audit is required')
    coverage = audit.get('coverage', {})
    if [coverage.get('start_date'), coverage.get('end_date')] != old['period']:
        raise ValueError('Audit coverage must match the whole acquisition period')
    selected, scanned, good = (coverage.get(name) for name in ['selected_files', 'files_scanned', 'files_ok'])
    if not (type(selected) is int and selected > 0 and selected == scanned == good):
        raise ValueError('Every selected HDF header must have been scanned successfully')
    errors = coverage.get('errors')
    if errors not in (0, []) or coverage.get('scientific_array_reads') != 0:
        raise ValueError('Audit must report zero header errors and zero scientific-array reads')
    expected_days = (last-first).days + 1
    if coverage.get('expected_calendar_days') != expected_days:
        raise ValueError('Audit calendar size is inconsistent with its period')
    missing = coverage.get('missing_dates')
    if missing not in (0, []):
        raise ValueError('Missing source dates prevent whole-period hour narrowing')
    available = coverage.get('available_dates')
    if isinstance(available, list):
        if len(available) != len(set(available)) or len(available) != expected_days:
            raise ValueError('Available-date audit is incomplete')
        if any(not first <= date.fromisoformat(day) <= last for day in available):
            raise ValueError('Available source dates extend outside the period')
    elif type(available) is not int or available != expected_days:
        raise ValueError('Available-date count must cover the entire calendar')
    ranges = audit.get('required_date_range', {})
    for dataset in {job['dataset'] for job in old['jobs']}:
        needed_first, needed_last = parse_period(ranges.get(dataset))
        if needed_first < first or needed_last > last:
            raise ValueError(f'{dataset}: adjacent UTC support falls outside the acquisition period; extend it explicitly')


def validated_hours(value, dataset):
    if not isinstance(value, list) or not value or len(set(value)) != len(value):
        raise ValueError(f'{dataset}: missing or duplicate required UTC hours')
    step = 3 if dataset == 'cams' else 1
    allowed = {f'{hour:02d}:00' for hour in range(0, 24, step)}
    if any(hour not in allowed for hour in value):
        raise ValueError(f'{dataset}: unsupported UTC support hour')
    return sorted(value)


def hours_for_job(job, audit):
    """Union required hours across job months; prefer month, then year, then global."""
    dataset = job['dataset']
    selected, resolutions = set(), {}
    for month in sorted({day[:7] for day in job['expected_dates']}):
        if dataset in audit.get('per_month', {}).get(month, {}):
            value, resolution = audit['per_month'][month][dataset], 'month'
        elif dataset in audit.get('per_year', {}).get(month[:4], {}):
            value, resolution = audit['per_year'][month[:4]][dataset], 'year'
        else:
            value, resolution = audit.get('required_hours', {}).get(dataset), 'global'
        selected.update(validated_hours(value, dataset))
        resolutions[month] = resolution
    hours = sorted(selected)
    if not set(hours).issubset(job['expected_hours']):
        raise ValueError('Required support hours are absent from the original acquisition plan')
    return hours, resolutions


def preservation_reason(job, state):
    if state is None:
        return None
    if (state.get('job_sha256') != job_hash(job) or state.get('job_id') != job['id']
            or state.get('dataset') != job['dataset'] or state.get('target_relative') != job['target_relative']):
        raise ValueError('Stored job identity disagrees with the original manifest')
    request_id = state.get('request_id')
    if request_id is not None and (not isinstance(request_id, str) or not IDENTIFIER.fullmatch(request_id)):
        raise ValueError('Invalid stored remote request identity')
    name = state.get('state')
    if name in ('submitting', 'submission_uncertain'):
        if not request_id:
            raise ValueError('Uncertain submission without request ID requires manual recovery before migration')
    digest = state.get('sha256')
    if name == 'complete' or digest:
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Completed or validated job lacks a valid recorded SHA256')
        return 'completed_or_validated_artifact'
    if request_id:
        return 'existing_remote_request'
    if name == 'new' or (name == 'failed' and state.get('error_code') in SAFE_UNSUBMITTED_ERRORS):
        return None
    raise ValueError('Cannot prove that a prior job was never submitted')


def make_narrow_manifest(old, audit, states):
    """Pure migration: states maps (dataset, old ID) to saved status dictionaries."""
    root = Path(old['output_root'])
    for dataset in {job['dataset'] for job in old['jobs']}:
        validate_manifest(old, dataset, root)
    audit_validation(old, audit)
    audit_hash = canonical_hash(audit)
    tag = audit_hash[:12]
    jobs, records = [], []
    for original in old['jobs']:
        hours, resolutions = hours_for_job(original, audit)
        reason = preservation_reason(original, states.get((original['dataset'], original['id'])))
        if reason:
            job = deepcopy(original)
        else:
            job = deepcopy(original)
            job['id'] = f'{original["id"][:96]}_n_{tag}'
            target = Path(original['target_relative'])
            tail = target.parts[1:] if target.parts[0] == original['dataset'] else target.parts
            job['target_relative'] = str(Path(original['dataset']) / f'narrow_{tag}' / Path(*tail))
            job['request']['time'] = hours
            job['expected_hours'] = hours
        jobs.append(job)
        records.append({'old_job_id': original['id'], 'new_job_id': job['id'], 'dataset': job['dataset'],
                        'old_job_sha256': job_hash(original), 'new_job_sha256': job_hash(job),
                        'retained_intact': bool(reason), 'preservation_reason': reason,
                        'audit_required_hours': hours, 'actual_expected_hours': job['expected_hours'],
                        'hour_resolution_by_month': resolutions,
                        'request_id': states.get((original['dataset'], original['id']), {}).get('request_id')})
    result = deepcopy(old)
    result.update(manifest_version=2, jobs=jobs,
                  purpose='Acquire orbit-header-audited UTC support; reuse completed and submitted wide requests',
                  baseline_policy='New jobs contain the audit-required UTC hours. Existing wide files remain self-contained and immutable.')
    result['migration'] = {
        'method': 'Narrow only definitely unsubmitted jobs; retain original job dictionaries for exact request/hash reuse',
        'audit_canonical_sha256': audit_hash, 'old_manifest_canonical_sha256': canonical_hash(old),
        'timestamp_scope': 'Tile-orbit nominal metadata, not exact per-pixel timing; no QA/AOD-conditioned hour selection',
        'boundary_policy': 'Required UTC dates outside the old acquisition period cause failure; no clipping/extrapolation',
        'date_policy': 'Original job dates and pilot/month archive overlap are preserved; consumers must not concatenate duplicates',
        'jobs_retained_intact': sum(record['retained_intact'] for record in records),
        'jobs_new_identity': sum(not record['retained_intact'] for record in records),
        'records': records,
    }
    for dataset in {job['dataset'] for job in jobs}:
        validate_manifest(result, dataset, root)
    return result


def read_states(old):
    """No predictor file is opened: only JSON state, file presence and SHA provenance."""
    root = Path(old['output_root'])
    states, snapshots = {}, []
    for job in old['jobs']:
        state_path = root / '.download_state' / job['dataset'] / f'{job["id"]}.json'
        target = root / job['target_relative']
        part = target.with_name(target.name + '.part')
        if not state_path.exists():
            if target.exists() or part.exists():
                raise ValueError('Untracked target or partial file blocks safe migration')
            continue
        state = json.loads(state_path.read_text())
        reason = preservation_reason(job, state)
        if (target.exists() or part.exists()) and not reason:
            raise ValueError('Existing target or partial file cannot be discarded by narrowing')
        states[(job['dataset'], job['id'])] = state
        snapshots.append({'path': str(state_path.resolve()), 'sha256': sha256(state_path)})
    return states, snapshots


@contextmanager
def stopped_downloaders(old):
    """Acquire existing dataset locks without creating or changing their files."""
    with ExitStack() as handles:
        for dataset in sorted({job['dataset'] for job in old['jobs']}):
            path = Path(old['output_root']) / f'.download_{dataset}.lock'
            if path.exists():
                stream = handles.enter_context(path.open('r'))
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError('Stop both downloaders before migrating their queue') from None
        yield


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-manifest', type=Path, required=True)
    parser.add_argument('--audit-summary', type=Path, required=True)
    parser.add_argument('--output-manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_manifest.exists():
        raise FileExistsError('New queue manifests are immutable; choose a new output-manifest')
    old = json.loads(args.old_manifest.read_text())
    for dataset in {job['dataset'] for job in old['jobs']}:
        validate_manifest(old, dataset, Path(old['output_root']))
    with stopped_downloaders(old):
        return write_migration(args, old)


def write_migration(args, old):
    audit = json.loads(args.audit_summary.read_text())
    states, snapshots = read_states(old)
    result = make_narrow_manifest(old, audit, states)
    _, current_snapshots = read_states(old)
    if current_snapshots != snapshots:
        raise RuntimeError('Downloader state changed during migration; stop both services and retry')
    root = Path(old['output_root'])
    for record, job in zip(result['migration']['records'], result['jobs']):
        if not record['retained_intact']:
            target = root / job['target_relative']
            state_path = root / '.download_state' / job['dataset'] / f'{job["id"]}.json'
            if target.exists() or target.with_name(target.name + '.part').exists() or state_path.exists():
                raise FileExistsError('Narrow identity already has data/state; reuse its existing queue instead')
    result['migration'].update(created_utc=datetime.now(timezone.utc).isoformat(),
                               old_manifest_path=str(args.old_manifest.resolve()), old_manifest_sha256=sha256(args.old_manifest),
                               audit_summary_path=str(args.audit_summary.resolve()), audit_summary_sha256=sha256(args.audit_summary),
                               source_sha256=sha256(__file__), downloader_state_snapshots=snapshots)
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=args.output_manifest.parent, prefix='.narrow-plan-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, args.output_manifest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({'manifest': str(args.output_manifest), 'jobs': len(result['jobs']),
                      'retained': result['migration']['jobs_retained_intact'],
                      'narrowed': result['migration']['jobs_new_identity'], 'sha256': sha256(args.output_manifest)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
