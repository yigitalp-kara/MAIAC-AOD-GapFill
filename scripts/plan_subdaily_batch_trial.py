"""Plan one serial three-month CAMS trial; never submit or download anything.

Only three untouched, contiguous complete archive months can be replaced. Every
other job keeps its exact dictionary and identity. The same dataset lock used by
the downloader is held through all filesystem checks and atomic publication.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import date
import calendar
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.download_subdaily_predictors import job_hash, validate_manifest


class BatchTrialError(ValueError):
    """Controlled messages contain no service errors or credentials."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def make_batch_manifest(old, job_ids, source_sha256, output_root):
    """Pure transformation; filesystem eligibility is checked by build_trial_plan."""
    if len(job_ids) != 3 or len(set(job_ids)) != 3:
        raise BatchTrialError('require_three_distinct_job_ids')
    if old.get('batch_trial') or any(j.get('phase') == 'archive_batch_trial' for j in old.get('jobs', [])):
        raise BatchTrialError('only_one_batch_trial_is_allowed')
    for dataset in {j.get('dataset') for j in old.get('jobs', [])}:
        validate_manifest(old, dataset, output_root)
    if len(source_sha256) != 64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise BatchTrialError('invalid_source_manifest_sha256')
    selected = [j for j in old.get('jobs', []) if j.get('dataset') == 'cams' and j.get('id') in job_ids]
    if len(selected) != 3:
        raise BatchTrialError('selected_cams_jobs_not_found')
    selected.sort(key=lambda j: min(j['expected_dates']))
    first = selected[0]
    base_request = {k: v for k, v in first['request'].items() if k != 'date'}
    months, combined_dates = [], []
    for job in selected:
        if job.get('phase') != 'archive':
            raise BatchTrialError('selected_job_is_not_monthly_archive')
        dates = sorted(job['expected_dates'])
        parsed = date.fromisoformat(dates[0])
        complete_month = [date(parsed.year, parsed.month, day).isoformat()
                          for day in range(1, calendar.monthrange(parsed.year, parsed.month)[1] + 1)]
        if dates != complete_month:
            raise BatchTrialError('selected_job_is_not_one_complete_calendar_month')
        if job['request'].get('date') != [f'{dates[0]}/{dates[-1]}']:
            raise BatchTrialError('source_request_dates_disagree_with_expected_dates')
        if job['request'].get('time') != job['expected_hours']:
            raise BatchTrialError('source_request_hours_disagree_with_expected_hours')
        for key in ['expected_hours', 'expected_param_ids', 'expected_grid']:
            if _canonical(job.get(key)) != _canonical(first.get(key)):
                raise BatchTrialError(f'incompatible_{key}')
        other_request = {k: v for k, v in job['request'].items() if k != 'date'}
        if _canonical(other_request) != _canonical(base_request):
            raise BatchTrialError('incompatible_request_selections')
        months.append(parsed.year * 12 + parsed.month)
        combined_dates.extend(dates)
    if months != list(range(months[0], months[0] + 3)):
        raise BatchTrialError('selected_months_are_not_consecutive')
    if len(combined_dates) != len(set(combined_dates)):
        raise BatchTrialError('overlapping_selected_date_coverage')

    label = f'{combined_dates[0][:7]}_{combined_dates[-1][:7]}_{source_sha256[:12]}'
    merged = deepcopy(first)
    merged.update(id=f'cams_archive_batch_trial_{label}', phase='archive_batch_trial',
                  expected_dates=combined_dates,
                  target_relative=f'cams/archive_batch_trial/{label}.grib')
    merged['request']['date'] = [f'{combined_dates[0]}/{combined_dates[-1]}']
    replacement_ids = set(job_ids)
    result = deepcopy(old)
    jobs, inserted = [], False
    for original in result['jobs']:
        if original['dataset'] == 'cams' and original['id'] in replacement_ids:
            if not inserted:
                jobs.append(merged)
                inserted = True
        else:
            jobs.append(original)
    result['jobs'] = jobs
    per_day_count = len(first['expected_hours']) * len(first['expected_param_ids'])
    source_count = sum(len(j['expected_dates']) * per_day_count for j in selected)
    merged_count = len(combined_dates) * per_day_count
    if source_count != merged_count:
        raise BatchTrialError('coverage_not_equivalent')
    result['batch_trial'] = {
        'trials_count': 1,
        'dataset': 'cams',
        'source_manifest_sha256': source_sha256,
        'replaced_job_dicts': deepcopy(selected),
        'replaced_job_sha256': {j['id']: job_hash(j) for j in selected},
        'merged_job_id': merged['id'],
        'merged_job_sha256': job_hash(merged),
        'expected_coverage_equivalent': True,
        'coverage': {'first_date': combined_dates[0], 'last_date': combined_dates[-1],
                     'dates': len(combined_dates), 'hours': first['expected_hours'],
                     'param_ids': first['expected_param_ids'],
                     'source_message_count': source_count, 'merged_message_count': merged_count,
                     'extra_date_hour_parameter_combinations': 0},
        'job_counts_before': dict(Counter(j['dataset'] for j in old['jobs'])),
        'job_counts_after': dict(Counter(j['dataset'] for j in jobs)),
        'execution_policy': 'One serial three-month trial; all other requests remain unchanged. No parallelism.',
        'selection_policy': 'Reject any selected state, final target or partial target; no submitted request is replaced.',
        'consumer_policy': 'Resolve files by explicit date/hour/parameter coverage; never infer one month from a filename or concatenate overlapping sources.',
    }
    for dataset in {j['dataset'] for j in jobs}:
        validate_manifest(result, dataset, output_root)
    return result, selected, merged


def _require_untouched(job, root):
    target = root / job['target_relative']
    paths = [root / '.download_state' / job['dataset'] / f'{job["id"]}.json',
             target, target.with_name(target.name + '.part')]
    # Even an empty state or a dangling symlink is evidence against an untouched job.
    if any(os.path.lexists(path) for path in paths):
        raise BatchTrialError('selected_or_merged_job_has_existing_state_target_or_part')


def _publish_exclusive(path, encoded):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', prefix=f'.{path.name}.', suffix='.tmp',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publication without replacing an existing plan.
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_trial_plan(input_manifest, output_manifest, output_root, dataset, job_ids):
    if dataset != 'cams':
        raise BatchTrialError('trial_supports_cams_only')
    source, destination, root = Path(input_manifest).resolve(), Path(output_manifest).absolute(), Path(output_root).resolve()
    if not root.is_dir():
        raise BatchTrialError('output_root_must_exist')
    with (root / '.download_cams.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BatchTrialError('dataset_already_running') from None
        if os.path.lexists(destination):
            raise BatchTrialError('output_manifest_already_exists')
        raw = source.read_bytes()
        old = json.loads(raw)
        if old.get('output_root') and Path(old['output_root']).resolve() != root:
            raise BatchTrialError('output_root_disagrees_with_source_manifest')
        digest = hashlib.sha256(raw).hexdigest()
        result, selected, merged = make_batch_manifest(old, job_ids, digest, root)
        for job in [*selected, merged]:
            _require_untouched(job, root)
        result['batch_trial']['source_manifest_path'] = str(source)
        result['batch_trial']['filesystem_eligibility_checked_under_dataset_lock'] = True
        encoded = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
        _publish_exclusive(destination, encoded)
        return {'manifest': str(destination), 'sha256': hashlib.sha256(encoded).hexdigest(),
                'jobs': len(result['jobs']), 'job_counts': result['batch_trial']['job_counts_after'],
                'merged_job_id': merged['id'], 'trials_count': 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-manifest', type=Path, required=True)
    parser.add_argument('--output-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dataset', choices=['cams'], required=True)
    parser.add_argument('--job-id', action='append', required=True,
                        help='Repeat exactly three times for untouched consecutive archive CAMS months')
    args = parser.parse_args(argv)
    try:
        result = build_trial_plan(args.input_manifest, args.output_manifest, args.output_root,
                                  args.dataset, args.job_id)
    except Exception as exc:
        error = str(exc) if isinstance(exc, BatchTrialError) else 'batch_trial_planning_failed'
        print(json.dumps({'state': 'failed', 'error_code': error, 'error_type': type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps({'state': 'planned', **result}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
