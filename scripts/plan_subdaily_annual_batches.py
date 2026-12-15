"""Plan serial annual archive requests without submitting or downloading data.

Jobs with any state, target or partial target stay byte-for-byte equivalent as
JSON dictionaries. Only untouched, consecutive complete archive months within
one calendar year may be merged. If the field limit is exceeded, the block is
split at July 1; a half-year that still exceeds the limit is rejected.
"""

from __future__ import annotations

import argparse
import calendar
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from datetime import date
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.download_subdaily_predictors import job_hash, validate_manifest
from scripts.plan_subdaily_batch_trial import _publish_exclusive
from scripts.plan_subdaily_downloads import make_job

DATASETS = ('cams', 'era5')  # Lock acquisition order is part of the contract.
FIELD_LIMITS = {'cams': 100_000, 'era5': 120_000}
BYTES_PER_FULL_VARIABLE_SET_HOUR_DAY = {'cams': 257_004, 'era5': 1_873_780}
SIZE_REFERENCE = ('results/rebuild_2026_11_30/time_alignment/'
                  'download_optimization_2026_12_01/service_guidance.json#'
                  'grouping_calculation.bytes_per_full_variable_set_hour_day')


class AnnualBatchError(ValueError):
    """Safe, controlled planning errors; no service response is exposed."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _identity(job):
    return job['dataset'], job['id']


def _fields(job):
    return len(job['expected_dates']) * len(job['expected_hours']) * len(job['expected_param_ids'])


def _validate_plan(manifest, output_root):
    present = {j.get('dataset') for j in manifest.get('jobs', [])}
    if not present or not present.issubset(DATASETS):
        raise AnnualBatchError('invalid_or_empty_dataset_selection')
    for dataset in DATASETS:
        if dataset in present:
            validate_manifest(manifest, dataset, output_root)


def _artifact_reasons(job, root):
    target = root / job['target_relative']
    paths = {
        'state': root / '.download_state' / job['dataset'] / (job['id'] + '.json'),
        'target': target,
        'part': target.with_name(target.name + '.part'),
    }
    # Do not parse state: empty, corrupt, legacy and uncertain states all protect.
    # lexists also protects dangling symlinks.
    return [label for label, path in paths.items() if os.path.lexists(path)]


def _month(job):
    dates = sorted(job['expected_dates'])
    start = date.fromisoformat(dates[0])
    expected = [date(start.year, start.month, day).isoformat()
                for day in range(1, calendar.monthrange(start.year, start.month)[1] + 1)]
    if dates != expected:
        raise AnnualBatchError('source_archive_is_not_one_complete_calendar_month')
    request = job['request']
    if request.get('time') != job['expected_hours']:
        raise AnnualBatchError('source_request_hours_disagree_with_expected_hours')
    if job['dataset'] == 'cams':
        if request.get('date') != [f'{dates[0]}/{dates[-1]}'] or any(
                key in request for key in ('year', 'month', 'day')):
            raise AnnualBatchError('source_request_dates_disagree_with_expected_dates')
        if any(int(hour[:2]) % 3 for hour in job['expected_hours']):
            raise AnnualBatchError('invalid_cams_synoptic_hour')
    else:
        expected_selection = {'year': [str(start.year)], 'month': [f'{start.month:02d}'],
                              'day': [d[8:] for d in dates]}
        if 'date' in request or any(request.get(k) != v for k, v in expected_selection.items()):
            raise AnnualBatchError('source_request_dates_disagree_with_expected_dates')
    return start.year, start.month


def _same_selections(block):
    first = block[0]
    excluded = {'time', 'date'} if first['dataset'] == 'cams' else {'time', 'year', 'month', 'day'}
    base = {key: value for key, value in first['request'].items() if key not in excluded}
    for job in block[1:]:
        for key in ('expected_param_ids', 'expected_grid'):
            if _canonical(job.get(key)) != _canonical(first.get(key)):
                raise AnnualBatchError(f'incompatible_{key}')
        other = {key: value for key, value in job['request'].items() if key not in excluded}
        if _canonical(base) != _canonical(other):
            raise AnnualBatchError('incompatible_request_selections')


def _estimate_bytes(job):
    """Measured-grid estimate only; never extrapolate it to another selection."""
    dataset = job['dataset']
    reference = make_job(dataset, ['2003-01-01'], 'reference', 'reference')
    request = job['request']
    matching = all(_canonical(job.get(k)) == _canonical(reference.get(k))
                   for k in ('expected_param_ids', 'expected_grid'))
    matching = matching and all(_canonical(request.get(k)) == _canonical(reference['request'].get(k))
                                for k in ('variable', 'area', 'grid', 'data_format', 'download_format'))
    if not matching:
        return None
    return len(job['expected_dates']) * len(job['expected_hours']) * BYTES_PER_FULL_VARIABLE_SET_HOUR_DAY[dataset]


def _make_merged(block, source_sha256):
    first = block[0]
    dates = sorted(d for job in block for d in job['expected_dates'])
    hours = sorted({hour for job in block for hour in job['expected_hours']})
    # Include the actual selected dictionaries, not just the source manifest, in
    # the name so different protected-job boundaries cannot reuse an identity.
    selected_hash = hashlib.sha256(_canonical({
        'source_manifest_sha256': source_sha256, 'jobs': block,
    }).encode()).hexdigest()
    label = f'{dates[0][:7]}_{dates[-1][:7]}_{selected_hash[:12]}'
    merged = deepcopy(first)
    merged.update(id=f'{first["dataset"]}_archive_annual_batched_{label}', phase='archive_batch',
                  target_relative=f'{first["dataset"]}/archive_annual_batched/{label}.grib',
                  expected_dates=dates, expected_hours=hours)
    merged['request']['time'] = hours
    if first['dataset'] == 'cams':
        merged['request']['date'] = [f'{dates[0]}/{dates[-1]}']
    else:
        merged['request'].update(year=[dates[0][:4]],
                                 month=sorted({d[5:7] for d in dates}),
                                 day=[f'{day:02d}' for day in range(1, max(int(d[8:]) for d in dates) + 1)])
    original_fields = sum(_fields(j) for j in block)
    original_estimates = [_estimate_bytes(j) for j in block]
    original_bytes = sum(original_estimates) if None not in original_estimates else None
    merged_bytes = _estimate_bytes(merged)
    return merged, {
        'dataset': first['dataset'], 'first_date': dates[0], 'last_date': dates[-1],
        'merged_job_id': merged['id'], 'merged_job_sha256': job_hash(merged),
        'replaced_job_dicts': deepcopy(block),
        'replaced_job_sha256': {j['id']: job_hash(j) for j in block},
        'expected_dates_identical_to_source_union': True,
        'expected_hours_union': hours,
        'source_hours_by_job': {j['id']: j['expected_hours'] for j in block},
        'source_fields': original_fields, 'merged_fields': _fields(merged),
        'extra_fields_from_hour_union': _fields(merged) - original_fields,
        'source_estimated_bytes': original_bytes, 'merged_estimated_bytes': merged_bytes,
        'extra_estimated_bytes_from_hour_union': (merged_bytes - original_bytes
                                                if merged_bytes is not None and original_bytes is not None else None),
    }


def _split_if_needed(block):
    _same_selections(block)
    dataset = block[0]['dataset']

    def count(group):
        return sum(len(j['expected_dates']) for j in group) * len({
            hour for j in group for hour in j['expected_hours']}) * len(group[0]['expected_param_ids'])

    if count(block) <= FIELD_LIMITS[dataset]:
        return [block]
    halves = [[j for j in block if (int(j['expected_dates'][0][5:7]) <= 6) == first_half]
              for first_half in (True, False)]
    halves = [part for part in halves if part]
    if any(count(part) > FIELD_LIMITS[dataset] for part in halves):
        raise AnnualBatchError('calendar_half_year_exceeds_field_limit')
    return halves


def make_annual_manifest(old, protected, source_sha256, output_root):
    """Pure transformation; protected maps (dataset, id) to artifact reasons.

    The publishing entry point discovers protection while holding both locks.
    Existing archive_batch/trial and pilot jobs are always preserved, even when
    no local state is present. A singleton block retains its original identity.
    """
    if len(source_sha256) != 64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise AnnualBatchError('invalid_source_manifest_sha256')
    _validate_plan(old, output_root)
    known = {_identity(j) for j in old['jobs']}
    if any(key not in known for key in protected):
        raise AnnualBatchError('unknown_protected_job_identity')
    # Pilot/archive duplication is intentional. Archive/archive duplication is
    # not; merged date coverage must not silently overlap another archive file.
    for dataset in DATASETS:
        seen = set()
        for job in old['jobs']:
            if job['dataset'] == dataset and job.get('phase', '').startswith('archive'):
                dates = set(job['expected_dates'])
                if seen.intersection(dates):
                    raise AnnualBatchError('overlapping_source_archive_dates')
                seen.update(dates)

    replacements, removed, records, preserved = {}, set(), [], []

    def finish(block):
        if not block:
            return
        parts = _split_if_needed(block)
        for part in parts:
            if len(part) == 1:
                preserved.append({'dataset': part[0]['dataset'], 'id': part[0]['id'],
                                  'reasons': ['singleton_archive_block']})
                continue
            merged, record = _make_merged(part, source_sha256)
            record['split_at_calendar_half_year_due_to_field_limit'] = len(parts) > 1
            replacements[_identity(part[0])] = merged
            removed.update(_identity(j) for j in part)
            records.append(record)

    for dataset in DATASETS:
        block, previous_month = [], None
        for job in (j for j in old['jobs'] if j['dataset'] == dataset):
            reasons = list(protected.get(_identity(job), []))
            if job.get('phase') != 'archive':
                reasons.append('phase_not_monthly_archive')
            if reasons or _identity(job) in protected:
                finish(block)
                block, previous_month = [], None
                preserved.append({'dataset': dataset, 'id': job['id'], 'reasons': reasons or ['protected']})
                continue
            year_month = _month(job)
            if previous_month is not None and (year_month[0] != previous_month[0] or
                                               year_month[1] != previous_month[1] + 1):
                finish(block)
                block = []
            block.append(job)
            previous_month = year_month
        finish(block)

    result = deepcopy(old)
    result['jobs'] = []
    for job in old['jobs']:
        key = _identity(job)
        if key in replacements:
            result['jobs'].append(replacements[key])
        elif key not in removed:
            result['jobs'].append(deepcopy(job))
    totals = {}
    for dataset in DATASETS:
        group = [r for r in records if r['dataset'] == dataset]
        totals[dataset] = {}
        for key in ('source_fields', 'merged_fields', 'extra_fields_from_hour_union',
                    'source_estimated_bytes', 'merged_estimated_bytes', 'extra_estimated_bytes_from_hour_union'):
            values = [record[key] for record in group]
            totals[dataset][key] = sum(values) if None not in values else None
    result['annual_batching'] = {
        'schema_version': 1, 'source_manifest_sha256': source_sha256,
        'field_limits': dict(FIELD_LIMITS), 'merged_batches': records,
        'preserved_jobs': preserved, 'totals_for_replaced_jobs': totals,
        'job_counts_before': dict(Counter(j['dataset'] for j in old['jobs'])),
        'job_counts_after': dict(Counter(j['dataset'] for j in result['jobs'])),
        'replacement_count': len(removed), 'new_batch_count': len(records),
        'size_estimate': {
            'basis': SIZE_REFERENCE,
            'bytes_per_full_variable_set_hour_day': dict(BYTES_PER_FULL_VARIABLE_SET_HOUR_DAY),
            'qualification': 'Estimates only for matching measured variable/grid/area/GRIB selections; otherwise null. Actual packing and size may vary.',
        },
        'schedule_policy': 'Only untouched consecutive complete archive months merge within one year. Union hours apply to every valid date; excess fields and bytes are reported. Split at July 1 only if required by the field limit; reject if a half-year still exceeds it.',
        'execution_policy': 'Serial requests only. This planner never submits, cancels, resumes or downloads requests. Field limits do not guarantee API acceptance or runtime feasibility.',
        'preservation_policy': 'Any state, target or partial target protects the original dictionary and request identity; non-monthly phases and singleton blocks also retain identity.',
        'previous_schedule_metadata_scope': 'Existing migration and batch_trial objects are retained as historical provenance. annual_batching defines the updated untouched archive schedule; the accepted trial itself is unchanged.',
        'era5_calendar_semantics': 'Single year, selected months and day 01..maximum calendar day; invalid month/day combinations are ignored by CDS. expected_dates contains only valid dates.',
        'consumer_policy': 'Resolve by explicit date/hour/parameter coverage, never by one-month filenames. Pilot/archive duplicates must not be concatenated.',
    }
    _validate_plan(result, output_root)
    return result


def build_annual_plan(input_manifest, output_manifest, output_root):
    source, destination, root = Path(input_manifest).resolve(), Path(output_manifest).absolute(), Path(output_root).resolve()
    if not root.is_dir():
        raise AnnualBatchError('output_root_must_exist')
    with ExitStack() as stack:
        for dataset in DATASETS:
            lock = stack.enter_context((root / f'.download_{dataset}.lock').open('a+'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AnnualBatchError(f'dataset_already_running_{dataset}') from None
        if os.path.lexists(destination):
            raise AnnualBatchError('output_manifest_already_exists')
        raw = source.read_bytes()
        old = json.loads(raw)
        if old.get('output_root') and Path(old['output_root']).resolve() != root:
            raise AnnualBatchError('output_root_disagrees_with_source_manifest')
        _validate_plan(old, root)
        protected = {_identity(job): reasons for job in old['jobs']
                     if (reasons := _artifact_reasons(job, root))}
        result = make_annual_manifest(old, protected, hashlib.sha256(raw).hexdigest(), root)
        original_ids = {_identity(job) for job in old['jobs']}
        for job in result['jobs']:
            if _identity(job) not in original_ids and _artifact_reasons(job, root):
                raise AnnualBatchError('new_batch_has_existing_state_target_or_part')
        result['annual_batching'].update(source_manifest_path=str(source),
                                        filesystem_eligibility_checked_under_dataset_locks=True,
                                        dataset_lock_order=list(DATASETS))
        encoded = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
        _publish_exclusive(destination, encoded)
        return {'manifest': str(destination), 'sha256': hashlib.sha256(encoded).hexdigest(),
                'jobs': len(result['jobs']), 'job_counts': result['annual_batching']['job_counts_after'],
                'new_batch_count': result['annual_batching']['new_batch_count'],
                'replacement_count': result['annual_batching']['replacement_count'],
                'totals_for_replaced_jobs': result['annual_batching']['totals_for_replaced_jobs']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-manifest', type=Path, required=True)
    parser.add_argument('--output-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = build_annual_plan(args.input_manifest, args.output_manifest, args.output_root)
    except Exception as exc:
        error = str(exc) if isinstance(exc, AnnualBatchError) else 'annual_batch_planning_failed'
        print(json.dumps({'state': 'failed', 'error_code': error, 'error_type': type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps({'state': 'planned', **result}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
