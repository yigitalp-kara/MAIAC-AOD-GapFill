"""Offline annual plan tests: no credentials, API calls or scientific arrays."""

import calendar
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import date
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import download_subdaily_predictors as download
from scripts import plan_subdaily_annual_batches as annual
from scripts.plan_subdaily_downloads import make_job

PROJECT = Path(__file__).resolve().parents[1]


def monthly(dataset, year, month, hours=None):
    days = [date(year, month, d).isoformat()
            for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    result = make_job(dataset, days, 'archive', f'{year}-{month:02d}')
    if hours is not None:
        result['expected_hours'] = list(hours)
        result['request']['time'] = list(hours)
    return result


class AnnualBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=PROJECT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.root = self.folder / 'data'
        self.root.mkdir()
        self.input = self.folder / 'source.json'
        self.output = self.folder / 'annual.json'
        self.old = {'manifest_version': 2, 'output_root': str(self.root),
                    'jobs': [monthly(ds, 2004, month) for ds in annual.DATASETS for month in range(1, 7)],
                    'batch_trial': {'trials_count': 1, 'execution_policy': 'historical metadata'}}
        self.write_source()

    def write_source(self):
        self.input.write_text(json.dumps(self.old, indent=2) + '\n')

    def pure(self, protected=None):
        return annual.make_annual_manifest(self.old, protected or {},
                                           hashlib.sha256(self.input.read_bytes()).hexdigest(), self.root)

    def build(self):
        self.write_source()
        return annual.build_annual_plan(self.input, self.output, self.root)

    def state(self, job):
        path = self.root / '.download_state' / job['dataset'] / (job['id'] + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def test_exact_leap_dates_requests_metadata_and_source_unchanged(self):
        before = deepcopy(self.old)
        source_bytes = self.input.read_bytes()
        with patch.object(download, 'CDSBackend', side_effect=AssertionError('No API')):
            outcome = self.build()
        result = json.loads(self.output.read_text())
        self.assertEqual(outcome['jobs'], 2)
        self.assertEqual(self.old, before)
        self.assertEqual(self.input.read_bytes(), source_bytes)
        self.assertEqual(result['batch_trial'], before['batch_trial'])
        self.assertIn('historical', result['annual_batching']['previous_schedule_metadata_scope'])
        for job in result['jobs']:
            self.assertEqual(job['phase'], 'archive_batch')
            self.assertEqual(len(job['expected_dates']), 182)
            self.assertIn('2004-02-29', job['expected_dates'])
            self.assertIn('/archive_annual_batched/', job['target_relative'])
            record = next(r for r in result['annual_batching']['merged_batches']
                          if r['merged_job_id'] == job['id'])
            self.assertEqual(record['source_fields'], record['merged_fields'])
            self.assertEqual(record['extra_fields_from_hour_union'], 0)
            self.assertEqual(record['merged_job_sha256'], download.job_hash(job))
            self.assertEqual(record['replaced_job_dicts'], [j for j in before['jobs'] if j['dataset'] == job['dataset']])
            if job['dataset'] == 'cams':
                self.assertEqual(job['request']['date'], ['2004-01-01/2004-06-30'])
            else:
                self.assertEqual(job['request']['year'], ['2004'])
                self.assertEqual(job['request']['month'], ['01', '02', '03', '04', '05', '06'])
                self.assertEqual(job['request']['day'], [f'{d:02d}' for d in range(1, 32)])
                # Explicit expectations contain no invalid Cartesian calendar combinations.
                self.assertNotIn('2004-02-30', job['expected_dates'])

    def test_calendar_year_boundaries_gaps_and_singletons(self):
        self.old['jobs'] = [monthly('cams', 2003, 11), monthly('cams', 2003, 12),
                            monthly('cams', 2004, 1), monthly('cams', 2004, 2),
                            monthly('cams', 2004, 4)]
        result = self.pure()
        self.assertEqual(len(result['jobs']), 3)
        self.assertEqual([j['expected_dates'][0] for j in result['jobs']],
                         ['2003-11-01', '2004-01-01', '2004-04-01'])
        self.assertEqual(result['jobs'][-1], self.old['jobs'][-1])
        for job in result['jobs']:
            self.assertEqual(len({d[:4] for d in job['expected_dates']}), 1)

    def test_era5_full_24_hours_last_two_years_split_into_calendar_halves(self):
        self.old['jobs'] = [monthly(ds, year, month) for ds in annual.DATASETS
                            for year in (2024, 2025) for month in range(1, 13)]
        result = self.pure()
        cams = [j for j in result['jobs'] if j['dataset'] == 'cams']
        era5 = [j for j in result['jobs'] if j['dataset'] == 'era5']
        self.assertEqual([len(j['expected_dates']) for j in cams], [366, 365])
        self.assertEqual([len(j['expected_dates']) for j in era5], [182, 184, 181, 184])
        self.assertEqual([j['expected_dates'][0] for j in era5],
                         ['2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01'])
        for job in result['jobs']:
            self.assertLessEqual(annual._fields(job), annual.FIELD_LIMITS[job['dataset']])
        for record in result['annual_batching']['merged_batches']:
            self.assertEqual(record['split_at_calendar_half_year_due_to_field_limit'], record['dataset'] == 'era5')

    def test_half_year_above_limit_rejects_without_smaller_fallback(self):
        with patch.dict(annual.FIELD_LIMITS, {'cams': 100}):
            with self.assertRaisesRegex(annual.AnnualBatchError, 'half_year_exceeds_field_limit'):
                self.build()
        self.assertFalse(self.output.exists())

    def test_hour_union_overhead_fields_and_bytes_are_separate(self):
        self.old['jobs'] = [monthly('cams', 2003, 1, ['06:00', '09:00']),
                            monthly('cams', 2003, 2, ['06:00', '09:00', '12:00'])]
        result = self.pure()
        record = result['annual_batching']['merged_batches'][0]
        self.assertEqual(result['jobs'][0]['expected_hours'], ['06:00', '09:00', '12:00'])
        self.assertEqual(record['source_fields'], (31 * 2 + 28 * 3) * 11)
        self.assertEqual(record['merged_fields'], 59 * 3 * 11)
        self.assertEqual(record['extra_fields_from_hour_union'], 31 * 11)
        self.assertEqual(record['extra_estimated_bytes_from_hour_union'], 31 * 257004)
        self.assertEqual(record['merged_estimated_bytes'] - record['source_estimated_bytes'], 31 * 257004)
        self.assertEqual(result['annual_batching']['totals_for_replaced_jobs']['cams']['extra_fields_from_hour_union'], 341)

    def test_bytes_reference_does_not_silently_apply_to_another_grid(self):
        for job in self.old['jobs']:
            job['expected_grid']['Ni'] += 1
        result = self.pure()
        for record in result['annual_batching']['merged_batches']:
            self.assertIsNone(record['merged_estimated_bytes'])
            self.assertIsNone(record['extra_estimated_bytes_from_hour_union'])

    def test_any_state_protects_exact_dictionary_and_splits_blocks(self):
        job = self.old['jobs'][2]
        state = self.state(job)
        for payload in ('', 'not-json', '{}', '{"state":"submission_uncertain"}',
                        '{"request_id":"legacy-id","job_sha256":"obsolete-hash"}',
                        '{"state":"failed"}', '{"state":"complete"}'):
            with self.subTest(payload=payload):
                state.write_text(payload)
                self.build()
                result = json.loads(self.output.read_text())
                kept = next(j for j in result['jobs'] if j['id'] == job['id'])
                self.assertEqual(annual._canonical(kept), annual._canonical(job))
                self.assertEqual(state.read_text(), payload)
                self.assertEqual([j['expected_dates'][0] for j in result['jobs'] if j['dataset'] == 'cams'],
                                 ['2004-01-01', '2004-03-01', '2004-04-01'])
                self.output.unlink()

    def test_target_part_and_dangling_symlink_protect_original_job(self):
        job = self.old['jobs'][2]
        target = self.root / job['target_relative']
        target.parent.mkdir(parents=True)
        paths = [target, target.with_name(target.name + '.part')]
        for path in paths:
            path.write_bytes(b'keep')
            self.build()
            self.assertIn(job, json.loads(self.output.read_text())['jobs'])
            self.assertEqual(path.read_bytes(), b'keep')
            path.unlink()
            self.output.unlink()
        target.symlink_to(self.root / 'missing')
        self.build()
        self.assertIn(job, json.loads(self.output.read_text())['jobs'])
        self.assertTrue(target.is_symlink())

    def test_other_phase_including_accepted_trial_is_unchanged_and_splits(self):
        job = self.old['jobs'][2]
        job['phase'] = 'archive_batch_trial'
        job['id'] = 'cams_accepted_trial'
        self.state(job).write_text('{"request_id":"remote-accepted","state":"submitted"}')
        self.build()
        result = json.loads(self.output.read_text())
        self.assertIn(job, result['jobs'])
        self.assertEqual(len([j for j in result['jobs'] if j['dataset'] == 'cams']), 3)
        self.assertEqual(result['batch_trial'], self.old['batch_trial'])

    def test_reject_incompatible_selections_without_splitting_around_them(self):
        original = deepcopy(self.old)
        mutations = [lambda j: j['request'].update(variable=j['request']['variable'][:-1]),
                     lambda j: j.update(expected_param_ids=j['expected_param_ids'][:-1]),
                     lambda j: j['expected_grid'].update(Ni=137),
                     lambda j: j['request'].update(area=[50, -30, 10, 70]),
                     lambda j: j['request'].update(data_format='netcdf')]
        for mutation in mutations:
            self.old = deepcopy(original)
            mutation(self.old['jobs'][1])
            with self.subTest(mutation=mutation), self.assertRaisesRegex(annual.AnnualBatchError, 'incompatible'):
                self.pure()

    def test_monthly_request_dates_hours_and_completeness_must_match(self):
        original = deepcopy(self.old)
        mutations = [(0, lambda j: j['request'].update(date=['2004-01-01/2004-02-29'])),
                     (0, lambda j: j['request'].update(time=['00:00'])),
                     (0, lambda j: j['expected_dates'].pop()),
                     (6, lambda j: j['request'].update(year=['2005'])),
                     (6, lambda j: j['request'].update(month=['01', '02'])),
                     (6, lambda j: j['request'].update(day=['01']))]
        for index, mutation in mutations:
            self.old = deepcopy(original)
            mutation(self.old['jobs'][index])
            with self.subTest(index=index, mutation=mutation), self.assertRaises(annual.AnnualBatchError):
                self.pure()

    def test_both_locks_nonblocking_fixed_order_and_held_through_publish(self):
        for dataset in annual.DATASETS:
            with (self.root / f'.download_{dataset}.lock').open('a+') as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(annual.AnnualBatchError, f'dataset_already_running_{dataset}'):
                    self.build()
            # If the second acquisition failed, the first lock is released.
            with (self.root / '.download_cams.lock').open('a+') as check:
                fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        real_publish = annual._publish_exclusive
        observed = []
        real_flock = fcntl.flock

        def recording_flock(stream, flags):
            observed.append(Path(stream.name).name)
            return real_flock(stream, flags)

        def verify_publish(path, encoded):
            for dataset in annual.DATASETS:
                with (self.root / f'.download_{dataset}.lock').open('a+') as other:
                    with self.assertRaises(BlockingIOError):
                        real_flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            real_publish(path, encoded)

        with patch.object(annual.fcntl, 'flock', side_effect=recording_flock), \
                patch.object(annual, '_publish_exclusive', side_effect=verify_publish):
            self.build()
        self.assertEqual(observed, ['.download_cams.lock', '.download_era5.lock'])

    def test_no_clobber_including_publication_race(self):
        self.output.write_text('existing')
        with self.assertRaisesRegex(annual.AnnualBatchError, 'output_manifest_already_exists'):
            self.build()
        self.assertEqual(self.output.read_text(), 'existing')
        self.output.unlink()
        real_publish = annual._publish_exclusive

        def race(path, encoded):
            path.write_text('winner')
            real_publish(path, encoded)

        with patch.object(annual, '_publish_exclusive', side_effect=race), self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.output.read_text(), 'winner')
        self.assertEqual(list(self.folder.glob('.*.tmp')), [])

    def test_generated_batch_artifact_prevents_publish(self):
        new = self.pure()['jobs'][0]
        self.state(new).write_text('{"request_id":"do-not-replace"}')
        with self.assertRaisesRegex(annual.AnnualBatchError, 'new_batch_has_existing'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_duplicate_id_target_and_archive_dates_fail(self):
        original = deepcopy(self.old)
        self.old['jobs'].append(deepcopy(self.old['jobs'][0]))
        with self.assertRaises(download.DownloadFailure):
            self.pure()
        self.old = deepcopy(original)
        self.old['jobs'][1]['target_relative'] = self.old['jobs'][0]['target_relative']
        with self.assertRaises(download.DownloadFailure):
            self.pure()
        self.old = deepcopy(original)
        duplicated = deepcopy(self.old['jobs'][0])
        duplicated.update(id='cams_duplicate_archive', target_relative='cams/archive/duplicate.grib')
        self.old['jobs'].append(duplicated)
        with self.assertRaisesRegex(annual.AnnualBatchError, 'overlapping_source_archive_dates'):
            self.pure()

    def test_existing_manifest_validator_and_root_contract(self):
        with patch.object(annual, 'validate_manifest', wraps=download.validate_manifest) as validator:
            self.pure()
        self.assertEqual(validator.call_count, 4)
        self.old['output_root'] = str(self.folder / 'another-root')
        with self.assertRaisesRegex(annual.AnnualBatchError, 'output_root_disagrees'):
            self.build()

    def test_cli_success_and_safe_error(self):
        out, err = io.StringIO(), io.StringIO()
        args = ['--input-manifest', str(self.input), '--output-manifest', str(self.output),
                '--output-root', str(self.root)]
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(annual.main(args), 0)
        self.assertEqual(json.loads(out.getvalue())['state'], 'planned')
        with redirect_stderr(err):
            self.assertEqual(annual.main(args), 1)
        self.assertEqual(json.loads(err.getvalue())['error_code'], 'output_manifest_already_exists')

    def test_realistic_current_manifest_transform_is_snapshot_independent(self):
        source = PROJECT / 'config/subdaily_download_plan_batch_trial_v1.json'
        if not source.exists():
            self.skipTest('Historical project plan is unavailable')
        old_bytes = source.read_bytes()  # Metadata only, no live state or data files.
        self.old = json.loads(old_bytes)
        self.old['output_root'] = str(self.root)
        protected = {}
        for ds in annual.DATASETS:
            selected = [j for j in self.old['jobs'] if j['dataset'] == ds and j.get('phase') == 'archive'][:3]
            for job in selected:
                protected[annual._identity(job)] = ['state']
        result = self.pure(protected)
        self.assertLess(len(result['jobs']), len(self.old['jobs']))
        self.assertEqual(result['batch_trial'], self.old['batch_trial'])
        old = {annual._identity(j): j for j in self.old['jobs']}
        new = {annual._identity(j): j for j in result['jobs']}
        removed = {annual._identity(j) for r in result['annual_batching']['merged_batches']
                   for j in r['replaced_job_dicts']}
        for key, job in old.items():
            if key not in removed:
                self.assertEqual(annual._canonical(job), annual._canonical(new[key]))
        for ds in annual.DATASETS:
            old_dates = [d for j in old.values() if j['dataset'] == ds and j.get('phase', '').startswith('archive')
                         for d in j['expected_dates']]
            new_dates = [d for j in new.values() if j['dataset'] == ds and j.get('phase', '').startswith('archive')
                         for d in j['expected_dates']]
            self.assertEqual(sorted(old_dates), sorted(new_dates))
            self.assertEqual(len(new_dates), len(set(new_dates)))
        for job in result['jobs']:
            if job.get('phase') == 'archive_batch':
                self.assertLessEqual(annual._fields(job), annual.FIELD_LIMITS[job['dataset']])
        self.assertEqual(source.read_bytes(), old_bytes)


if __name__ == '__main__':
    unittest.main()
