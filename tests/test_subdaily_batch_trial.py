"""Offline plan migration tests; no credentials, scientific arrays or API calls."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from datetime import date, timedelta
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import download_subdaily_predictors as download
from scripts import plan_subdaily_batch_trial as trial
from scripts.plan_subdaily_downloads import make_manifest


PROJECT = Path(__file__).resolve().parents[1]


class SubdailyBatchTrialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=PROJECT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.root = self.folder / 'data'
        self.root.mkdir()
        self.input = self.folder / 'original.json'
        self.output = self.folder / 'batch_trial.json'
        self.old = make_manifest([f'2003-01-{d:02d}' for d in range(1, 30)])
        self.old['output_root'] = str(self.root)
        self.ids = [f'cams_archive_2009-{m:02d}' for m in [2, 3, 4]]
        self.write_source()

    def write_source(self):
        self.input.write_text(json.dumps(self.old, indent=2) + '\n')

    def source_hash(self):
        return hashlib.sha256(self.input.read_bytes()).hexdigest()

    def pure(self, ids=None):
        return trial.make_batch_manifest(self.old, self.ids if ids is None else ids,
                                         self.source_hash(), self.root)

    def build(self):
        return trial.build_trial_plan(self.input, self.output, self.root, 'cams', self.ids)

    def source_job(self, position=0):
        return next(j for j in self.old['jobs'] if j['id'] == self.ids[position])

    def state_path(self, job=None):
        job = self.source_job() if job is None else job
        return self.root / '.download_state' / job['dataset'] / (job['id'] + '.json')

    def test_exact_coverage_608_jobs_and_all_other_dictionaries_unchanged(self):
        original_bytes = self.input.read_bytes()
        snapshot = deepcopy(self.old)
        with patch.object(download, 'CDSBackend', side_effect=AssertionError('No API')):
            result = self.build()
        planned = json.loads(self.output.read_text())
        self.assertEqual(result['jobs'], 608)
        self.assertEqual(result['job_counts'], {'cams': 303, 'era5': 305})
        self.assertEqual(planned['batch_trial']['trials_count'], 1)
        self.assertEqual(planned['batch_trial']['source_manifest_sha256'], self.source_hash())
        self.assertEqual(self.input.read_bytes(), original_bytes)
        self.assertEqual(self.old, snapshot)
        after = {(j['dataset'], j['id']): j for j in planned['jobs']}
        for original in self.old['jobs']:
            if original['id'] in self.ids:
                self.assertNotIn(('cams', original['id']), after)
            else:
                retained = after[(original['dataset'], original['id'])]
                self.assertEqual(download.job_hash(retained), download.job_hash(original))
                self.assertEqual(trial._canonical(retained), trial._canonical(original))
        merged = after[('cams', result['merged_job_id'])]
        self.assertEqual(merged['request']['date'], ['2009-02-01/2009-04-30'])
        start = date(2009, 2, 1)
        self.assertEqual(merged['expected_dates'], [(start + timedelta(days=n)).isoformat() for n in range(89)])
        self.assertEqual(merged['request']['time'], self.source_job()['request']['time'])
        self.assertIn('/archive_batch_trial/', merged['target_relative'])
        self.assertEqual(planned['batch_trial']['replaced_job_dicts'], [self.source_job(i) for i in range(3)])
        self.assertEqual(planned['batch_trial']['coverage']['extra_date_hour_parameter_combinations'], 0)
        self.assertEqual(planned['batch_trial']['coverage']['source_message_count'],
                         planned['batch_trial']['coverage']['merged_message_count'])

    def test_leap_february_and_year_boundary_are_exact(self):
        for ids, expected_n, expected_range, leap in [
                ([f'cams_archive_2004-{m:02d}' for m in [1, 2, 3]], 91, '2004-01-01/2004-03-31', True),
                (['cams_archive_2003-11', 'cams_archive_2003-12', 'cams_archive_2004-01'], 92,
                 '2003-11-01/2004-01-31', False)]:
            with self.subTest(ids=ids):
                _, _, merged = self.pure(list(reversed(ids)))
                self.assertEqual(len(merged['expected_dates']), expected_n)
                self.assertEqual(merged['request']['date'], [expected_range])
                self.assertEqual('2004-02-29' in merged['expected_dates'], leap)

    def test_existing_manifest_validator_is_used_for_input_and_output(self):
        with patch.object(trial, 'validate_manifest', wraps=download.validate_manifest) as validator:
            result, _, _ = self.pure()
        self.assertEqual(validator.call_count, 4)  # Two datasets, before and after migration.
        self.assertEqual(len(download.validate_manifest(result, 'cams', self.root)), 303)
        self.assertEqual(len(download.validate_manifest(result, 'era5', self.root)), 305)

    def test_rejects_nonconsecutive_incomplete_pilot_or_repeated_selection(self):
        for ids in [self.ids[:2], [self.ids[0]] * 3,
                    ['cams_archive_2009-02', 'cams_archive_2009-04', 'cams_archive_2009-05'],
                    ['cams_pilot_2003-01-01', *self.ids[1:]],
                    ['era5_archive_2009-02', *self.ids[1:]]]:
            with self.subTest(ids=ids), self.assertRaises(trial.BatchTrialError):
                self.pure(ids)
        self.source_job()['expected_dates'].pop()
        with self.assertRaisesRegex(trial.BatchTrialError, 'complete_calendar_month'):
            self.pure()

    def test_rejects_incompatible_hours_parameters_grid_and_request_fields(self):
        original = deepcopy(self.old)
        mutations = [
            lambda j: (j.update(expected_hours=['00:00']), j['request'].update(time=['00:00'])),
            lambda j: j.update(expected_param_ids=j['expected_param_ids'][:-1]),
            lambda j: j['expected_grid'].update(Ni=137),
            lambda j: j['request'].update(variable=j['request']['variable'][:-1]),
            lambda j: j['request'].update(area=[50, -30, 10, 70]),
            lambda j: j['request'].update(data_format='netcdf'),
        ]
        for change in mutations:
            self.old = deepcopy(original)
            change(self.source_job(1))
            with self.subTest(change=change), self.assertRaisesRegex(trial.BatchTrialError, 'incompatible'):
                self.pure()

    def test_request_date_and_hour_expectations_must_agree(self):
        self.source_job()['request']['date'] = ['2009-02-01/2009-03-31']
        with self.assertRaisesRegex(trial.BatchTrialError, 'source_request_dates'):
            self.pure()
        self.source_job()['request']['date'] = ['2009-02-01/2009-02-28']
        self.source_job()['request']['time'] = ['00:00']
        with self.assertRaisesRegex(trial.BatchTrialError, 'source_request_hours'):
            self.pure()

    def test_any_state_including_empty_uncertain_or_failed_is_rejected_without_changes(self):
        state = self.state_path()
        state.parent.mkdir(parents=True)
        for content in ['{}', 'not-json', '{"state":"submission_uncertain"}',
                        '{"state":"failed","error_code":"insufficient_disk"}',
                        '{"state":"submitted","request_id":"existing-id"}']:
            state.write_text(content)
            with self.subTest(content=content), self.assertRaisesRegex(trial.BatchTrialError, 'existing_state'):
                self.build()
            self.assertEqual(state.read_text(), content)
            self.assertFalse(self.output.exists())
        state.unlink()
        self.assertEqual(self.build()['jobs'], 608)

    def test_target_partial_and_dangling_symlink_are_rejected(self):
        target = self.root / self.source_job()['target_relative']
        target.parent.mkdir(parents=True)
        for path in [target, target.with_name(target.name + '.part')]:
            path.write_bytes(b'preserve')
            with self.subTest(path=path), self.assertRaisesRegex(trial.BatchTrialError, 'existing_state'):
                self.build()
            self.assertEqual(path.read_bytes(), b'preserve')
            path.unlink()
        target.symlink_to(self.root / 'nonexistent')
        with self.assertRaisesRegex(trial.BatchTrialError, 'existing_state'):
            self.build()

    def test_merged_job_state_is_also_protected(self):
        _, _, merged = self.pure()
        state = self.state_path(merged)
        state.parent.mkdir(parents=True)
        state.write_text('{"request_id":"do-not-replace"}')
        with self.assertRaisesRegex(trial.BatchTrialError, 'existing_state'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_dataset_lock_rejects_live_downloader_and_is_held_through_publication(self):
        lock_path = self.root / '.download_cams.lock'
        with lock_path.open('a+') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(trial.BatchTrialError, 'dataset_already_running'):
                self.build()
        self.assertFalse(self.output.exists())
        real_publish = trial._publish_exclusive
        def verify_lock(path, encoded):
            with lock_path.open('a+') as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            real_publish(path, encoded)
        with patch.object(trial, '_publish_exclusive', side_effect=verify_lock):
            self.build()
        with lock_path.open('a+') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Released only after publication.

    def test_output_no_clobber_even_if_created_during_publication(self):
        self.output.write_text('original-output')
        with self.assertRaisesRegex(trial.BatchTrialError, 'output_manifest_already_exists'):
            self.build()
        self.assertEqual(self.output.read_text(), 'original-output')
        self.output.unlink()
        real_publish = trial._publish_exclusive
        def racing_publish(path, encoded):
            path.write_text('racing-output')
            real_publish(path, encoded)
        with patch.object(trial, '_publish_exclusive', side_effect=racing_publish):
            with self.assertRaises(FileExistsError):
                self.build()
        self.assertEqual(self.output.read_text(), 'racing-output')
        self.assertEqual(list(self.folder.glob('.*.tmp')), [])

    def test_duplicate_original_job_or_target_rejected(self):
        original = deepcopy(self.old)
        self.old['jobs'].append(deepcopy(self.source_job()))
        with self.assertRaisesRegex(download.DownloadFailure, 'duplicate_job_identity'):
            self.pure()
        self.old = original
        self.source_job(1)['target_relative'] = self.source_job()['target_relative']
        with self.assertRaisesRegex(download.DownloadFailure, 'duplicate_target_path'):
            self.pure()

    def test_repeat_trial_and_wrong_output_root_or_dataset_are_rejected(self):
        result, _, _ = self.pure()
        with self.assertRaisesRegex(trial.BatchTrialError, 'only_one_batch_trial'):
            trial.make_batch_manifest(result, self.ids, self.source_hash(), self.root)
        other_root = self.folder / 'another-data'
        other_root.mkdir()
        with self.assertRaisesRegex(trial.BatchTrialError, 'output_root_disagrees'):
            trial.build_trial_plan(self.input, self.output, other_root, 'cams', self.ids)
        with self.assertRaisesRegex(trial.BatchTrialError, 'cams_only'):
            trial.build_trial_plan(self.input, self.output, self.root, 'era5', self.ids)

    def test_cli_creates_plan_once_and_missing_job_fails_without_output(self):
        args = ['--input-manifest', str(self.input), '--output-manifest', str(self.output),
                '--output-root', str(self.root), '--dataset', 'cams']
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(trial.main(args + ['--job-id', self.ids[0]]), 1)
            self.assertFalse(self.output.exists())
            self.assertEqual(trial.main(args + [a for job_id in self.ids for a in ['--job-id', job_id]]), 0)


if __name__ == '__main__':
    unittest.main()
