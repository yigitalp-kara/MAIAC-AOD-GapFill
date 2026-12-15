"""Local GRIB fixtures and fake API jobs; never contact CDS/ADS in tests."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import fcntl
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import eccodes
import requests

from scripts import download_subdaily_predictors as download


PROJECT = Path(__file__).resolve().parents[1]
SECRET = 'token-never-print-123'
SECRET_URL = 'https://secret.example/download?token=' + SECRET


class FakeBackend:
    def __init__(self, source):
        self.source = source
        self.submissions, self.reattachments, self.downloads = 0, 0, 0
        self.remote = SimpleNamespace(request_id='request-123')
        self.statuses = ['successful']
        self.submit_error = None

    def submit(self, request):
        self.submissions += 1
        if self.submit_error:
            raise self.submit_error
        return self.remote

    def resume(self, request_id):
        assert request_id == self.remote.request_id
        self.reattachments += 1
        return self.remote

    def status(self, remote):
        value = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(value, BaseException):
            raise value
        return value

    def download(self, remote, target):
        self.downloads += 1
        shutil.copyfile(self.source, target)

    def failure(self, remote):
        raise RuntimeError('Unaccepted licence: ' + SECRET_URL)


class SubdailyDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=PROJECT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'output'
        self.output.mkdir()
        self.job = {
            'id': 'pilot_2003_02', 'dataset': 'cams',
            'request': {'date': ['2003-02-07'], 'time': ['00:00', '03:00'], 'variable': ['temperature']},
            'expected_dates': ['2003-02-07'], 'expected_hours': ['00:00', '03:00'],
            'expected_param_ids': [130],
            'expected_grid': {'gridType': 'regular_ll', 'Ni': 2, 'Nj': 2,
                              'latitudeOfFirstGridPointInDegrees': 1., 'longitudeOfFirstGridPointInDegrees': 0.},
            'target_relative': 'cams/pilot.grib',
        }
        self.source = self.root / 'fixture.grib'
        self.make_grib(self.source)
        self.backend = FakeBackend(self.source)

    def make_grib(self, path, coordinates=None):
        coordinates = [('20030207', 0, 130), ('20030207', 300, 130)] if coordinates is None else coordinates
        with Path(path).open('wb') as stream:
            for day, hour, parameter in coordinates:
                message = eccodes.codes_grib_new_from_samples('regular_ll_sfc_grib2')
                try:
                    for key, value in {'Ni': 2, 'Nj': 2, 'latitudeOfFirstGridPointInDegrees': 1.,
                                       'longitudeOfFirstGridPointInDegrees': 0., 'latitudeOfLastGridPointInDegrees': 0.,
                                       'longitudeOfLastGridPointInDegrees': 1., 'iDirectionIncrementInDegrees': 1.,
                                       'jDirectionIncrementInDegrees': 1., 'dataDate': int(day), 'dataTime': hour,
                                       'forecastTime': 0, 'paramId': parameter}.items():
                        eccodes.codes_set(message, key, value)
                    eccodes.codes_set_values(message, [1., 2., 3., 4.])
                    eccodes.codes_write(message, stream)
                finally:
                    eccodes.codes_release(message)

    def factory(self, dataset):
        self.assertIn(dataset, download.SERVICES)
        return self.backend

    def state(self):
        return json.loads((self.output / '.download_state/cams/pilot_2003_02.json').read_text())

    def run_job(self, **kwargs):
        return download.run_job(self.job, self.output, self.factory, sleep=lambda _: None, **kwargs)

    def test_manifest_allows_only_unique_safe_targets_and_expectations(self):
        result = download.validate_manifest({'jobs': [self.job]}, 'cams', self.output)
        self.assertEqual(result, [self.job])
        for target in ['../baseline.grib', '/tmp/out.grib', '.download_state/file.grib', 'file.zip']:
            with self.subTest(target=target):
                job = {**self.job, 'target_relative': target}
                with self.assertRaises(download.DownloadFailure):
                    download.validate_manifest({'jobs': [job]}, 'cams', self.output)
        for key, value in [('expected_hours', ['24:00']), ('expected_param_ids', [130, 130]),
                           ('expected_dates', ['2003-2-7']), ('expected_grid', {'unsupported': 1})]:
            with self.subTest(key=key):
                with self.assertRaises(download.DownloadFailure):
                    download.validate_manifest({'jobs': [{**self.job, key: value}]}, 'cams', self.output)
        with self.assertRaisesRegex(download.DownloadFailure, 'duplicate_job_identity'):
            download.validate_manifest({'jobs': [self.job, self.job]}, 'cams', self.output)
        with self.assertRaisesRegex(download.DownloadFailure, 'forbidden_request'):
            download.validate_manifest({'jobs': [{**self.job, 'request': {'url': SECRET_URL}}]}, 'cams', self.output)

    def test_credentials_ads_priority_cds_fallback_and_ignored_rc_endpoint(self):
        (self.root / '.cdsapirc').write_text('url: https://wrong.example/api\nkey: 123:' + SECRET + '\n')
        self.assertEqual(download.read_credential('cams', self.root), SECRET)
        self.assertEqual(download.read_credential('era5', self.root), SECRET)
        (self.root / '.adsapirc').write_text('key: ads-' + SECRET + '\n')
        self.assertEqual(download.read_credential('cams', self.root), 'ads-' + SECRET)
        self.assertEqual(download.read_credential('era5', self.root), SECRET)

    def test_backend_uses_fixed_endpoint_verification_and_async_submit(self):
        for dataset, (endpoint, _) in download.SERVICES.items():
            client = Mock(return_value=SimpleNamespace(client=SimpleNamespace(get_remote=lambda _: None)))
            with patch.dict('sys.modules', {'cdsapi': SimpleNamespace(Client=client)}), patch.object(download, 'read_credential', return_value=SECRET):
                download.CDSBackend(dataset)
                kwargs = client.call_args.kwargs
                self.assertEqual(kwargs['url'], endpoint)
                self.assertEqual(kwargs['key'], SECRET)
                self.assertTrue(kwargs['verify'])
                self.assertFalse(kwargs['wait_until_complete'])
                self.assertFalse(kwargs['delete'])
                self.assertFalse(kwargs['progress'])

    def test_real_grib_metadata_count_grid_and_hash_checked(self):
        summary = download.validate_grib(self.source, self.job)
        self.assertEqual(summary['message_count'], 2)
        self.assertEqual(summary['parameter_metadata']['130']['reference_hours'], ['00:00', '03:00'])
        self.assertEqual(summary['parameter_metadata']['130']['valid_hours'], ['00:00', '03:00'])
        self.assertEqual(summary['parameter_metadata']['130']['stepType'], ['instant'])
        self.assertEqual(summary['parameter_metadata']['130']['units'], ['K'])
        state = self.run_job()
        target = self.output / self.job['target_relative']
        self.assertEqual(state['state'], 'complete')
        self.assertEqual(state['sha256'], download.sha256(target))
        self.assertFalse(target.with_name(target.name + '.part').exists())
        self.assertEqual(self.backend.submissions, 1)
        self.assertEqual(self.state()['request_id'], 'request-123')

    def test_invalid_grib_date_hour_parameter_duplicates_and_missing(self):
        fixtures = [
            [('20030208', 0, 130), ('20030207', 300, 130)],
            [('20030207', 600, 130), ('20030207', 300, 130)],
            [('20030207', 0, 131), ('20030207', 300, 130)],
            [('20030207', 0, 130), ('20030207', 0, 130)],
            [('20030207', 0, 130)],
        ]
        for index, coordinates in enumerate(fixtures):
            with self.subTest(index=index):
                self.make_grib(self.source, coordinates)
                with self.assertRaises(download.DownloadFailure):
                    download.validate_grib(self.source, self.job)
        self.make_grib(self.source)
        wrong = deepcopy(self.job)
        wrong['expected_grid']['Ni'] = 3
        with self.assertRaisesRegex(download.DownloadFailure, 'grid_metadata_mismatch'):
            download.validate_grib(self.source, wrong)
        with self.source.open('ab') as stream:
            stream.write(b'junk')
        with self.assertRaisesRegex(download.DownloadFailure, 'unexpected_grib_trailing_bytes'):
            download.validate_grib(self.source, self.job)

    def test_existing_complete_target_requires_hash_and_does_not_contact_api(self):
        first = self.run_job()
        state = download.run_job(self.job, self.output, lambda _: self.fail('API must stay closed'))
        self.assertTrue(state['resume_verified'])
        self.assertEqual(state['phase_first_observed_utc'], first['phase_first_observed_utc'])
        self.assertFalse(state['timing_observation']['request_already_existed'])
        self.assertFalse(state['timing_observation']['artifact_already_existed'])
        target = self.output / self.job['target_relative']
        with target.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(download.DownloadFailure, 'published_checksum_mismatch'):
            self.run_job()
        self.assertEqual(self.backend.submissions, 1)

    def test_remote_request_id_reattaches_after_interrupted_queue(self):
        self.backend.statuses = ['accepted', KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_job()
        self.assertEqual(self.state()['request_id'], 'request-123')
        self.assertEqual(self.state()['state'], 'queued')
        initial_times = self.state()['phase_first_observed_utc']
        self.backend.statuses = ['successful']
        completed = self.run_job()
        self.assertEqual(self.backend.submissions, 1)
        self.assertEqual(self.backend.reattachments, 1)
        for phase, timestamp in initial_times.items():
            self.assertEqual(completed['phase_first_observed_utc'][phase], timestamp)
        for phase in ['reattached', 'downloading', 'validating', 'validated_part', 'complete']:
            self.assertIn(phase, completed['phase_first_observed_utc'])

    def test_legacy_state_timing_is_marked_as_partial_history(self):
        self.backend.statuses = ['accepted', KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_job()
        status_path = self.output / '.download_state/cams/pilot_2003_02.json'
        legacy = self.state()
        legacy.pop('phase_first_observed_utc')
        legacy.pop('timing_observation')
        status_path.write_text(json.dumps(legacy))
        self.backend.statuses = ['successful']
        state = self.run_job()
        self.assertTrue(state['timing_observation']['request_already_existed'])
        self.assertNotIn('submitting', state['phase_first_observed_utc'])
        self.assertEqual(self.backend.submissions, 1)

    def test_uncertain_submission_never_automatically_repeats(self):
        self.backend.submit_error = ConnectionError(SECRET_URL)
        with self.assertRaises(ConnectionError):
            self.run_job()
        self.assertEqual(self.state()['state'], 'submission_uncertain')
        with self.assertRaisesRegex(download.DownloadFailure, 'submission_uncertain_manual_recovery_required'):
            download.run_job(self.job, self.output, lambda _: self.fail('No second submission'))
        self.assertEqual(self.backend.submissions, 1)
        serialized = json.dumps(self.state())
        self.assertNotIn(SECRET, serialized)
        self.assertNotIn('secret.example', serialized)

    def test_http_401_and_403_fail_terminally_with_safe_reason(self):
        for status, expected in [(401, 'authentication_required'), (403, 'access_forbidden')]:
            with self.subTest(status=status):
                response = requests.Response()
                response.status_code = status
                self.backend.submit_error = requests.HTTPError(SECRET_URL, response=response)
                with self.assertRaises(requests.HTTPError):
                    self.run_job()
                self.assertEqual(self.state()['state'], 'failed')
                self.assertEqual(self.state()['error_code'], expected)
                self.assertEqual(self.state()['http_status'], status)
                self.assertNotIn(SECRET, json.dumps(self.state()))

    def test_rejected_remote_licence_has_clear_safe_code(self):
        self.backend.statuses = ['rejected']
        with self.assertRaises(RuntimeError):
            self.run_job()
        self.assertEqual(self.state()['error_code'], 'licence_acceptance_required')
        self.assertEqual(self.state()['request_id'], 'request-123')
        self.assertNotIn(SECRET, json.dumps(self.state()))

    def test_failed_validation_keeps_part_and_never_publishes(self):
        self.make_grib(self.source, [('20030207', 0, 130)])
        with self.assertRaisesRegex(download.DownloadFailure, 'incomplete_grib_coordinates'):
            self.run_job()
        target = self.output / self.job['target_relative']
        self.assertFalse(target.exists())
        self.assertTrue(target.with_name(target.name + '.part').exists())
        self.assertEqual(self.state()['state'], 'failed')

    def test_validated_part_recovers_without_downloading_again(self):
        with patch.object(download.os, 'link', side_effect=OSError('simulated publication interruption')):
            with self.assertRaises(OSError):
                self.run_job()
        self.assertIn('sha256', self.state())
        state = download.run_job(self.job, self.output, lambda _: self.fail('Validated part needs no API'))
        self.assertEqual(state['state'], 'complete')
        self.assertNotIn('error_code', state)
        self.assertEqual(self.backend.downloads, 1)

    def test_changed_identity_and_untracked_target_are_never_overwritten(self):
        self.run_job()
        self.job['expected_hours'] = ['00:00']
        with self.assertRaisesRegex(download.DownloadFailure, 'job_identity_changed'):
            self.run_job()
        untracked = {**self.job, 'id': 'untracked', 'target_relative': 'cams/untracked.grib'}
        target = self.output / untracked['target_relative']
        target.write_bytes(b'original')
        with self.assertRaisesRegex(download.DownloadFailure, 'untracked_existing_target'):
            download.run_job(untracked, self.output, self.factory)
        self.assertEqual(target.read_bytes(), b'original')

    def test_dataset_lock_blocks_same_dataset_but_not_other_dataset(self):
        era5 = {**self.job, 'id': 'era5', 'dataset': 'era5', 'target_relative': 'era5/pilot.grib'}
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'jobs': [self.job, era5]}))
        def cli(dataset):
            return ['--manifest', str(manifest), '--dataset', dataset, '--output-root', str(self.output)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with (self.output / '.download_cams.lock').open('a+') as lock, redirect_stdout(stdout), redirect_stderr(stderr):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(download.main(cli('cams'), backend_factory=self.factory), 1)
            self.assertFalse((self.output / 'status_cams.json').exists())
            self.assertEqual(download.main(cli('era5'), backend_factory=self.factory), 0)
        self.assertIn('dataset_already_running', stderr.getvalue())
        self.assertEqual(json.loads((self.output / 'status_era5.json').read_text())['state'], 'complete')

    def test_main_logs_neither_exception_text_nor_signed_url(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'jobs': [self.job]}))
        self.backend.submit_error = RuntimeError(SECRET_URL)
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = download.main(['--manifest', str(manifest), '--dataset', 'cams', '--output-root', str(self.output)],
                                   backend_factory=self.factory)
        self.assertEqual(status, 1)
        combined = stdout.getvalue() + stderr.getvalue() + (self.output / 'status_cams.json').read_text()
        self.assertNotIn(SECRET, combined)
        self.assertNotIn('secret.example', combined)
        self.assertIn('operation_failed', combined)

    def test_low_disk_stops_before_remote_submission(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'jobs': [self.job]}))
        with patch.object(download.shutil, 'disk_usage', return_value=SimpleNamespace(free=19 * 1024**3)), redirect_stderr(io.StringIO()):
            result = download.main(['--manifest', str(manifest), '--dataset', 'cams', '--output-root', str(self.output)],
                                   backend_factory=lambda _: self.fail('Low disk must prevent API access'))
        self.assertEqual(result, 1)
        self.assertEqual(json.loads((self.output / 'status_cams.json').read_text())['error_code'], 'insufficient_disk')

    def test_retry_is_bounded_exponential_and_never_logs_error_urls(self):
        operation = Mock(side_effect=requests.exceptions.ReadTimeout(SECRET_URL))
        sleep, output = Mock(), io.StringIO()
        with redirect_stdout(output), self.assertRaises(requests.exceptions.ReadTimeout):
            download.retry_read_only('status', operation, sleep=sleep)
        self.assertEqual(operation.call_count, 5)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10, 20, 30])
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([event['failed_attempt'] for event in events], [1, 2, 3, 4])
        self.assertTrue(all(event['operation'] == 'status' for event in events))
        self.assertNotIn(SECRET, output.getvalue())
        self.assertNotIn('secret.example', output.getvalue())
        self.assertEqual(events[0]['error_code'], 'network_failure')

    def test_retry_rejects_submit_and_terminal_errors_without_sleep(self):
        sleep, call = Mock(), Mock()
        with self.assertRaises(ValueError):
            download.retry_read_only('submit', call, sleep=sleep)
        call.assert_not_called()
        errors = [download.DownloadFailure('grid_metadata_mismatch'),
                  requests.exceptions.SSLError(SECRET_URL), OSError('disk full'),
                  RuntimeError('Please accept licence ' + SECRET_URL)]
        for status in [400, 401, 403, 404, 422, 501]:
            response = requests.Response()
            response.status_code = status
            errors.append(requests.HTTPError(SECRET_URL, response=response))
        for error in errors:
            for operation in ['resume', 'status', 'download']:
                with self.subTest(error=type(error).__name__, operation=operation):
                    call = Mock(side_effect=error)
                    with self.assertRaises(type(error)):
                        download.retry_read_only(operation, call, sleep=sleep)
                    self.assertEqual(call.call_count, 1)
        sleep.assert_not_called()

    def test_transient_http_reads_retry_and_recover(self):
        for status in [408, 429, 500, 502, 503, 504]:
            response = requests.Response()
            response.status_code = status
            call = Mock(side_effect=[requests.HTTPError(SECRET_URL, response=response), 'successful'])
            sleep = Mock()
            with self.subTest(status=status), redirect_stdout(io.StringIO()):
                self.assertEqual(download.retry_read_only('status', call, sleep=sleep), 'successful')
                self.assertEqual(call.call_count, 2)
                sleep.assert_called_once_with(5)

    def test_read_timeout_polling_recovers_on_same_remote_request(self):
        self.backend.statuses = [requests.exceptions.ReadTimeout(SECRET_URL), 'successful']
        with redirect_stdout(io.StringIO()):
            state = self.run_job()
        self.assertEqual(state['state'], 'complete')
        self.assertEqual(self.backend.submissions, 1)
        self.assertEqual(self.backend.downloads, 1)
        self.assertEqual(state['request_id'], 'request-123')

    def test_retry_resume_retains_existing_identity_without_another_post(self):
        self.backend.statuses = [KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_job()
        previous = self.state()
        self.backend.statuses = ['successful']
        with patch.object(self.backend, 'resume', side_effect=[requests.exceptions.ConnectionError(SECRET_URL), self.backend.remote]) as resume:
            with redirect_stdout(io.StringIO()):
                state = self.run_job()
        self.assertEqual(resume.call_count, 2)
        self.assertEqual(self.backend.submissions, 1)
        self.assertEqual(state['request_id'], previous['request_id'])
        self.assertEqual(state['job_sha256'], previous['job_sha256'])

    def test_interrupted_download_retries_before_validation_and_atomic_publish(self):
        target = self.output / self.job['target_relative']
        calls = []
        def transfer(remote, part):
            calls.append(remote.request_id)
            self.assertFalse(target.exists())
            if len(calls) == 1:
                part.write_bytes(b'partial transfer')
                raise requests.exceptions.ChunkedEncodingError(SECRET_URL)
            shutil.copyfile(self.source, part)
        with patch.object(self.backend, 'download', side_effect=transfer), redirect_stdout(io.StringIO()):
            state = self.run_job()
        self.assertEqual(calls, ['request-123', 'request-123'])
        self.assertEqual(self.backend.submissions, 1)
        self.assertEqual(state['state'], 'complete')
        self.assertEqual(state['sha256'], download.sha256(self.source))
        self.assertEqual(download.validate_grib(target, self.job)['message_count'], 2)

    def test_http502_submission_remains_uncertain_and_is_never_retried(self):
        response = requests.Response()
        response.status_code = 502
        self.backend.submit_error = requests.HTTPError(SECRET_URL, response=response)
        sleep = Mock()
        with self.assertRaises(requests.HTTPError):
            download.run_job(self.job, self.output, self.factory, sleep=sleep)
        self.assertEqual(self.backend.submissions, 1)
        sleep.assert_not_called()
        self.assertEqual(self.state()['state'], 'submission_uncertain')
        with self.assertRaisesRegex(download.DownloadFailure, 'submission_uncertain_manual_recovery_required'):
            download.run_job(self.job, self.output, lambda _: self.fail('Ambiguous POST must not repeat'), sleep=sleep)


if __name__ == '__main__':
    unittest.main()
