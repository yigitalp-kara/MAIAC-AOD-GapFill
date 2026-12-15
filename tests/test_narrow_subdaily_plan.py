"""Pure migration fixtures and temporary JSON states; no remote calls or raw data."""

from copy import deepcopy
from datetime import date
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.download_subdaily_predictors import job_hash
from scripts.narrow_subdaily_plan import make_narrow_manifest, main, read_states
from scripts.plan_subdaily_downloads import make_job


PROJECT = Path(__file__).resolve().parents[1]


class NarrowPlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=PROJECT / 'tests')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.old = {
            'manifest_version': 1, 'period': ['2003-01-01', '2003-12-31'],
            'output_root': str(self.root / 'downloads'), 'jobs': [],
            'pilot_duplicate_policy': 'Pilot and archive overlap intentionally; choose one source',
        }
        for dataset in ['cams', 'era5']:
            self.old['jobs'].append(make_job(dataset, ['2003-01-01'], 'pilot', '2003-01-01'))
            self.old['jobs'].append(make_job(dataset, ['2003-02-01', '2003-02-02'], 'archive', '2003-02'))
        self.audit = {
            'status': 'complete',
            'coverage': {'start_date': '2003-01-01', 'end_date': '2003-12-31',
                         'selected_files': 100, 'files_scanned': 100, 'files_ok': 100,
                         'errors': 0, 'scientific_array_reads': 0, 'available_dates': 365,
                         'missing_dates': [], 'expected_calendar_days': 365},
            'required_hours': {'cams': ['06:00', '09:00', '12:00', '15:00', '18:00'],
                               'era5': ['06:00', '07:00', '08:00', '09:00', '10:00', '11:00', '12:00',
                                        '13:00', '14:00', '15:00', '16:00', '17:00']},
            'per_month': {'2003-01': {'cams': ['09:00', '12:00', '15:00'],
                                      'era5': ['09:00', '10:00', '11:00', '12:00', '13:00']}},
            'required_date_range': {'cams': ['2003-01-01', '2003-12-31'],
                                    'era5': ['2003-01-01', '2003-12-31']},
        }

    def state(self, job, name='complete', **extra):
        value = {'job_id': job['id'], 'dataset': job['dataset'], 'target_relative': job['target_relative'],
                 'job_sha256': job_hash(job), 'state': name, 'request_id': None}
        if name == 'complete':
            value['sha256'] = 'a' * 64
        value.update(extra)
        return value

    def test_completed_and_submitted_wide_jobs_preserved_byte_for_byte(self):
        completed, submitted = self.old['jobs'][:2]
        states = {(completed['dataset'], completed['id']): self.state(completed, request_id='completed-remote-id'),
                  (submitted['dataset'], submitted['id']): self.state(submitted, 'running', request_id='running-remote-id')}
        untouched = deepcopy(self.old)
        narrowed = make_narrow_manifest(self.old, self.audit, states)
        for index in [0, 1]:
            self.assertEqual(narrowed['jobs'][index], self.old['jobs'][index])
            self.assertEqual(job_hash(narrowed['jobs'][index]), job_hash(self.old['jobs'][index]))
        self.assertEqual(self.old, untouched)
        self.assertEqual(narrowed['migration']['jobs_retained_intact'], 2)
        self.assertEqual(narrowed['migration']['records'][1]['request_id'], 'running-remote-id')
        self.assertEqual(narrowed['jobs'][2]['expected_hours'], self.audit['per_month']['2003-01']['era5'])
        self.assertEqual(narrowed['jobs'][2]['request']['time'], narrowed['jobs'][2]['expected_hours'])
        self.assertNotEqual(narrowed['jobs'][2]['id'], self.old['jobs'][2]['id'])
        self.assertIn('/narrow_', narrowed['jobs'][2]['target_relative'])
        self.assertEqual(narrowed['jobs'][2]['expected_dates'], self.old['jobs'][2]['expected_dates'])

    def test_month_year_global_resolution_is_explicit(self):
        self.audit['per_year'] = {'2003': {'cams': ['06:00', '09:00', '12:00', '15:00']}}
        result = make_narrow_manifest(self.old, self.audit, {})
        records = result['migration']['records']
        self.assertEqual(records[0]['hour_resolution_by_month'], {'2003-01': 'month'})
        self.assertEqual(records[1]['hour_resolution_by_month'], {'2003-02': 'year'})
        self.assertEqual(records[3]['hour_resolution_by_month'], {'2003-02': 'global'})
        self.assertEqual(result['jobs'][1]['expected_hours'], self.audit['per_year']['2003']['cams'])

    def test_partial_incomplete_or_value_reading_audit_rejected(self):
        for key, value in [('status', 'partial'), ('files_scanned', 99), ('files_ok', 99),
                           ('errors', 1), ('scientific_array_reads', 1), ('missing_dates', ['2003-05-01']),
                           ('available_dates', 364), ('expected_calendar_days', 366)]:
            audit = deepcopy(self.audit)
            if key == 'status':
                audit[key] = value
            else:
                audit['coverage'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                make_narrow_manifest(self.old, audit, {})

    def test_out_of_period_utc_boundary_support_fails_instead_of_clipping(self):
        for dataset, required in [('cams', ['2002-12-31', '2003-12-31']),
                                  ('era5', ['2003-01-01', '2004-01-01'])]:
            audit = deepcopy(self.audit)
            audit['required_date_range'][dataset] = required
            with self.subTest(dataset=dataset), self.assertRaisesRegex(ValueError, 'outside the acquisition period'):
                make_narrow_manifest(self.old, audit, {})

    def test_empty_missing_and_unsupported_hours_fail(self):
        for hours in [[], ['08:00'], ['09:00', '09:00'], ['24:00']]:
            audit = deepcopy(self.audit)
            audit['per_month']['2003-01']['cams'] = hours
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                make_narrow_manifest(self.old, audit, {})

    def test_uncertain_submission_is_not_replaced_by_a_new_request(self):
        job = self.old['jobs'][0]
        for state_name in ['submitting', 'submission_uncertain']:
            states = {(job['dataset'], job['id']): self.state(job, state_name)}
            with self.subTest(state=state_name), self.assertRaisesRegex(ValueError, 'manual recovery'):
                make_narrow_manifest(self.old, self.audit, states)

    def test_failed_request_with_known_id_reused_and_auth_rejection_can_narrow(self):
        first, second = self.old['jobs'][:2]
        states = {(first['dataset'], first['id']): self.state(first, 'failed', request_id='already-submitted'),
                  (second['dataset'], second['id']): self.state(second, 'failed', error_code='authentication_required')}
        result = make_narrow_manifest(self.old, self.audit, states)
        self.assertEqual(result['jobs'][0], first)
        self.assertNotEqual(result['jobs'][1]['id'], second['id'])

    def test_state_hash_mismatch_and_unknown_outcome_fail(self):
        job = self.old['jobs'][0]
        for state in [self.state(job, job_sha256='b'*64), self.state(job, 'failed', error_code='operation_failed')]:
            with self.assertRaises(ValueError):
                make_narrow_manifest(self.old, self.audit, {(job['dataset'], job['id']): state})

    def test_validated_part_identity_is_retained(self):
        job = self.old['jobs'][0]
        result = make_narrow_manifest(self.old, self.audit,
                                     {(job['dataset'], job['id']): self.state(job, 'validated_part', sha256='c'*64)})
        self.assertEqual(result['jobs'][0], job)

    def test_untracked_file_blocks_migration_without_opening_values(self):
        target = Path(self.old['output_root']) / self.old['jobs'][0]['target_relative']
        target.parent.mkdir(parents=True)
        target.write_bytes(b'original predictor file')
        with self.assertRaisesRegex(ValueError, 'Untracked'):
            read_states(self.old)
        self.assertEqual(target.read_bytes(), b'original predictor file')

    def test_cli_writes_only_new_manifest_and_keeps_original_states_unchanged(self):
        old_path, audit_path, new_path = [self.root / name for name in ['old.json', 'audit.json', 'new.json']]
        old_path.write_text(json.dumps(self.old))
        audit_path.write_text(json.dumps(self.audit))
        job = self.old['jobs'][0]
        state_path = Path(self.old['output_root']) / '.download_state' / job['dataset'] / f'{job["id"]}.json'
        state_path.parent.mkdir(parents=True)
        state_path.write_text(json.dumps(self.state(job, 'running', request_id='retained-id')))
        originals = {path: path.read_bytes() for path in [old_path, audit_path, state_path]}
        args = ['--old-manifest', str(old_path), '--audit-summary', str(audit_path), '--output-manifest', str(new_path)]
        with patch('scripts.download_subdaily_predictors.CDSBackend', side_effect=AssertionError('No network')):
            self.assertEqual(main(args), 0)
        result = json.loads(new_path.read_text())
        self.assertEqual(result['jobs'][0], job)
        self.assertEqual(result['migration']['jobs_new_identity'], 3)
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)
        with self.assertRaises(FileExistsError):
            main(args)

    def test_active_downloader_blocks_migration_without_changing_lock_file(self):
        old_path, audit_path, new_path = [self.root / name for name in ['old.json', 'audit.json', 'new.json']]
        old_path.write_text(json.dumps(self.old))
        audit_path.write_text(json.dumps(self.audit))
        lock_path = Path(self.old['output_root']) / '.download_cams.lock'
        lock_path.parent.mkdir(parents=True)
        lock_path.write_text('unchanged lock content')
        with lock_path.open('r') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'Stop both downloaders'):
                main(['--old-manifest', str(old_path), '--audit-summary', str(audit_path), '--output-manifest', str(new_path)])
        self.assertFalse(new_path.exists())
        self.assertEqual(lock_path.read_text(), 'unchanged lock content')


if __name__ == '__main__':
    unittest.main()
