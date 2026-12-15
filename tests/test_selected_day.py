import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from selected_day_inputs import model_inputs, predictor_jobs, tile_candidates


class SelectedDayTests(unittest.TestCase):
    def test_uses_latest_registered_tile_on_the_selected_date(self):
        day = date(2022, 3, 18)
        names = [
            'MCD19A2.A2022077.h15v05.061.2024230042714.hdf',
            'MCD19A2.A2022077.h15v05.061.2024099030900.hdf',
            'MCD19A2.A2022077.h15v04.061.2024230042714.hdf',
            'MCD19A2.A2022078.h15v05.061.2024230042714.hdf',
        ]
        self.assertEqual(tile_candidates(names, day, ['h15v05']), {'h15v05': names[0]})

    def test_reanalysis_hours_preserve_the_archive_reference_clock(self):
        for year, end in ((2022, '17:00'), (2024, '18:00')):
            jobs = predictor_jobs(date(year, 3, 18), [])
            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[1]['expected_hours'][-1], end)
            self.assertIn('12:00', jobs[1]['request']['time'])
            self.assertEqual(jobs[0]['request']['area'], [51, -30.75, 9, 70.5])
            self.assertEqual(jobs[1]['request']['area'], [50, -30, 10, 70])

    def test_adds_adjacent_utc_day_only_for_a_needed_interpolation_bracket(self):
        jobs = predictor_jobs(date(2023, 12, 31), ['20233652330A'])
        lookup = {(j['dataset'], j['expected_dates'][0]): j['expected_hours'] for j in jobs}
        self.assertIn('21:00', lookup['cams', '2023-12-31'])
        self.assertIn('23:00', lookup['era5', '2023-12-31'])
        self.assertEqual(lookup['cams', '2024-01-01'], ['00:00'])
        self.assertEqual(lookup['era5', '2024-01-01'], ['00:00'])

    def test_checks_the_downloaded_model_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            bad = directory / 'selected_residual_rf.joblib'
            bad.write_bytes(b'other model')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                model_inputs({'files': {bad.name: 'a' * 64}}, directory, False)


if __name__ == '__main__':
    unittest.main()
