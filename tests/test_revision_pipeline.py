import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('revision_pipeline', Path(__file__).resolve().parents[1]/'scripts/run_revision_pipeline.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PipelineBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {'phase_years': {'development': [2003, 2016], 'tuning': [2017, 2019]}}
        self.manifest = {'development_dates': ['2003-02-07'], 'tuning_cases': [
            {'target_date': '2017-03-11', 'donor_date': '2017-03-04'}]}

    def test_calendar_never_opens_final_or_calibration_year(self):
        for bad in ['2020-01-01', '2022-01-01']:
            self.manifest['tuning_cases'][0]['donor_date'] = bad
            with self.assertRaises(ValueError):
                module.selected_dates(self.manifest, self.protocol)

    def test_train_tuning_leak_and_self_donor_rejected(self):
        self.manifest['development_dates'] = ['2017-03-11']
        with self.assertRaises(ValueError):
            module.selected_dates(self.manifest, self.protocol)
        self.manifest['development_dates'] = ['2003-02-07']
        self.manifest['tuning_cases'][0]['donor_date'] = '2017-03-11'
        with self.assertRaises(ValueError):
            module.selected_dates(self.manifest, self.protocol)

    def test_authorized_manifest_is_sorted_and_exact(self):
        self.assertEqual(module.selected_dates(self.manifest, self.protocol),
                         ['2003-02-07', '2017-03-04', '2017-03-11'])


if __name__ == '__main__':
    unittest.main()
