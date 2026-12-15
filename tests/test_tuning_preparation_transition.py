import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.revision.weather_donors import VARIABLES, match_donors, standardise
from src.revision import tuning_masks


class TuningTransitionTests(unittest.TestCase):
    def test_tuning_matching_uses_external_scale_without_refitting(self):
        rows = []
        for year, values in [(2017, [0., 0., 0., 0.]), (2018, [10., 0., 0., 0.]), (2019, [0., 1., 0., 0.])]:
            for day in [1, 2]:
                rows.append({'date': f'{year}-02-{day:02d}', 'phase': 'tuning',
                    'phase_eligible': True, 'N': 100, 'n': 10, **dict(zip(VARIABLES, values))})
        w = pd.DataFrame(rows)
        c = w[['date', 'phase', 'phase_eligible']]
        base = {'block_id': 'b', 'phase': 'tuning', 'target_start': '2017-02-01',
                'length': 2, 'candidate_count': 2}
        blocks = pd.DataFrame([{**base, 'kind': 'weather_candidate', 'rank': i, 'donor_start': f'{year}-02-01'}
            for i, year in enumerate([2018, 2019], 1)] +
            [{**base, 'kind': 'calendar', 'rank': 1, 'donor_start': '2019-02-01'}])
        scale = {'variables': VARIABLES, 'fit_phase': 'development', 'mean': [5., 0., 0., 0.],
                 'scale': [100., 1., 1., 1.], 'active': [True] * 4}
        original = copy.deepcopy(scale)
        settings = {'different_start_year': True, 'donor_season_distance_days': 28,
                    'calendar_donors_per_block': 1, 'weather_candidates_per_block': 2}
        scores, mapping, _ = match_donors(w, blocks, c, scale, settings, phase='tuning', selected_count=1)
        selected = scores[scores.selected_rank > 0].iloc[0]
        self.assertEqual(selected.donor_start, '2018-02-01')
        self.assertAlmostEqual(selected.score, .0025)
        self.assertEqual(mapping[mapping.arm == 'weather'].donor_date.tolist(), ['2018-02-01', '2018-02-02'])
        self.assertAlmostEqual(standardise(w, scale)['z_' + VARIABLES[0]].iloc[0], -.05)
        self.assertEqual(scale, original)

    def test_phase_guards_reject_calibration_before_reading_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps({'phase': 'calibration'}))
            with self.assertRaisesRegex(ValueError, 'Only tuning'):
                tuning_masks.build_plan(path)
            with self.assertRaisesRegex(ValueError, 'Only tuning'):
                tuning_masks.init_worker({'phase': 'final_test'})

    def test_initializer_selects_tuning_circles_and_rejects_cross_phase_donors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['base', 'source', 'donor']:
                (root / name).mkdir()
            lat, lon = np.array([10.]), np.array([0., 1.])
            np.savez(root / 'base/spatial_masks.npz', lat=lat, lon=lon, primary_excluded=np.array([[False, True]]))
            (root / 'source/summary.json').write_text('{}')
            donor = pd.DataFrame({'target_date': ['2017-01-15'], 'phase': ['tuning']})
            donor.to_parquet(root / 'donor/donor_dates.parquet', index=False)
            pd.DataFrame({'date': ['2016-01-15', '2017-01-15', '2022-01-15'],
                          'phase': ['development', 'tuning', 'final_test']}).to_parquet(root / 'base/circle_recipes.parquet', index=False)
            plan = {'phase': 'tuning', 'calendar_design': 'base', 'support_source': 'source', 'donor_source': 'donor'}
            with patch.object(tuning_masks, 'PROJECT', root), patch.object(tuning_masks, 'LAT', lat), patch.object(tuning_masks, 'LON', lon):
                tuning_masks.init_worker(plan)
                self.assertEqual(set(tuning_masks.masks.STATE['circles']), {'2017-01-15'})
                np.testing.assert_array_equal(np.unpackbits(tuning_masks.masks.STATE['primary'], bitorder='little')[:2], [1, 0])
                donor.assign(phase='final_test').to_parquet(root / 'donor/donor_dates.parquet', index=False)
                with self.assertRaisesRegex(ValueError, 'crosses phases'):
                    tuning_masks.init_worker(plan)

    def test_resume_rejects_changed_completed_day(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / '2017-01-15'
            folder.mkdir()
            data = folder / 'data.bin'
            data.write_bytes(b'original')
            record = {'date': folder.name, 'signature': 'fixed',
                      'output_sha256': {'data.bin': hashlib.sha256(data.read_bytes()).hexdigest()}}
            (folder / 'manifest.json').write_text(json.dumps(record))
            self.assertEqual(tuning_masks.verify_record(folder, {'signature': 'fixed'}), record)
            data.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'output changed'):
                tuning_masks.verify_record(folder, {'signature': 'fixed'})


if __name__ == '__main__':
    unittest.main()
