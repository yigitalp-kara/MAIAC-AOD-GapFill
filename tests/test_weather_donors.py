import unittest
import numpy as np
import pandas as pd

from src.revision.weather_donors import (VARIABLES, fit_scaler, match_donors,
                                        standardise, validate_weather)


class WeatherDonorTests(unittest.TestCase):
    def setUp(self):
        records = []
        for year, series in [(2003, [0., 1., 2.]), (2004, [2., 1., 0.]),
                             (2005, [0., 1., 2.]), (2006, [0., 1., 2.])]:
            for day, value in enumerate(series, 1):
                records.append({'date': f'{year}-01-{day:02d}', 'phase_eligible': True,
                                'N': 100, 'n': 10, **dict(zip(VARIABLES, [value/10, value, 7., value/20]))})
        self.weather = pd.DataFrame(records)
        self.calendar = self.weather[['date', 'phase_eligible']].assign(phase='development')
        self.weather = validate_weather(self.weather, self.calendar, 'development')
        base = {'block_id': 'b', 'phase': 'development', 'target_start': '2003-01-01',
                'length': 3, 'candidate_count': 3}
        self.blocks = pd.DataFrame([{**base, 'kind': 'weather_candidate', 'rank': i,
                                    'donor_start': f'{year}-01-01'} for i, year in enumerate([2004, 2005, 2006], 1)] +
                                  [{**base, 'kind': 'calendar', 'rank': 1, 'donor_start': '2004-01-01'}])
        self.settings = {'different_start_year': True, 'donor_season_distance_days': 28,
                         'calendar_donors_per_block': 1, 'weather_candidates_per_block': 3}
        self.scaler = fit_scaler(self.weather)

    def match(self, **kwargs):
        args = dict(weather=self.weather, blocks=self.blocks, calendar=self.calendar,
                    scaler=self.scaler, settings=self.settings, selected_count=2)
        args.update(kwargs)
        return match_donors(**args)

    def test_daily_trajectory_and_stable_ties_not_block_mean(self):
        scores, mapping, diagnostic = self.match()
        selected = scores[scores.selected_rank > 0].sort_values('selected_rank')
        self.assertEqual(selected['rank'].tolist(), [2, 3])
        self.assertEqual(selected.score.tolist(), [0., 0.])
        reversed_score = scores[(scores.kind == 'weather_candidate') & (scores['rank'] == 1)].score.iloc[0]
        self.assertGreater(reversed_score, 0.)
        first = mapping[(mapping.arm == 'weather') & (mapping['rank'] == 1)]
        self.assertEqual(first.donor_date.tolist(), ['2005-01-01', '2005-01-02', '2005-01-03'])
        self.assertEqual(len(mapping[mapping.arm == 'calendar']), 3)
        self.assertEqual(diagnostic.shortfall.iloc[0], 0)
        self.assertFalse(self.scaler['active'][2])

    def test_scale_uses_only_eligible_development_dates(self):
        purged = self.weather.iloc[[0]].copy()
        purged['date'] = '2016-12-31'; purged['phase_eligible'] = False
        purged[VARIABLES] = 1e9
        fitted = fit_scaler(pd.concat([self.weather, purged], ignore_index=True))
        np.testing.assert_allclose(fitted['mean'], self.scaler['mean'])
        np.testing.assert_allclose(fitted['scale'], self.scaler['scale'])
        self.assertEqual(fitted['excluded_purged_dates'], ['2016-12-31'])
        self.assertAlmostEqual(fitted['mean'][1], 1.)
        self.assertAlmostEqual(fitted['standard_deviation'][1], np.sqrt(2/3))
        with self.assertRaisesRegex(ValueError, 'only fit development'):
            fit_scaler(self.weather.assign(phase='tuning'))

    def test_empty_donor_weather_is_retained_and_never_redrawn(self):
        weather = self.weather.copy()
        bad = weather.date == '2005-01-02'
        weather.loc[bad, ['N', 'n']] = 0; weather.loc[bad, VARIABLES] = np.nan
        weather = validate_weather(weather, self.calendar, 'development')
        scores, mapping, diagnostic = self.match(weather=weather, selected_count=3)
        row = scores[(scores.kind == 'weather_candidate') & (scores['rank'] == 2)].iloc[0]
        self.assertEqual(row.reason, 'donor_weather_incomplete')
        self.assertFalse(row.available); self.assertTrue(np.isnan(row.score))
        self.assertEqual(diagnostic.shortfall.iloc[0], 1)
        self.assertFalse(mapping.donor_date.eq('2005-01-02').any())
        self.assertEqual(len(scores), 4)

    def test_missing_target_does_not_remove_calendar_arm(self):
        weather = self.weather.copy()
        weather.loc[weather.date == '2003-01-02', VARIABLES] = np.nan
        scores, mapping, diagnostic = self.match(weather=weather)
        self.assertEqual(diagnostic.selected_weather_donors.iloc[0], 0)
        self.assertTrue(scores.reason.eq('target_weather_incomplete').all())
        self.assertEqual(mapping.arm.unique().tolist(), ['calendar'])
        self.assertEqual(len(mapping), 3)

    def test_phase_purge_overlap_and_candidate_corruption_rejected(self):
        altered = self.calendar.copy();altered.loc[altered.date == '2004-01-02', 'phase_eligible'] = False
        with self.assertRaisesRegex(ValueError, 'phase or purge'):
            self.match(calendar=altered)
        blocks = self.blocks.copy();blocks.loc[0, 'donor_start'] = '2003-01-01'
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.match(blocks=blocks)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.match(blocks=pd.concat([self.blocks, self.blocks.iloc[[0]]]))
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.match(blocks=self.blocks.drop(index=0))

    def test_no_target_columns_enter_result_and_input_order_is_irrelevant(self):
        extra = self.weather.assign(maiac_aod=1e9, observed_native_pixels=0)
        checked = validate_weather(extra, self.calendar, 'development')
        self.assertNotIn('maiac_aod', checked)
        self.assertNotIn('observed_native_pixels', checked)
        a = self.match()
        b = self.match(weather=checked.sample(frac=1, random_state=5), blocks=self.blocks.sample(frac=1, random_state=8))
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x, y)

    def test_count_and_calendar_integrity(self):
        with self.assertRaisesRegex(ValueError, 'exactly cover'):
            validate_weather(self.weather.iloc[:-1], self.calendar, 'development')
        with self.assertRaisesRegex(ValueError, 'population'):
            validate_weather(self.weather.assign(n=101), self.calendar, 'development')
        with self.assertRaisesRegex(ValueError, 'eligibility mismatch'):
            validate_weather(self.weather.assign(phase_eligible=False), self.calendar, 'development')
        with self.assertRaisesRegex(ValueError, 'scaling constants'):
            standardise(self.weather, {**self.scaler, 'scale': [0., 1., 1., 1.]})


if __name__ == '__main__':
    unittest.main()
