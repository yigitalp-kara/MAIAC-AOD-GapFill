import unittest
import numpy as np
import pandas as pd
from src.revision.balanced_statistics import balanced_date_mse, date_bootstrap


def example():
    rows = []
    for date, arm, case, n, weight, mse in [
        ('2017-01-15', 'calendar', 'c1', 100, 1000., 1.),
        ('2017-01-15', 'calendar', 'c2', 1, 1., 9.),
        ('2017-01-15', 'weather', 'w1', 1, 1., 3.),
        ('2017-01-15', 'weather', 'w2', 0, 0., 0.),
        ('2017-01-15', 'circle', 'r1', 1000, 1000., 999.),
        ('2017-01-16', 'calendar', 'c1', 1, 1., 16.),
        ('2017-01-16', 'weather', 'w1', 0, 0., 0.)]:
        for model, multiplier in [('A', 1.), ('B', 4.)]:
            rows.append(dict(date=date, arm=arm, case_id=case, model=model, target_rows=n,
                             finite_predictions=n, weight_sum=weight, weighted_sse=mse * weight * multiplier))
    return pd.DataFrame(rows)


class BalancedStatisticsTests(unittest.TestCase):
    def test_nested_weighting_ignores_circle_multiplicity_and_keeps_empty_cases(self):
        dates, coverage, diagnostics = balanced_date_mse(example(), ['A', 'B'])
        # Day 1 = (((1+9)/2)+3)/2=4; day 2=16; overall RMSE=sqrt(10).
        np.testing.assert_allclose(dates.to_numpy(), [[4., 16.], [16., 64.]])
        np.testing.assert_allclose(date_bootstrap(dates, 10)['point_rmse'], [np.sqrt(10), np.sqrt(40)])
        self.assertEqual(coverage.loc[('2017-01-15', 'weather'), 'registered_cases'], 2)
        self.assertEqual(diagnostics['empty_cases'], 2)
        self.assertEqual(diagnostics['empty_date_arms'], 1)

    def test_paired_bootstrap_preserves_repeated_date_draws(self):
        x = np.array([[1., 9.], [4., 16.], [25., 36.]])
        result = date_bootstrap(x, 257, 44)
        draws = np.random.default_rng(44).integers(3, size=(257, 3))
        expected = np.array([np.sqrt(np.mean(np.stack([x[i] for i in row]), axis=0)) for row in draws])
        np.testing.assert_array_equal(result['bootstrap_rmse'], expected)
        self.assertTrue(any(len(set(row)) < 3 for row in draws))

    def test_missing_predictions_or_different_populations_cannot_win_by_exclusion(self):
        f = example();f.loc[0, 'finite_predictions'] -= 1
        with self.assertRaisesRegex(ValueError, 'missing model'):
            balanced_date_mse(f, ['A', 'B'])
        f = example();f.loc[0, 'weight_sum'] += 1
        with self.assertRaisesRegex(ValueError, 'identical target weights'):
            balanced_date_mse(f, ['A', 'B'])
        with self.assertRaisesRegex(ValueError, 'share every case'):
            balanced_date_mse(example().iloc[1:], ['A', 'B'])

    def test_order_invariance_and_empty_risk_not_zero(self):
        a = balanced_date_mse(example(), ['A', 'B'])
        b = balanced_date_mse(example().sample(frac=1, random_state=3), ['A', 'B'])
        pd.testing.assert_frame_equal(a[0], b[0]);pd.testing.assert_frame_equal(a[1], b[1])
        f = example();f[['target_rows', 'finite_predictions', 'weighted_sse', 'weight_sum']] = 0
        with self.assertRaisesRegex(ValueError, 'No nonempty'):
            balanced_date_mse(f, ['A', 'B'])


if __name__ == '__main__':
    unittest.main()
