import unittest
from scripts.run_orbit_grid_parallel import remaining_dates, choose_workers


class ParallelContinuationTests(unittest.TestCase):
    def test_partial_progress_keeps_exact_remaining_calendar(self):
        days = ['2003-01-05', '2003-02-01', '2003-02-07']
        self.assertEqual(remaining_dates(days, [{'date': days[1]}, {'date': days[0]}]), [days[2]])
        self.assertEqual(remaining_dates(days, [{'date': d} for d in days]), [])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            remaining_dates(days, [{'date': days[0]}, {'date': days[0]}])
        with self.assertRaisesRegex(ValueError, 'outside'):
            remaining_dates(days, [{'date': '2022-01-01'}])

    def test_more_workers_require_measured_throughput_gain(self):
        two = {'workers': 2, 'wall_seconds': 50., 'grid_rows': 6000000}
        four_fast = {'workers': 4, 'wall_seconds': 60., 'grid_rows': 12000000}
        four_slow = {'workers': 4, 'wall_seconds': 110., 'grid_rows': 12000000}
        self.assertEqual(choose_workers([two, four_fast]), 4)
        self.assertEqual(choose_workers([two, four_slow]), 2)
        self.assertEqual(choose_workers([two]), 2)
        self.assertEqual(choose_workers([]), 1)
        with self.assertRaises(ValueError):
            choose_workers([two, {**four_fast, 'wall_seconds': 0.}])


if __name__ == '__main__':
    unittest.main()
