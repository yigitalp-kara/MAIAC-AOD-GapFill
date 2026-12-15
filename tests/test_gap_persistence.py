from itertools import product
import unittest

import numpy as np

from src.revision.gap_persistence import run_counts, observation_state, validate_plan, VERSION


class PersistenceTests(unittest.TestCase):
    def test_all_seven_day_state_sequences_against_scalar_run_oracle(self):
        # Exhaust every possible observed/missing/unknown seven-day trajectory.
        sequences = list(product([-1, 0, 1], repeat=7))
        expected = {}
        for values in sequences:
            index = 0
            while index < len(values):
                if values[index] != 1:
                    index += 1
                    continue
                start = index
                while index < len(values) and values[index] == 1:
                    index += 1
                key = (index-start, start == 0 or values[start-1] == -1,
                       index == len(values) or values[index] == -1)
                expected[key] = expected.get(key, 0)+1
        result = run_counts(np.asarray(sequences).T)
        actual = {(r['observed_run_days'], r['left_censored'], r['right_censored']): r['cell_runs']
                  for r in result['runs'] if r['cell_runs']}
        self.assertEqual(actual, expected)
        self.assertEqual(result['cells_missing_entire_window'], 1)

    def test_unknown_interruptions_censor_instead_of_joining_or_becoming_observed(self):
        result = run_counts(np.array([[0], [1], [1], [-1], [1], [1], [0]]))
        actual = [r for r in result['runs'] if r['cell_runs']]
        self.assertEqual(len(actual), 2)
        self.assertTrue(all(r['observed_run_days'] == 2 for r in actual))
        self.assertTrue(all(r['left_censored'] != r['right_censored'] for r in actual))
        self.assertEqual(result['unknown_cell_days'], 1)
        self.assertEqual(result['gap_cell_days'], 4)

    def test_boundary_gap_is_lower_bound_not_complete_event(self):
        result = run_counts(np.ones((7, 2), dtype='i1'))
        only = [r for r in result['runs'] if r['cell_runs']]
        self.assertEqual(only, [{'observed_run_days': 7, 'left_censored': True,
                                'right_censored': True, 'cell_runs': 2}])

    def test_source_geometry_and_holdout_exclusion_are_unknown(self):
        states = observation_state(np.array([1, 1, 0, 1, 1]), np.array([1, 0, 0, 0, 0]),
                                   np.array([1, 1, 1, 0, 1]), np.array([0, 0, 0, 0, 1]))
        np.testing.assert_array_equal(states, [0, 1, -1, -1, -1])
        with self.assertRaisesRegex(ValueError, 'outside geometry'):
            observation_state([0], [1], [1], [0])

    def test_phase_guard_and_consecutive_calendar(self):
        dates = [f'2022-02-0{i}' for i in range(1, 8)]
        plan = {'version': VERSION, 'windows': [{'id': 'x', 'centre': '2022-02-04', 'dates': dates}], 'dates': dates}
        with self.assertRaisesRegex(ValueError, 'development'):
            validate_plan(plan, {'phase_years': {'development': [2003, 2016]}}, dates[:1])
        plan['windows'][0]['dates'][-1] = '2022-02-08'
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            validate_plan(plan, {'phase_years': {'development': [2003, 2016]}}, dates[:1])


if __name__ == '__main__':
    unittest.main()
