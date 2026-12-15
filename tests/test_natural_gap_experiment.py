import unittest
import numpy as np
from src.validation.natural_gap_experiment import transplanted_masks, nearest_support_km


class NaturalGapTests(unittest.TestCase):
    def test_full_shape_removed_before_target_sampling(self):
        target = np.array([[1., 2., 3.], [4., np.nan, 6.]])
        donor = np.array([[np.nan, np.nan, 3.], [4., 5., 6.]])
        valid = np.array([[True, True, True], [True, True, False]])
        withheld, retained = transplanted_masks(target, donor, valid)
        np.testing.assert_array_equal(withheld, [[True, True, False], [False, False, False]])
        np.testing.assert_array_equal(retained, [[False, False, True], [True, False, False]])
        self.assertFalse(np.any(withheld & retained))

    def test_nearest_distance_obeys_spherical_geometry(self):
        distance = nearest_support_km([0.,60.], [1.,1.], [0.,60.], [0.,0.])
        self.assertAlmostEqual(distance[0],111.1949266,places=5)
        self.assertAlmostEqual(distance[1],55.5969341,places=5)

    def test_absent_support_has_infinite_distance(self):
        self.assertTrue(np.isinf(nearest_support_km([30.],[0.],[],[])[0]))


if __name__ == '__main__':
    unittest.main()
