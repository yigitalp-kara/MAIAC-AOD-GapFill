import unittest
import numpy as np

from src.revision.benchmark_masks import (count_bits, pack, partition_fragments,
                                          circle_distances, transplant)


class BenchmarkMaskTests(unittest.TestCase):
    def test_unknown_geometry_is_not_a_missing_retrieval(self):
        target = np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)
        geometry = np.array([1, 0, 1, 1, 1, 0, 0, 0], bool)
        observed = np.array([1, 0, 0, 0, 1, 0, 0, 0], bool)
        actual = transplant(pack(target), pack(geometry), pack(observed))
        np.testing.assert_array_equal(np.unpackbits(actual, bitorder='little'), [0, 0, 1, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'outside geometry'):
            transplant(pack(target), pack(geometry), pack(np.ones(8)))

    def test_full_mask_removed_from_every_fragment_and_union(self):
        original = np.array([[1, 0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 1, 0, 0]], bool)
        mask = np.array([0, 0, 1, 1, 0, 0, 0, 0], bool)
        observed = np.stack([pack(row) for row in original])
        held, kept = partition_fragments(observed, pack(mask))
        np.testing.assert_array_equal(np.unpackbits(held, axis=1, bitorder='little'), original & mask)
        np.testing.assert_array_equal(np.unpackbits(kept, axis=1, bitorder='little'), original & ~mask)
        np.testing.assert_array_equal(count_bits(held, axis=1), [2, 1])
        self.assertEqual(int(count_bits(np.bitwise_or.reduce(held, axis=0))), 2)
        self.assertEqual(int(count_bits(held)) + int(count_bits(kept)), int(original.sum()))

    def test_empty_cases_and_no_fragments_remain_valid(self):
        observed = np.zeros((0, 2), dtype=np.uint8)
        held, kept = partition_fragments(observed, pack(np.ones(16)))
        self.assertEqual(held.shape, (0, 2));self.assertEqual(int(count_bits(kept)), 0)
        np.testing.assert_array_equal(np.bitwise_or.reduce(held, axis=0), [0, 0])
        with self.assertRaisesRegex(ValueError, 'shared by all fragments'):
            partition_fragments(np.zeros((2, 2), np.uint8), np.zeros(3, np.uint8))

    def test_spherical_circle_against_independent_cosine_distance(self):
        lat, lon = np.array([10., 30., 50.]), np.array([-20., 0., 20., 40.])
        actual = circle_distances(lat, lon, 30., 20.)
        for i, a in enumerate(lat):
            for j, b in enumerate(lon):
                dot = np.sin(np.radians(30))*np.sin(np.radians(a)) + np.cos(np.radians(30))*np.cos(np.radians(a))*np.cos(np.radians(b-20))
                expected = 6371.0088*np.arccos(np.clip(dot, -1, 1))
                self.assertAlmostEqual(actual[i, j], expected, places=3)
        one_degree = circle_distances([0.], [0., 1., 2.], 0., 0.)[0]
        np.testing.assert_array_equal(one_degree <= 100, [True, False, False])
        np.testing.assert_array_equal(one_degree <= 200, [True, True, False])

    def test_random_full_fragment_partition_matches_boolean_oracle(self):
        rng = np.random.default_rng(42)
        for fragments in [1, 2, 10]:
            for _ in range(25):
                original = rng.random((fragments, 128)) < .4
                mask = rng.random(128) < .6
                held, kept = partition_fragments(np.stack([pack(x) for x in original]), pack(mask))
                np.testing.assert_array_equal(count_bits(held, axis=1), (original & mask).sum(axis=1))
                np.testing.assert_array_equal(count_bits(kept, axis=1), (original & ~mask).sum(axis=1))


if __name__ == '__main__':
    unittest.main()
