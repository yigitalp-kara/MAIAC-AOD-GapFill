"""Geometry and compatibility tests; no production data or fitted model needed."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.spatial_oi import (EARTH_RADIUS_KM, apply_oi_gaussian_grid,
                             great_circle_distance_km)


def destination(lat, lon, distance, bearing):
    lat, lon, bearing = np.radians([lat, lon, bearing])
    angle = distance / EARTH_RADIUS_KM
    out_lat = np.arcsin(np.sin(lat) * np.cos(angle) + np.cos(lat) * np.sin(angle) * np.cos(bearing))
    out_lon = lon + np.arctan2(np.sin(bearing) * np.sin(angle) * np.cos(lat),
                               np.cos(angle) - np.sin(lat) * np.sin(out_lat))
    return float(np.degrees(out_lat)), float((np.degrees(out_lon) + 180) % 360 - 180)


def spherical(qlat, qlon, cams, slat, slon, innov, obs, **kwargs):
    return apply_oi_gaussian_grid(qlat, qlon, cams, slat, slon, innov, obs,
                                  algorithm_version="spherical_gaussian_v2", **kwargs)


class SphericalGeometryTests(unittest.TestCase):
    def test_haversine_equator_antipodes_and_dateline(self):
        distance = great_circle_distance_km([0, 0, 0], [0, 0, 179.9], [0, 0, 0], [1, 180, -179.9])
        np.testing.assert_allclose(distance, EARTH_RADIUS_KM * np.radians([1, 180, .2]), rtol=1e-11)
        self.assertEqual(float(great_circle_distance_km(45, 15, 45, 15)), 0.)

    def test_equal_physical_distance_at_45n_has_equal_correction_and_confidence(self):
        points = [destination(45, 10, 45, b) for b in (0, 90, 180, 270)]
        lat, lon = np.asarray(points).T
        np.testing.assert_allclose(great_circle_distance_km(45, 10, lat, lon), 45, atol=1e-10)
        aod, confidence = spherical(lat, lon, np.full(4, .2), [45], [10], [.7], [.8])
        np.testing.assert_allclose(aod, .9, atol=1e-12)
        np.testing.assert_allclose(confidence, confidence[0], rtol=1e-6)
        # At 45 km the explicit 40--50 km smoothstep has weight 0.5.
        full_fade_aod, full_fade_conf = spherical(lat, lon, np.full(4, .2), [45], [10], [.7], [.8], taper_start_km=49)
        np.testing.assert_allclose(confidence, .5 * full_fade_conf, rtol=1e-6)

    def test_no_usable_observations_and_empty_queries(self):
        for support in ([], [0.]):
            aod, confidence = spherical([45], [10], [.3], support, support, support, support)
            np.testing.assert_array_equal(aod, [.3])
            np.testing.assert_array_equal(confidence, [0.])
        aod, confidence = spherical([], [], [], [], [], [], [])
        self.assertEqual(len(aod), 0)
        self.assertEqual(len(confidence), 0)

    def test_constant_innovation_and_chunk_invariance(self):
        lat = np.array([44.8, 45, 45.2, 45.1])
        lon = np.array([10, 10.2, 10.1, 9.9])
        args = (lat, lon, np.full(4, .3), lat, lon, np.full(4, -.2), [.8, .7, .9, .6])
        aod, confidence = spherical(*args, chunk_size=1)
        aod2, confidence2 = spherical(*args, chunk_size=4)
        np.testing.assert_allclose(aod, .1, atol=1e-12)
        np.testing.assert_array_equal(aod, aod2)
        np.testing.assert_array_equal(confidence, confidence2)
        self.assertTrue(np.all((confidence > 0) & (confidence <= 1)))

    def test_nearest_support_cutoff_returns_background(self):
        lat, lon = np.asarray([destination(45, 10, d, 90) for d in (39, 45, 50.01, 130)]).T
        aod, confidence = spherical(lat, lon, np.full(4, .1), [45], [10], [.8], [.9])
        np.testing.assert_allclose(aod[:2], .9)
        np.testing.assert_array_equal(aod[2:], [.1, .1])
        np.testing.assert_array_equal(confidence[2:], [0, 0])
        self.assertGreater(confidence[0], confidence[1])

    def test_kernel_contributor_cutoff_is_distinct_from_taper(self):
        far_lat, far_lon = destination(45, 10, 121, 90)
        aod, confidence = spherical([45], [10], [.1], [45, far_lat], [10, far_lon], [.2, 1000], [.8, 1])
        expected_aod, expected_confidence = spherical([45], [10], [.1], [45], [10], [.2], [.8])
        np.testing.assert_array_equal(aod, expected_aod)
        np.testing.assert_array_equal(confidence, expected_confidence)
        near_lat, near_lon = destination(45, 10, 119, 90)
        near_aod, _ = spherical([45], [10], [.1], [45, near_lat], [10, near_lon], [.2, 1000], [.8, 1])
        self.assertGreater(near_aod[0], 1.)

    def test_confidence_matches_independent_spherical_area_integral(self):
        _, confidence = spherical([45], [10], [.1], [45], [10], [.2], [.8])
        half = np.radians(.025)
        area = EARTH_RADIUS_KM ** 2 * np.radians(.05) * (np.sin(np.pi / 4 + half) - np.sin(np.pi / 4 - half))
        # Independent high-resolution radial quadrature, in km.
        r = np.linspace(0, 120, 100001)
        normalization = 2 * np.pi * EARTH_RADIUS_KM * trapezoid(np.exp(-.5 * (r / 40) ** 2) * np.sin(r / EARTH_RADIUS_KM), r)
        expected = -np.expm1(-.8 * area / normalization / .35)
        np.testing.assert_allclose(confidence, expected, rtol=1e-6)

    def test_full_observed_grid_coverage_and_confidence_clipping(self):
        lat, lon = np.meshgrid(np.arange(43.5, 46.501, .05), np.arange(8, 12.001, .05), indexing="ij")
        _, confidence = spherical([45], [10], [.1], lat.ravel(), lon.ravel(), np.ones(lat.size), np.ones(lat.size))
        self.assertAlmostEqual(float(confidence[0]), 1 - np.exp(-1 / .35), delta=.001)
        _, tiny_scale = spherical([45], [10], [.1], [45], [10], [1], [1], confidence_scale=1e-12)
        self.assertEqual(float(tiny_scale[0]), 1.)

    def test_invalid_inputs_are_rejected(self):
        args = ([45], [10], [.1], [45], [10], [.2], [.8])
        for kwargs in ({"L_km": 0}, {"taper_start_km": 50}, {"chunk_size": 0}, {"workers": 0}, {"truncate": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                spherical(*args, **kwargs)
        with self.assertRaises(ValueError):
            spherical([45], [10], [.1], [45], [10], [.2], [1.1])
        with self.assertRaises(ValueError):
            spherical([np.nan], [10], [.1], [45], [10], [.2], [.8])

    def test_invalid_background_is_preserved_without_confidence(self):
        aod, confidence = spherical([45], [10], [np.nan], [45], [10], [.2], [.8])
        self.assertTrue(np.isnan(aod[0]))
        self.assertEqual(confidence[0], 0)


class VersionSelectionTests(unittest.TestCase):
    def test_algorithm_selection_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "explicitly"):
            apply_oi_gaussian_grid([40], [20], [.1], [40], [20], [.4], [.8])
        with self.assertRaisesRegex(ValueError, "require spherical"):
            apply_oi_gaussian_grid([40], [20], [.1], [40], [20], [.4], [.8],
                                   algorithm_version="legacy_grid_v1", taper_end_km=70)

    def test_legacy_fixture_matches_original_kernel(self):
        aod, confidence = apply_oi_gaussian_grid(
            np.array([40.0, 40.1, 40.4]), np.array([20., 20.2, 20.4]), np.array([.1, .2, .3]),
            np.array([40., 40.2]), np.array([20., 20.1]), np.array([.4, -.1]), np.array([.8, .6]),
            algorithm_version="legacy_grid_v1")
        # Frozen pre-change implementation output; exact float32 interpolation.
        expected_aod = [0.31113832294940946, 0.37384429275989534, 0.3977283492684364]
        expected_confidence = [0.011127681471407413, 0.01023958157747984, 0.0044520143419504166]
        np.testing.assert_array_equal(aod, expected_aod)
        np.testing.assert_array_equal(confidence, np.array(expected_confidence, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
