import numpy as np
import scipy.ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import quad
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088
LEGACY_GRID_VERSION = "legacy_grid_v1"
SPHERICAL_GAUSSIAN_VERSION = "spherical_gaussian_v2"


def great_circle_distance_km(lat1, lon1, lat2, lon2):
    """Broadcasting haversine distance on a sphere of radius 6371.0088 km."""
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        *[np.radians(np.asarray(x, dtype=np.float64)) for x in (lat1, lon1, lat2, lon2)]
    )
    h = (np.sin((lat2 - lat1) / 2.0) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _unit_sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon), np.sin(lat)))


def _chord_to_km(chord):
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def _distance_taper(distance_km, start_km, end_km):
    x = np.clip((distance_km - start_km) / (end_km - start_km), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def _spherical_gaussian(query_lat, query_lon, query_cams, support_lat, support_lon,
                        support_innov, support_c_obs, *, L_km, max_radius_km,
                        taper_start_km, taper_end_km, confidence_scale, truncate,
                        grid_resolution_deg, chunk_size, workers):
    """Exact spherical distances; chunked neighbourhood sums, no degree-grid FFT.

    Each support represents one cell of a regular latitude/longitude grid.
    Its area A_i = R^2 * d_lon * (sin(lat+d_lat/2)-sin(lat-d_lat/2)), in km^2.
    With K(d)=exp(-d^2/(2 L^2)), truncated at d=truncate*L, we compute
    delta=sum(K*c_obs*A_i*innovation)/sum(K*c_obs*A_i) and
    density=sum(K*c_obs*A_i)/integral_spherical_cap(K dA).
    Thus density is dimensionless kernel-weighted observed coverage; sparse
    subsamples have less support. It is NOT a calibrated probability or variance.
    Confidence=(1-exp(-density/confidence_scale))*nearest_support_taper.
    Duplicate support cells must be aggregated before this function is called.

    The kernel cutoff controls contributing observations; the separate taper
    controls where the correction is used. Outside the taper, or without usable
    observations, the returned analysis is the unmodified CAMS background.
    This differs from v1's unused analysis values where confidence was zero.
    """
    names = ("query_lat", "query_lon", "query_cams", "support_lat", "support_lon",
             "support_innov", "support_c_obs")
    arrays = [np.asarray(x, dtype=np.float64) for x in
              (query_lat, query_lon, query_cams, support_lat, support_lon,
               support_innov, support_c_obs)]
    if any(x.ndim != 1 for x in arrays):
        raise ValueError("All query and support inputs must be one-dimensional")
    if len({len(x) for x in arrays[:3]}) != 1 or len({len(x) for x in arrays[3:]}) != 1:
        raise ValueError("Query lengths and support lengths must match within each group")
    qlat, qlon, cams, slat, slon, innov, c_obs = arrays
    for name, x in zip(names, arrays):
        if name.endswith("lat") and np.any(np.isfinite(x) & (np.abs(x) > 90.0)):
            raise ValueError(f"{name} must lie within [-90, 90]")
        if name.endswith("lon") and np.any(np.isfinite(x) & (np.abs(x) > 180.0)):
            raise ValueError(f"{name} must lie within [-180, 180]")
    if not np.all(np.isfinite(qlat)) or not np.all(np.isfinite(qlon)):
        raise ValueError("Query coordinates must be finite")
    if np.any(np.isfinite(c_obs) & ((c_obs < 0.0) | (c_obs > 1.0))):
        raise ValueError("Finite support_c_obs values must lie within [0, 1]")
    positive = {"L_km": L_km, "max_radius_km": max_radius_km,
                "confidence_scale": confidence_scale, "truncate": truncate,
                "grid_resolution_deg": grid_resolution_deg}
    if any(not np.isfinite(v) or v <= 0.0 for v in positive.values()):
        raise ValueError("L, radius, confidence scale, truncation and grid resolution must be positive and finite")
    if grid_resolution_deg > 180.0:
        raise ValueError("grid_resolution_deg must not exceed 180 degrees")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(workers, (int, np.integer)) or (workers != -1 and workers < 1):
        raise ValueError("workers must be -1 or a positive integer")
    taper_end = max_radius_km if taper_end_km is None else taper_end_km
    taper_start = 0.8 * taper_end if taper_start_km is None else taper_start_km
    if (not np.isfinite(taper_start) or not np.isfinite(taper_end)
            or not 0.0 <= taper_start < taper_end <= np.pi * EARTH_RADIUS_KM):
        raise ValueError("Require 0 <= taper_start_km < taper_end_km <= half Earth circumference")
    cutoff = truncate * L_km
    if cutoff > np.pi * EARTH_RADIUS_KM:
        raise ValueError("Gaussian cutoff must not exceed half Earth circumference")

    result = cams.copy()
    confidence = np.zeros(len(cams), dtype=np.float32)
    usable = np.isfinite(slat) & np.isfinite(slon) & np.isfinite(innov) & np.isfinite(c_obs) & (c_obs > 0.0)
    if not len(cams) or not usable.any():
        return result, confidence
    slat, slon, innov, c_obs = [x[usable] for x in (slat, slon, innov, c_obs)]
    half_cell = grid_resolution_deg / 2.0
    area = EARTH_RADIUS_KM ** 2 * np.radians(grid_resolution_deg) * (
        np.sin(np.radians(np.minimum(slat + half_cell, 90.0)))
        - np.sin(np.radians(np.maximum(slat - half_cell, -90.0))))
    support_weight = c_obs * area
    xyz = _unit_sphere(slat, slon)
    tree = cKDTree(xyz)
    # The integral uses radial distance / L as a stable dimensionless variable.
    normalization = 2.0 * np.pi * EARTH_RADIUS_KM * L_km * quad(
        lambda t: np.exp(-0.5 * t * t) * np.sin(t * L_km / EARTH_RADIUS_KM),
        0.0, truncate, epsabs=1e-12)[0]
    chord_cutoff = np.nextafter(2.0 * np.sin(cutoff / (2.0 * EARTH_RADIUS_KM)), np.inf)
    nearest_limit = 2.0 * np.sin(min(taper_end, cutoff) / (2.0 * EARTH_RADIUS_KM))
    valid_query_indices = np.flatnonzero(np.isfinite(cams))
    for offset in range(0, len(valid_query_indices), chunk_size):
        query_indices = valid_query_indices[offset:offset + chunk_size]
        qxyz = _unit_sphere(qlat[query_indices], qlon[query_indices])
        nearest_chord, _ = tree.query(qxyz, k=1, distance_upper_bound=nearest_limit, workers=workers)
        active = np.isfinite(nearest_chord)
        if not active.any():
            continue
        query_indices = query_indices[active]
        qxyz = qxyz[active]
        fade = _distance_taper(_chord_to_km(nearest_chord[active]), taper_start, taper_end)
        neighbours = tree.query_ball_point(qxyz, chord_cutoff, workers=workers, return_sorted=True)
        counts = np.fromiter((len(n) for n in neighbours), dtype=np.int64, count=len(neighbours))
        if not counts.sum():
            continue
        support_indices = np.concatenate(neighbours).astype(np.intp, copy=False)
        query_local = np.repeat(np.arange(len(query_indices)), counts)
        chord = np.linalg.norm(xyz[support_indices] - qxyz[query_local], axis=1)
        distances = _chord_to_km(chord)
        weights = np.exp(-0.5 * (distances / L_km) ** 2) * support_weight[support_indices]
        weights[distances > cutoff] = 0.0
        denominator = np.bincount(query_local, weights=weights, minlength=len(query_indices))
        numerator = np.bincount(query_local, weights=weights * innov[support_indices], minlength=len(query_indices))
        delta = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.0)
        result[query_indices] += delta
        confidence[query_indices] = np.clip(-np.expm1(-denominator / normalization / confidence_scale) * fade, 0.0, 1.0)
    return result, confidence


def apply_oi_gaussian_grid(query_lat, query_lon, query_cams, support_lat, support_lon,
                           support_innov, support_c_obs, L_km=40.0, max_radius_km=50.0,
                           D0_km=50.0, *, algorithm_version=None, taper_start_km=None,
                           taper_end_km=None, confidence_scale=0.35, truncate=3.0,
                           grid_resolution_deg=0.05, chunk_size=1024, workers=1):
    """Versioned innovation smoother. Explicit algorithm_version is mandatory.

    legacy_grid_v1 reproduces the published code unchanged, including its fixed
    5.55 km conversion for both grid axes and its 40--50 km default taper.
    spherical_gaussian_v2 uses exact great-circle distances and physical cell
    areas. It is a NEW model component requiring separate validation/tuning;
    confidence_scale=0.35 is inherited, not calibrated prediction uncertainty.
    D0_km is a historical unused argument and has no effect in legacy v1.
    """
    if algorithm_version == LEGACY_GRID_VERSION:
        if (taper_start_km is not None or taper_end_km is not None
                or confidence_scale != 0.35 or truncate != 3.0 or grid_resolution_deg != 0.05):
            raise ValueError("New kernel/taper parameters require spherical_gaussian_v2")
        return _apply_oi_legacy_grid_v1(query_lat, query_lon, query_cams, support_lat,
                                       support_lon, support_innov, support_c_obs,
                                       L_km, max_radius_km, D0_km)
    if algorithm_version != SPHERICAL_GAUSSIAN_VERSION:
        raise ValueError("Select algorithm_version='legacy_grid_v1' or 'spherical_gaussian_v2' explicitly")
    if D0_km != 50.0:
        raise ValueError("D0_km was unused in legacy code; configure explicit taper distances for v2")
    return _spherical_gaussian(query_lat, query_lon, query_cams, support_lat,
                                support_lon, support_innov, support_c_obs, L_km=L_km,
                                max_radius_km=max_radius_km, taper_start_km=taper_start_km,
                                taper_end_km=taper_end_km, confidence_scale=confidence_scale,
                                truncate=truncate, grid_resolution_deg=grid_resolution_deg,
                                chunk_size=chunk_size, workers=workers)

def _apply_oi_legacy_grid_v1(query_lat, query_lon, query_cams, support_lat, support_lon, support_innov, support_c_obs, L_km=40.0, max_radius_km=50.0, D0_km=50.0):
    """
    Applies Optimal Interpolation (OI) using a fast Gaussian grid approximation.
    Returns: AOD_OI, C_OI
    """
    # Local grid around the mask (approx 150 km padding = ~1.5 degrees)
    min_lat = np.min(query_lat) - 1.5
    max_lat = np.max(query_lat) + 1.5
    min_lon = np.min(query_lon) - 1.5
    max_lon = np.max(query_lon) + 1.5

    # Optional clamp to valid bounds just in case
    min_lat, max_lat = max(min_lat, 10.0), min(max_lat, 50.0)
    min_lon, max_lon = max(min_lon, -30.0), min(max_lon, 70.0)

    # Need at least a small grid
    if max_lat <= min_lat: max_lat = min_lat + 1.0
    if max_lon <= min_lon: max_lon = min_lon + 1.0

    lat_bins = np.arange(min_lat, max_lat + 0.05, 0.05)
    lon_bins = np.arange(min_lon, max_lon + 0.05, 0.05)

    # Ensure centers match bins correctly
    lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2.0
    lon_centers = (lon_bins[:-1] + lon_bins[1:]) / 2.0

    num_grid, _, _ = np.histogram2d(support_lat, support_lon, bins=[lat_bins, lon_bins], weights=support_innov * support_c_obs)
    den_grid, _, _ = np.histogram2d(support_lat, support_lon, bins=[lat_bins, lon_bins], weights=support_c_obs)
    count_grid, _, _ = np.histogram2d(support_lat, support_lon, bins=[lat_bins, lon_bins])

    sigma_cells = L_km / 5.55

    num_smooth = scipy.ndimage.gaussian_filter(num_grid, sigma=sigma_cells, mode='constant', cval=0.0, truncate=3.0)
    den_smooth = scipy.ndimage.gaussian_filter(den_grid, sigma=sigma_cells, mode='constant', cval=0.0, truncate=3.0)

    delta_oi_grid = np.divide(num_smooth, den_smooth, out=np.zeros_like(num_smooth), where=den_smooth > 1e-8)

    OI_CONF_SCALE = 0.35
    c_oi_grid = 1.0 - np.exp(-den_smooth / OI_CONF_SCALE)

    # Smoothstep function defined inline for self-containment
    def smoothstep(x):
        return x * x * (3.0 - 2.0 * x)

    dist_cells = scipy.ndimage.distance_transform_edt(~(count_grid > 0))
    dist_km_grid = dist_cells * 5.55

    fade_start_km = 0.8 * max_radius_km
    fade_width_km = max(max_radius_km - fade_start_km, 1.0)

    fade = 1.0 - smoothstep(
        np.clip(
            (dist_km_grid - fade_start_km) / fade_width_km,
            0.0,
            1.0
        )
    )

    c_oi_grid = np.clip(c_oi_grid * fade, 0.0, 1.0)

    delta_interp = RegularGridInterpolator((lat_centers, lon_centers), delta_oi_grid, bounds_error=False, fill_value=0.0)
    c_oi_interp = RegularGridInterpolator((lat_centers, lon_centers), c_oi_grid, bounds_error=False, fill_value=0.0)

    pts = np.column_stack((query_lat, query_lon))
    delta_oi = delta_interp(pts).astype(np.float32)
    c_oi = c_oi_interp(pts).astype(np.float32)

    aod_oi = query_cams + delta_oi
    return aod_oi, c_oi
