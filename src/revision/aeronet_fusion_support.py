"""Station-specific support moments, without fitting or AERONET error scoring."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .build_daily_features import LAT, LON
from .temporal_support import unit_xyz
from .fusion_numerics import R, offsets_km, cell_area, normalization
from .fusion_family import KERNELS, empty_moments, kernel_family

SCENARIOS = ('available', 'station_mask_50km')
QUERY_COLUMNS = ['reference_row', 'date', 'site', 'location_id', 'component',
    'station_lat', 'station_lon', 'target_id', 'flat_grid_index', 'orbit_token',
    'platform', 'source_complete', 'observed_native_pixels', 'geometry_native_pixels']


def queries(refs, features, matrix):
    """Preserve every location/token, including absent AERONET and retrievals."""
    q = refs[QUERY_COLUMNS].copy()
    if q.reference_row.duplicated().any() or q.duplicated(['location_id', 'orbit_token']).any():
        raise ValueError('Duplicate station query')
    keys = ['date', 'target_id', 'flat_grid_index', 'orbit_token']
    q = q.merge(matrix[keys+['matrix_row']], on=keys, how='inner', validate='many_to_one', sort=False)
    q = q.merge(features[keys+['era5_u10', 'era5_v10']], on=keys, how='left', validate='many_to_one', sort=False)
    if not np.isfinite(q[['era5_u10', 'era5_v10']].to_numpy()).all():
        raise ValueError('Missing station predictors')
    q = q.sort_values('reference_row').reset_index(drop=True)
    q.insert(0, 'query_row', np.arange(len(q), dtype='i4'))
    ids = q.flat_grid_index.to_numpy(int)
    q['target_lat'] = LAT[ids//len(LON)]; q['target_lon'] = LON[ids % len(LON)]
    return q


def outside_station(slat, slon, station_lat, station_lon, radius=50.):
    # The complete cell mask applies equally to every eligible source token.
    return offsets_km(station_lat, station_lon, slat, slon)[0] > radius


def masked_nearest(tree, qxyz, slat, slon, station_lat, station_lon, radius):
    """Expand exact nearest-neighbour queries until the first unmasked cell."""
    result = np.full(len(qxyz), np.inf)
    pending = np.arange(len(qxyz)); k = min(32, len(slat))
    if not k: return result
    while len(pending):
        chord, idx = tree.query(qxyz[pending], k=k, workers=1)
        chord = np.asarray(chord).reshape(len(pending), k)
        idx = np.asarray(idx).reshape(len(pending), k)
        valid = outside_station(slat[idx], slon[idx], station_lat[pending, None],
                                station_lon[pending, None], radius)
        found = valid.any(axis=1); first = valid.argmax(axis=1)
        result[pending[found]] = 2*R*np.arcsin(np.clip(chord[np.flatnonzero(found), first[found]]/2, 0, 1))
        pending = pending[~found]
        if k == len(slat): break
        k = min(k*2, len(slat))
    return result


def station_kernel_family(qlat, qlon, u, v, station_lat, station_lon,
                          slat, slon, innovation, observation, quality, chunk=8):
    """Frozen twelve kernels with a distinct 50 km station mask per query.

    Cell geometry and each query's full mask are shared across kernels; the
    nearest admissible distance is global, not limited to the kernel radius.
    """
    qlat, qlon, u, v, clat, clon, slat, slon, innovation, observation, quality = [
        np.asarray(x, dtype='f8') for x in
        (qlat, qlon, u, v, station_lat, station_lon, slat, slon, innovation, observation, quality)]
    if any(x.ndim != 1 for x in (qlat, qlon, u, v, clat, clon, slat, slon, innovation, observation, quality)):
        raise ValueError('One-dimensional kernel inputs required')
    if len({len(x) for x in (qlat, qlon, u, v, clat, clon)}) != 1 or len({len(x) for x in (slat, slon, innovation, observation, quality)}) != 1:
        raise ValueError('Kernel lengths differ')
    if not all(np.isfinite(x).all() for x in (qlat, qlon, clat, clon, slat, slon, innovation, observation, quality)) or (quality <= 0).any() or (quality > 1).any() or chunk < 1:
        raise ValueError('Invalid kernel input')
    if len(np.unique(np.column_stack([slat, slon]), axis=0)) != len(slat):
        raise ValueError('Duplicate spatial support')
    result = empty_moments(len(qlat))
    speed = np.hypot(u, v); missing = ~np.isfinite(u) | ~np.isfinite(v); calm = (speed < 1) & ~missing
    for k, (_, a) in enumerate(KERNELS):
        result['calm_fallback'][k] = (a != 1) & calm
        result['missing_wind_fallback'][k] = (a != 1) & missing
    if not len(slat) or not len(qlat): return result
    qxyz = unit_xyz(qlat, qlon); tree = cKDTree(unit_xyz(slat, slon))
    near = masked_nearest(tree, qxyz, slat, slon, clat, clon, 50.)
    result['nearest_km'][:] = near
    area = cell_area(slat)*quality; active = np.flatnonzero(near < 210.)
    for start in range(0, len(active), chunk):
        rows = active[start:start+chunk]
        radius = np.where(missing[rows] | calm[rows], 360., 720.)
        cutoff = np.nextafter(2*np.sin(radius/(2*R)), np.inf)
        neighbours = tree.query_ball_point(qxyz[rows], cutoff, eps=0, workers=1, return_sorted=True)
        sizes = np.array([len(x) for x in neighbours]); local = np.repeat(np.arange(len(rows)), sizes)
        if not sizes.sum(): continue
        si = np.concatenate(neighbours).astype(int); qi = rows[local]
        unmasked = outside_station(slat[si], slon[si], clat[qi], clon[qi])
        d, east, north = offsets_km(qlat[qi], qlon[qi], slat[si], slon[si])
        fallback = missing[qi] | calm[qi]; safe = np.where(fallback, 1., speed[qi])
        ue, vn = np.where(fallback, 1., u[qi])/safe, np.where(fallback, 0., v[qi])/safe
        parallel, perpendicular = ue*east+vn*north, -vn*east+ue*north
        for k, (L, aspect) in enumerate(KERNELS):
            enabled = near[rows] < 1.75*L
            result['skipped_beyond_taper'][k, rows[enabled]] = False
            effective = np.where(fallback, 1., aspect)
            q2 = (parallel/L)**2/effective+(perpendicular/L)**2*effective
            q2 = np.where(effective == 1, (d/L)**2, q2)
            inside = (q2 <= 9) & enabled[local] & unmasked
            weights = np.where(inside, np.exp(-q2/2)*area[si], 0.)
            den = np.bincount(local, weights=weights, minlength=len(rows))
            result['count'][k, rows] = np.bincount(local, weights=inside, minlength=len(rows)).astype('u4')
            for field, values in [('innovation', innovation), ('observation', observation)]:
                num = np.bincount(local, weights=weights*values[si], minlength=len(rows))
                result[field][k, rows] = np.divide(num, den, out=np.zeros(len(rows)), where=den > 0)
            z = np.where(missing[rows] | calm[rows], normalization(L, 1), normalization(L, aspect))
            result['density'][k, rows] = den/z
    return result


def compute_context(q, support):
    ids = support.flat_grid_index.to_numpy(int)
    a = (q.target_lat, q.target_lon, q.era5_u10, q.era5_v10)
    b = (LAT[ids//len(LON)], LON[ids % len(LON)], support.innovation,
         support.maiac_aod, support.retrieval_fraction)
    natural = kernel_family(*a, *b)
    masked = station_kernel_family(*a, q.station_lat, q.station_lon, *b)
    if (masked['nearest_km']+1e-9 < natural['nearest_km']).any():
        raise ValueError('Mask decreased nearest support distance')
    return dict(available=natural, station_mask_50km=masked)
