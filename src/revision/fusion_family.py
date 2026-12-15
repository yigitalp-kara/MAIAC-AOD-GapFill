"""Reuse exact support geometry across the frozen twelve-kernel family."""
import numpy as np
from scipy.spatial import cKDTree
from .temporal_support import unit_xyz
from .fusion_numerics import R, offsets_km, cell_area, normalization

KERNELS = [(L, a) for L in (20, 40, 80, 120) for a in (1, 2, 4)]
FIELDS = ('innovation', 'observation', 'density', 'count', 'nearest_km',
          'calm_fallback', 'missing_wind_fallback', 'skipped_beyond_taper')


def empty_moments(n):
    result = {k: np.zeros((12, n), dtype='f8') for k in FIELDS[:3]}
    result.update(count=np.zeros((12, n), dtype='u4'), nearest_km=np.full((12, n), np.inf),
                  **{k: np.zeros((12, n), dtype=bool) for k in FIELDS[5:]})
    result['skipped_beyond_taper'][:] = True
    return result


def kernel_family(qlat, qlon, u, v, slat, slon, innovation, observation, quality, chunk=16):
    qlat, qlon, u, v, slat, slon, innovation, observation, quality = [
        np.asarray(x, dtype='f8') for x in (qlat, qlon, u, v, slat, slon, innovation, observation, quality)]
    arrays = (qlat, qlon, u, v, slat, slon, innovation, observation, quality)
    if any(x.ndim != 1 for x in arrays) or len({len(x) for x in arrays[:4]}) != 1 or len({len(x) for x in arrays[4:]}) != 1:
        raise ValueError('Kernel dimensions differ')
    if not all(np.isfinite(x).all() for x in (qlat, qlon, slat, slon, innovation, observation, quality)) or (quality <= 0).any() or (quality > 1).any() or chunk < 1:
        raise ValueError('Invalid kernel values')
    if len(np.unique(np.column_stack([slat, slon]), axis=0)) != len(slat):
        raise ValueError('Duplicate spatial supports')
    qxyz, sxyz = unit_xyz(qlat, qlon), unit_xyz(slat, slon)
    result = empty_moments(len(qlat))
    speed = np.hypot(u, v); missing = ~np.isfinite(u) | ~np.isfinite(v); calm = (speed < 1) & ~missing
    for k, (_, aspect) in enumerate(KERNELS):
        result['calm_fallback'][k] = (aspect != 1) & calm
        result['missing_wind_fallback'][k] = (aspect != 1) & missing
    if not len(slat) or not len(qlat):
        return result
    tree = cKDTree(sxyz)
    chord, _ = tree.query(qxyz, workers=1)
    near = 2 * R * np.arcsin(np.clip(chord / 2, 0, 1)); result['nearest_km'][:] = near
    area = cell_area(slat) * quality
    active = np.flatnonzero(near < 210)
    for start in range(0, len(active), chunk):
        rows = active[start:start+chunk]
        # One ordered neighbourhood covers every registered ellipse. Smaller
        # kernels retain their own exact elliptical and taper cutoffs below.
        radius = np.where(missing[rows] | calm[rows], 360., 720.)
        cutoff = np.nextafter(2 * np.sin(radius / (2 * R)), np.inf)
        neighbours = tree.query_ball_point(qxyz[rows], cutoff, eps=0, workers=1, return_sorted=True)
        lengths = np.array([len(a) for a in neighbours])
        if not lengths.sum():
            continue
        local = np.repeat(np.arange(len(rows)), lengths); si = np.concatenate(neighbours).astype(int); qi = rows[local]
        d, east, north = offsets_km(qlat[qi], qlon[qi], slat[si], slon[si])
        fallback = missing[qi] | calm[qi]; safe = np.where(fallback, 1., speed[qi])
        ue, vn = np.where(fallback, 1., u[qi]) / safe, np.where(fallback, 0., v[qi]) / safe
        parallel, perpendicular = ue * east + vn * north, -vn * east + ue * north
        for k, (L, aspect) in enumerate(KERNELS):
            enabled = near[rows] < 1.75 * L
            result['skipped_beyond_taper'][k, rows[enabled]] = False
            effective = np.where(fallback, 1., aspect)
            q2 = (parallel / L)**2 / effective + (perpendicular / L)**2 * effective
            q2 = np.where(effective == 1, (d / L)**2, q2)
            inside = (q2 <= 9) & enabled[local]
            weights = np.where(inside, np.exp(-q2 / 2) * area[si], 0.)
            den = np.bincount(local, weights=weights, minlength=len(rows))
            result['count'][k, rows] = np.bincount(local, weights=inside, minlength=len(rows)).astype('u4')
            for name, values in [('innovation', innovation), ('observation', observation)]:
                num = np.bincount(local, weights=weights * values[si], minlength=len(rows))
                result[name][k, rows] = np.divide(num, den, out=np.zeros(len(rows)), where=den > 0)
            z = np.where(missing[rows] | calm[rows], normalization(L, 1), normalization(L, aspect))
            result['density'][k, rows] = den / z
    return result
