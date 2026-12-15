"""Declared temporal support, masked target sampling and complete daily means."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from .native_collocation import parse_orbit_timestamps
from src.core.spatial_oi import EARTH_RADIUS_KM


def token_indices(tokens, target, maximum_minutes=30):
    if maximum_minutes not in (0, 10, 30):
        raise ValueError('Unregistered time window')
    if len(tokens) != len(set(tokens)) or target not in tokens:
        raise ValueError('Ambiguous or absent target token')
    when, platform, _ = parse_orbit_timestamps(target, 1)[0]
    result = []
    for i, token in enumerate(tokens):
        time, sensor, _ = parse_orbit_timestamps(str(token), 1)[0]
        if time.date() == when.date() and sensor == platform and abs((time-when).total_seconds()) <= maximum_minutes*60:
            result.append(i)
    return np.asarray(result, dtype=int)


def retained_support(tokens, observed, target, mask, allowed, maximum_minutes=30):
    """Caller supplies the registered minimum-native and geographic support."""
    observed, mask, allowed = [np.asarray(a) for a in (observed, mask, allowed)]
    if observed.dtype != np.uint8 or mask.dtype != np.uint8 or allowed.dtype != np.uint8:
        raise ValueError('Expected little-bit packed uint8 masks')
    if observed.shape != (len(tokens), len(mask)) or allowed.shape != mask.shape:
        raise ValueError('Support dimensions differ')
    indices = token_indices(tokens, target, maximum_minutes)
    rows = observed[indices] & ~mask[None, :] & allowed[None, :]
    return indices, rows, np.bitwise_or.reduce(rows, axis=0)


def unit_xyz(lat, lon):
    lat, lon = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    if lat.shape != lon.shape or lat.ndim != 1 or not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError('Invalid coordinate vectors')
    if (np.abs(lat)>np.pi/2).any() or (np.abs(lon)>np.pi).any():
        raise ValueError('Coordinates out of range')
    return np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])


def nearest_distance_km(lat, lon, support_lat, support_lon):
    q, s = unit_xyz(lat, lon), unit_xyz(support_lat, support_lon)
    if not len(s):
        return np.full(len(q), np.inf)
    if not len(q):
        return np.empty(0, dtype=float)
    chord, _ = cKDTree(s).query(q, workers=1)
    return 2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2, 0, 1))


def sample_mask_targets(table, packed_mask, allowed, minimum, budget, seed):
    if minimum not in (1, 5) or budget <= 0:
        raise ValueError('Invalid target population or budget')
    if table.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate target identity')
    ordered = table.sort_values(['orbit_token', 'flat_grid_index']).reset_index(drop=True)
    ids = ordered.flat_grid_index.to_numpy(dtype=int)
    mask = np.unpackbits(np.asarray(packed_mask, dtype='u1'), bitorder='little').astype(bool)
    allowed = np.asarray(allowed, bool)
    if allowed.ndim != 1 or len(allowed)>len(mask) or (ids<0).any() or (ids>=len(allowed)).any():
        raise ValueError('Invalid target grid')
    selected = np.flatnonzero(mask[ids] & allowed[ids] & np.isfinite(ordered.maiac_aod) & (ordered.observed_native_pixels>=minimum))
    N = len(selected)
    use = np.random.default_rng(seed).permutation(selected)[:budget]
    result = ordered.iloc[use].copy().reset_index(drop=True)
    result['sample_rank'] = np.arange(1, len(use)+1)
    return result, {'N': N, 'n': len(use), 'seed': int(seed), 'minimum_native_pixels': minimum,
                    'inverse_probability_weight': N/len(use) if len(use) else None,
                    'inclusion_probability': len(use)/N if N else None}


def compose_daily(values, geometry_counts, source_complete):
    """Flags: 0 complete, 1 no geometry, 2 missing predictions, 3 source gap."""
    values, counts = np.asarray(values, float), np.asarray(geometry_counts, float)
    if values.ndim != 2 or values.shape != counts.shape or not np.isfinite(counts).all() or (counts<0).any():
        raise ValueError('Invalid fragment values/counts')
    source_complete = np.broadcast_to(np.asarray(source_complete, bool), values.shape[1:])
    required = counts>0
    available = required & np.isfinite(values)
    mass = counts.sum(axis=0)
    known_mass = np.where(available, counts, 0).sum(axis=0)
    total = np.where(available, values, 0)*counts
    partial = np.divide(total.sum(axis=0), known_mass, out=np.full_like(mass, np.nan), where=known_mass>0)
    flags = np.zeros(mass.shape, dtype='u1')
    flags[(required & ~available).any(axis=0)] = 2
    flags[mass==0] = 1
    flags[~source_complete] = 3
    return {'value': np.where(flags==0, partial, np.nan), 'partial_diagnostic': partial,
            'geometry_mass': mass, 'available_mass': known_mass, 'flag': flags}
