"""Time-aligned target features and exact masked support for registered tuning.

Target identities and sampling stay in the upstream audited sample tables.
Distances describe admissible observations, not nonzero fusion weights.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .orbit_grid_builder import add_features
from .temporal_support import token_indices, unit_xyz
from .native_collocation import parse_orbit_timestamps
from src.core.spatial_oi import EARTH_RADIUS_KM
from src.models.model_registry import get_feature_lists

WINDOWS = (0, 10, 30)


def target_features(targets, reader, lat, lon, day):
    if targets.target_id.duplicated().any() or targets.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate target identity')
    size = len(lat)*len(lon)
    ids = targets.flat_grid_index.to_numpy(dtype=int)
    if (ids < 0).any() or (ids >= size).any():
        raise ValueError('Invalid target grid')
    parts, provenance = [], {}
    for token, block in targets.groupby('orbit_token', sort=True):
        stamp, _, _ = parse_orbit_timestamps(token, 1)[0]
        if stamp.strftime('%Y-%m-%d') != day:
            raise ValueError('Cross-date target')
        frame = block.copy()
        idx = frame.flat_grid_index.to_numpy(dtype=int)
        frame['lat'], frame['lon'] = lat[idx//len(lon)], lon[idx%len(lon)]
        enriched, provenance[token] = add_features(frame, token, reader)
        parts.append(enriched)
    if not parts:
        raise ValueError('A tuning date must have sampled targets')
    result = pd.concat(parts, ignore_index=True).sort_values('target_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(result[targets.columns], targets.sort_values('target_id').reset_index(drop=True))
    if not np.isfinite(result[get_feature_lists()['all_derived']].to_numpy()).all():
        raise ValueError('Nonfinite target predictors')
    return result, provenance


def support_pools(spatial):
    primary = ~spatial['primary_excluded'].ravel()
    # Targets are IN a held band; admissible support is OUTSIDE the band+buffer.
    return {'primary': primary, **{p: primary & ~spatial[p+'_excluded'].ravel()
                                   for p in ('west', 'central', 'east')}}


def audit_features(features, provenance, reader, weather, lat, lon):
    from .subdaily import VARIABLES
    comparisons = 0
    # Independent clock arithmetic, then direct four-corner interpolation.
    for row in features.iloc[np.unique(np.linspace(0,len(features)-1,min(4,len(features)),dtype=int))].itertuples():
        qlat,qlon=lat[row.flat_grid_index//len(lon)],lon[row.flat_grid_index%len(lon)]
        stamp = pd.to_datetime(row.orbit_token[:-1], format='%Y%j%H%M', utc=True)
        if row.overpass_utc_ns != stamp.value or row.platform_terra != (row.orbit_token[-1]=='T'):
            raise ValueError('Target time/platform differs')
        for dataset, variables in VARIABLES.items():
            for param, name in variables.items():
                spacing = 180 if dataset=='cams' else 60
                minute = stamp.hour*60+stamp.minute
                floor = stamp.normalize()+pd.Timedelta(minutes=(minute//spacing)*spacing)
                fraction = (minute%spacing)/spacing
                supports = [(floor,1.)] if fraction==0 else [(floor,1-fraction),(floor+pd.Timedelta(minutes=spacing),fraction)]
                if param in (235055,145) and fraction:
                    supports = [(floor+pd.Timedelta(hours=1),1.)]
                actual = provenance[row.orbit_token][name]
                if [(pd.Timestamp(a['valid_time']),a['weight']) for a in actual] != supports:
                    raise ValueError('Predictor time/interval provenance differs')
                value = 0.
                for time, weight in supports:
                    field, _ = reader.field(dataset,param,time)
                    y,x = field.grid
                    iy = np.clip(np.searchsorted(y,qlat,side='right')-1,0,len(y)-2)
                    ix = np.clip(np.searchsorted(x,qlon,side='right')-1,0,len(x)-2)
                    fy,fx = (qlat-y[iy])/(y[iy+1]-y[iy]),(qlon-x[ix])/(x[ix+1]-x[ix])
                    z = field.values
                    value += weight*((1-fy)*((1-fx)*z[iy,ix]+fx*z[iy,ix+1])+fy*((1-fx)*z[iy+1,ix]+fx*z[iy+1,ix+1]))
                if dataset=='cams' and 'pm' in name:
                    value *= 1e9
                if not np.isclose(getattr(row,dataset+'_'+name),value,rtol=3e-5,atol=1e-6):
                    raise ValueError('Independent raw predictor differs: '+dataset+'_'+name)
                comparisons += 1
    common = features.merge(weather,on=['orbit_token','flat_grid_index'],suffixes=('_new','_old'),validate='one_to_one')
    shared = ['cams_duaod550','era5_tcc','era5_u10','era5_v10','overpass_utc_ns']
    for column in shared:
        if not np.array_equal(common[column+'_new'],common[column+'_old']):
            raise ValueError('Previous geometry-weather predictor differs: '+column)
    return {'manual_raw_predictor_checks':comparisons,'independent_weather_overlap':len(common)}


def membership_distances(targets, members, tokens, observed, masks, allowed, lat, lon):
    """Reuse identical temporal unions, without approximating spherical distances.

    For every case, mask all support tokens before building/querying its tree.
    Cases that remove no source cells can share the unmasked context tree.
    Each output row refers to the immutable upstream membership row number.
    """
    if targets.target_id.duplicated().any():
        raise ValueError('Duplicate target identity')
    if members.duplicated(['case_id', 'pool', 'minimum_native', 'target_id']).any():
        raise ValueError('Duplicate membership')
    q = members.merge(targets[['target_id', 'orbit_token', 'flat_grid_index']],
                      on='target_id', how='left', validate='many_to_one', sort=False)
    if q.orbit_token.isna().any() or len(q) != len(members):
        raise ValueError('Missing target identity')
    if not np.array_equal(q.target_id, members.target_id):
        raise ValueError('Membership order changed')
    tokens = list(map(str, tokens)); size = len(lat)*len(lon)
    if any(x.shape != (len(tokens), (size+7)//8) for x in observed.values()):
        raise ValueError('Support dimensions differ')
    mask_bits = {k: np.unpackbits(v, count=size, bitorder='little').astype(bool) for k,v in masks.items()}
    grid_lat = np.repeat(lat, len(lon)); grid_lon = np.tile(lon, len(lat))
    xyz = unit_xyz(grid_lat, grid_lon)
    result = pd.DataFrame({'membership_row': np.arange(len(q), dtype='u4')})
    for w in WINDOWS:
        result[f'distance_km_{w}'] = np.nan
        result[f'support_cells_{w}'] = np.zeros(len(q), dtype='u4')
        result[f'nearest_grid_index_{w}'] = np.full(len(q), -1, dtype='i4')
    # One context may serve several target tokens and several time windows.
    contexts = {}
    for (pool, minimum, token), block in q.groupby(['pool', 'minimum_native', 'orbit_token'], sort=True):
        if pool not in allowed or minimum not in observed:
            raise ValueError('Unregistered support population')
        for w in WINDOWS:
            key = (pool, int(minimum), tuple(token_indices(tokens, token, w)))
            contexts.setdefault(key, {}).setdefault(w, []).extend(block.index.tolist())
    built = reused = 0
    for (pool, minimum, indices), windows in contexts.items():
        union = np.bitwise_or.reduce(observed[minimum][list(indices)], axis=0)
        available = np.unpackbits(union, count=size, bitorder='little').astype(bool) & allowed[pool]
        base_ids = np.flatnonzero(available)
        base_tree = None
        positions = np.unique(np.concatenate([np.asarray(v, dtype=int) for v in windows.values()]))
        context_q = q.loc[positions]
        for case, block in context_q.groupby('case_id', sort=True):
            masked = mask_bits[case]
            qi = block.flat_grid_index.to_numpy(dtype=int)
            if not masked[qi].all():
                raise ValueError('Target not withheld by mask')
            retain = ~masked[base_ids]
            si = base_ids[retain]
            if len(si):
                if retain.all():
                    if base_tree is None:
                        base_tree = cKDTree(xyz[base_ids]); built += 1
                    else:
                        reused += 1
                    tree = base_tree
                else:
                    tree = cKDTree(xyz[si]); built += 1
                chord, closest = tree.query(xyz[qi], workers=1)
                distances = 2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2, 0, 1))
                nearest = si[closest]
                if masked[nearest].any() or not available[nearest].all():
                    raise ValueError('Withheld/forbidden nearest observation')
            else:
                distances, nearest = np.full(len(block), np.inf), np.full(len(block), -1)
            for w, rows in windows.items():
                use = np.isin(block.index, rows)
                loc = block.index[use]
                result.loc[loc, f'distance_km_{w}'] = distances[use]
                result.loc[loc, f'support_cells_{w}'] = len(si)
                result.loc[loc, f'nearest_grid_index_{w}'] = np.asarray(nearest[use],dtype='i4')
    for w in WINDOWS:
        d = result[f'distance_km_{w}'].to_numpy()
        n = result[f'support_cells_{w}'].to_numpy()
        if np.isnan(d).any() or (d<0).any() or not np.array_equal(np.isinf(d), n==0):
            raise ValueError('Invalid distance/no-support accounting')
    if ((result.distance_km_10 > result.distance_km_0+1e-8).any()
        or (result.distance_km_30 > result.distance_km_10+1e-8).any()
        or (result.support_cells_10 < result.support_cells_0).any()
        or (result.support_cells_30 < result.support_cells_10).any()):
        raise ValueError('Nested temporal support is not monotone')
    return result, {'contexts': len(contexts), 'trees_built': built, 'tree_reuses': reused}


def audit_distances(targets, members, distances, tokens, observed, masks, allowed, lat, lon, count=48):
    """Independent string-clock selection and full-support haversine oracle.

    Fixed evenly spaced membership rows, all three windows; no selection by AOD
    or output error. This supplements exhaustive identity/monotonicity checks.
    """
    if len(distances) != len(members) or not np.array_equal(distances.membership_row, np.arange(len(members))):
        raise ValueError('Distance membership identity differs')
    selected = np.unique(np.linspace(0, len(members)-1, min(count, len(members)), dtype=int))
    lookup = targets.set_index('target_id'); size = len(lat)*len(lon)
    clocks = {str(t):pd.to_datetime(str(t)[:-1], format='%Y%j%H%M', utc=True) for t in tokens}
    comparisons = 0
    for i in selected:
        m = members.iloc[i]; target = lookup.loc[m.target_id]; token = target.orbit_token
        masked = np.unpackbits(masks[m.case_id], count=size, bitorder='little').astype(bool)
        qid = int(target.flat_grid_index); qlat, qlon = lat[qid//len(lon)], lon[qid%len(lon)]
        for w in WINDOWS:
            use = [j for j,t in enumerate(tokens) if str(t)[-1]==token[-1]
                   and clocks[str(t)].date()==clocks[token].date()
                   and abs((clocks[str(t)]-clocks[token]).total_seconds())<=w*60]
            bits = np.unpackbits(observed[int(m.minimum_native)][use], axis=1, count=size, bitorder='little').any(axis=0)
            si = np.flatnonzero(bits & ~masked & allowed[m.pool])
            stored = distances.iloc[i]
            if len(si) != stored[f'support_cells_{w}']:
                raise ValueError('Independent support count differs')
            if len(si):
                slat, slon = lat[si//len(lon)], lon[si%len(lon)]
                hav = np.sin(np.deg2rad(slat-qlat)/2)**2 + np.cos(np.deg2rad(qlat))*np.cos(np.deg2rad(slat))*np.sin(np.deg2rad(slon-qlon)/2)**2
                exact = 2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)))
                nearest = int(stored[f'nearest_grid_index_{w}'])
                if nearest not in si or not np.isclose(stored[f'distance_km_{w}'], exact.min(), rtol=1e-10, atol=1e-7):
                    raise ValueError('Independent haversine distance differs')
                if not np.isclose(exact[si==nearest][0], exact.min(), rtol=1e-10, atol=1e-7):
                    raise ValueError('Stored neighbour is not nearest')
            elif not np.isinf(stored[f'distance_km_{w}']) or stored[f'nearest_grid_index_{w}']!=-1:
                raise ValueError('No-support representation differs')
            comparisons += 1
    return comparisons
