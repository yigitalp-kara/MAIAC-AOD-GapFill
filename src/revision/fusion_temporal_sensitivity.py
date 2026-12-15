"""Matched support-window sensitivity with frozen targets, models and kernels."""
import numpy as np
import pandas as pd
from .fusion_family import empty_moments, kernel_family

WINDOWS = (0, 10, 30)
POOLS = ('primary', 'west', 'central', 'east')


def membership_moments_window(targets, links, cases, masks, allowed, selection, reduced, lat, lon, window):
    if window not in WINDOWS: raise ValueError('Unregistered support window')
    distance_column = f'distance_km_{window}'
    if distance_column not in links: raise ValueError('Independent window distances missing')
    result = empty_moments(len(links)); assigned = np.zeros(len(links), dtype=bool)
    qi, ci = links.eval_row.to_numpy(int), links.case_row.to_numpy(int)
    tokens = targets.orbit_token.to_numpy()[qi]; contexts = cells = 0
    for row, case in cases.iterrows():
        positions = np.flatnonzero(ci == row)
        if not len(positions): continue
        mask = np.unpackbits(masks[case.case_id], bitorder='little', count=len(allowed)).astype(bool)
        groups = {}
        for pos in positions: groups.setdefault(selection[tokens[pos]], []).append(pos)
        for key, positions in groups.items():
            positions = np.asarray(positions, dtype=int); support = reduced[key]
            ids = support.flat_grid_index.to_numpy(int)
            keep = allowed[ids] & ~mask[ids]; support = support.loc[keep]; ids = ids[keep]
            q = targets.iloc[qi[positions]]; qids = q.flat_grid_index.to_numpy(int)
            if not mask[qids].all(): raise ValueError('Unmasked evaluation target')
            moments = kernel_family(lat[qids//len(lon)], lon[qids % len(lon)], q.era5_u10, q.era5_v10,
                lat[ids//len(lon)], lon[ids % len(lon)], support.innovation, support.maiac_aod, support.retrieval_fraction)
            for name in result: result[name][:, positions] = moments[name]
            assigned[positions] = True; contexts += 1; cells += len(ids)
    if not assigned.all(): raise ValueError('Unassigned target memberships')
    np.testing.assert_allclose(result['nearest_km'][0], links[distance_column], rtol=2e-6, atol=2e-5)
    return result, {'window_minutes': window, 'support_contexts': contexts, 'context_support_cells': cells}


def window_catalogues(recipes):
    meta = pd.DataFrame([dict(result_id=f'w{w}::{r["recipe"]}::{p}', window_minutes=w,
        recipe=r['recipe'], pool=p) for w in WINDOWS for p in (*POOLS, 'four_contexts') for r in recipes])
    contrasts = []
    for shorter, longer in ((0, 10), (0, 30), (10, 30)):
        for p in (*POOLS, 'four_contexts'):
            for r in recipes:
                contrasts.append(dict(contrast_id=f'{shorter}_minus_{longer}::{r["recipe"]}::{p}',
                    candidate=f'w{shorter}::{r["recipe"]}::{p}', reference=f'w{longer}::{r["recipe"]}::{p}',
                    pool=p, family=f'window_{shorter}_minus_{longer}'))
    pairs = pd.DataFrame(contrasts)
    if meta.result_id.duplicated().any() or pairs.contrast_id.duplicated().any(): raise ValueError('Duplicate temporal identity')
    return meta, pairs


def assemble_windows(tables, recipes, dates):
    meta, contrasts = window_catalogues(recipes); parts = []
    if set(tables) != {(w, p) for w in WINDOWS for p in POOLS}: raise ValueError('Incomplete window/pool family')
    for w in WINDOWS:
        arrays = []
        for p in POOLS:
            x = tables[w, p]
            if x.index.tolist() != dates or x.columns.tolist() != [p+'__'+r['recipe'] for r in recipes]:
                raise ValueError('Window target/date/recipe identity differs')
            if not np.isfinite(x.to_numpy()).all() or (x.to_numpy() < 0).any(): raise ValueError('Invalid temporal risks')
            arrays.append(x.to_numpy()); y = x.copy(); y.columns = [f'w{w}::{r["recipe"]}::{p}' for r in recipes]; parts.append(y)
        parts.append(pd.DataFrame(np.mean(arrays, axis=0), index=pd.Index(dates, name='date'),
            columns=[f'w{w}::{r["recipe"]}::four_contexts' for r in recipes]))
    risks = pd.concat(parts, axis=1).loc[:, meta.result_id]
    return risks, meta, contrasts
