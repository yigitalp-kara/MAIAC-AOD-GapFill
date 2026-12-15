"""Complete registered spatial ablations and membership-specific statistics."""
import hashlib
import numpy as np
import pandas as pd
from .fusion_family import KERNELS, empty_moments, kernel_family
from .fusion_numerics import collapse_support, support_weight, blend
from .temporal_support import token_indices
from .rf_stage_a import case_statistics
from .balanced_statistics import balanced_date_mse

IDENTITY_COLUMNS = ['date', 'target_id', 'orbit_token', 'flat_grid_index']


def identity_digest(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame[IDENTITY_COLUMNS], index=False).to_numpy().tobytes()).hexdigest()


def catalogue(candidates):
    rows = []
    spatial = [(k, L, a, end, density) for k, (L, a) in enumerate(KERNELS)
               for end in (1.25, 1.75) for density in (.1, .35, 1.)]
    def add(base, branch, gate=None, kernel=None, L=None, aspect=None, end=None, density=None):
        rid = (base or 'CAMS') + '__' + branch
        if gate is not None: rid += f'_g{gate:g}'
        if kernel is not None: rid += f'_L{L}_a{aspect}_t{end:g}_d{density:g}'
        rows.append(dict(recipe=rid, base=base, branch=branch, gate=gate, kernel=kernel, L=L,
                         aspect=aspect, taper_end=end, density_constant=density))
    for item in candidates:
        base = item['architecture'] + '__' + item['sampling_arm']
        add(base, 'background')
        for gate in (.2, .45, .8): add(base, 'gate', gate)
        for k, L, a, end, density in spatial:
            add(base, 'fusion', None, k, L, a, end, density)
            for gate in (.2, .45, .8): add(base, 'gate_fusion', gate, k, L, a, end, density)
    for k, L, a, end, density in spatial:
        if a == 1: add(None, 'spatial_only', None, k, L, a, end, density)
    if len(rows) != len(candidates) * 292 + 24 or len({r['recipe'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate family')
    return rows


def temporal_reductions(frame, tokens, window=30, minimum=1):
    if frame.duplicated(['orbit_token', 'flat_grid_index']).any() or not set(frame.orbit_token) <= set(tokens):
        raise ValueError('Invalid source identities')
    groups = {t: part for t, part in frame.loc[frame.observed_native_pixels >= minimum].groupby('orbit_token', sort=True)}
    selection = {t: tuple(tokens[i] for i in token_indices(tokens, t, window)) for t in tokens}
    reduced = {}
    for key in set(selection.values()):
        parts = [groups[t] for t in key if t in groups]
        reduced[key] = collapse_support(pd.concat(parts, ignore_index=True) if parts else frame.iloc[:0])
    # Geographic masks apply to every source token. Thus filtering whole cells
    # commutes exactly with the within-cell weighted reduction.
    return selection, reduced


def membership_moments(targets, links, cases, masks, allowed, selection, reduced, lat, lon):
    result = empty_moments(len(links)); assigned = np.zeros(len(links), dtype=bool)
    eval_rows = links.eval_row.to_numpy(dtype=int); case_rows = links.case_row.to_numpy(dtype=int)
    target_tokens = targets.orbit_token.to_numpy()[eval_rows]
    contexts = cells = 0
    for ci, case in cases.iterrows():
        positions = np.flatnonzero(case_rows == ci)
        if not len(positions): continue
        mask = np.unpackbits(masks[case.case_id], bitorder='little', count=len(allowed)).astype(bool)
        grouped = {}
        for pos in positions: grouped.setdefault(selection[target_tokens[pos]], []).append(pos)
        for key, pos in grouped.items():
            pos = np.asarray(pos, dtype=int); support = reduced[key]
            ids = support.flat_grid_index.to_numpy(dtype=int)
            keep = allowed[ids] & ~mask[ids]; support = support.loc[keep]; ids = ids[keep]
            q = targets.iloc[eval_rows[pos]]; qids = q.flat_grid_index.to_numpy(dtype=int)
            if not mask[qids].all(): raise ValueError('Unmasked evaluation target')
            moments = kernel_family(lat[qids // len(lon)], lon[qids % len(lon)], q.era5_u10, q.era5_v10,
                lat[ids // len(lon)], lon[ids % len(lon)], support.innovation, support.maiac_aod, support.retrieval_fraction)
            for name in result: result[name][:, pos] = moments[name]
            assigned[pos] = True; contexts += 1; cells += len(ids)
    if not assigned.all(): raise ValueError('Unassigned target memberships')
    # The earlier distance pipeline has independent packed-bit support logic.
    np.testing.assert_allclose(result['nearest_km'][0], links.distance_km_30, rtol=2e-6, atol=2e-5)
    return result, {'support_contexts': contexts, 'context_support_cells': cells}


def recipe_prediction(recipe, backgrounds, dispersions, cams, moments):
    cams = np.asarray(cams, dtype='f8'); base = recipe['base']; branch = recipe['branch']
    background = cams if base is None else np.asarray(backgrounds[base], dtype='f8')
    gate = recipe['gate']; sd = None if gate is None else dispersions[base]
    moment = {'innovation': np.zeros(len(cams))}
    weight = np.zeros(len(cams))
    if recipe['kernel'] is not None:
        moment = {k: v[recipe['kernel']] for k, v in moments.items()}
        weight = support_weight(moment, recipe['L'], recipe['taper_end'], recipe['density_constant'])
    prediction = blend(background, cams, moment, weight, sd, gate, branch == 'spatial_only')
    opened = np.ones(len(cams)) if gate is None else (np.asarray(sd) < gate).astype(float)
    return prediction, weight, opened, background


def score_family(targets, links, cases, backgrounds, dispersions, moments, recipes, pool):
    qi = links.eval_row.to_numpy(dtype=int); ci = links.case_row.to_numpy(dtype=int)
    cams = targets.cams_aod550.to_numpy(dtype='f8')[qi]; y = targets.maiac_aod.to_numpy(dtype='f8')[qi]
    expanded = links.copy(); expanded.eval_row = np.arange(len(links))
    b = {k: np.asarray(v)[qi] for k, v in backgrounds.items()}; sd = {k: np.asarray(v)[qi] for k, v in dispersions.items()}
    n = np.bincount(ci, minlength=len(cases)); ipw = np.divide(cases.N.to_numpy(float), n, out=np.zeros(len(cases)), where=n > 0)
    rows = []
    for recipe in recipes:
        pred, weight, opened, background = recipe_prediction(recipe, b, sd, cams, moments)
        mid = pool + '__' + recipe['recipe']
        stats = case_statistics(y, pred, expanded, cases, mid)
        for name, values in [('support', weight), ('support_lt005', weight < .05),
                             ('abs_correction', np.abs(pred-background)), ('gate_open', opened)]:
            stats['weighted_' + name] = np.bincount(ci, weights=values, minlength=len(cases)) * ipw
        rows.append(stats)
    result = pd.concat(rows, ignore_index=True)
    risks, coverage, diagnostics = balanced_date_mse(result, [pool + '__' + r['recipe'] for r in recipes])
    return result, risks, coverage, diagnostics
