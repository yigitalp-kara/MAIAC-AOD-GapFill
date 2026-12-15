"""Deterministic masked target samples; no predictors, predictions or fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .full_record_design import seed_for


def sample_cases(table, packed_masks, case_ids, target_pools, day, seed, maximum=1024, prefix=256):
    if maximum != 1024 or prefix != 256:
        raise ValueError('Only the registered nested 256/1024 budgets are supported')
    if table.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate source targets')
    if len(case_ids) != len(set(case_ids)) or packed_masks.dtype != np.uint8 or len(packed_masks) != len(case_ids):
        raise ValueError('Invalid case mask identity')
    f = table.sort_values(['orbit_token', 'flat_grid_index']).reset_index(drop=True)
    ids = f.flat_grid_index.to_numpy(dtype=int)
    if not np.isfinite(f.maiac_aod).all() or (f.observed_native_pixels < 1).any():
        raise ValueError('Source population must contain retrieval-valid targets')
    grids = {len(x) for x in target_pools.values()}
    if len(grids) != 1 or not grids or packed_masks.ndim != 2 or packed_masks.shape[1]*8 < next(iter(grids)):
        raise ValueError('Target pool and packed mask dimensions differ')
    if (ids < 0).any() or (ids >= next(iter(grids))).any():
        raise ValueError('Source target outside grid')
    allowed = {p: np.asarray(x, bool)[ids] for p, x in target_pools.items()}
    memberships, populations = [], []
    for case_id, mask in zip(case_ids, packed_masks):
        inside = (mask[ids//8] & np.left_shift(np.uint8(1), (ids % 8).astype('u1'))) != 0
        for pool in target_pools:
            for minimum in [1, 5]:
                eligible = np.flatnonzero(inside & allowed[pool] & (f.observed_native_pixels.to_numpy() >= minimum))
                selection_seed = seed_for(seed, day, str(case_id), pool, minimum, 'masked_targets')
                chosen = np.random.default_rng(selection_seed).permutation(eligible)[:maximum]
                n, N = len(chosen), len(eligible)
                populations.append({'case_id': str(case_id), 'pool': pool, 'minimum_native': minimum,
                    'N': N, 'n_256': min(prefix, n), 'n_1024': n, 'seed': str(selection_seed),
                    'ipw_256': N/min(prefix, n) if n else np.nan, 'ipw_1024': N/n if n else np.nan})
                if n:
                    memberships.append(pd.DataFrame({'case_id': str(case_id), 'pool': pool,
                        'minimum_native': np.full(n, minimum, dtype='u1'),
                        'sample_rank': np.arange(1, n+1, dtype='u2'), 'target_id': chosen.astype('u4')}))
    members = pd.concat(memberships, ignore_index=True) if memberships else pd.DataFrame({
        'case_id': pd.Series(dtype='object'), 'pool': pd.Series(dtype='object'),
        'minimum_native': pd.Series(dtype='u1'), 'sample_rank': pd.Series(dtype='u2'),
        'target_id': pd.Series(dtype='u4')})
    use = np.unique(members.target_id.to_numpy(dtype=int))
    targets = f.iloc[use].copy()
    targets.insert(0, 'target_id', use.astype('u4'))
    return targets.reset_index(drop=True), members, pd.DataFrame(populations)


def verify_samples(source, targets, memberships, populations, packed_masks, case_ids, pools, fragments, day, seed):
    """Check populations against fragment bitmaps, not the sampling filters."""
    from .benchmark_masks import pack, count_bits
    from .full_record_design import seed_for
    ordered = source.sort_values(['orbit_token', 'flat_grid_index']).reset_index(drop=True)
    use = np.unique(memberships.target_id.to_numpy(dtype=int))
    expected = ordered.iloc[use].copy();expected.insert(0, 'target_id', use.astype('u4'))
    pd.testing.assert_frame_equal(targets, expected.reset_index(drop=True))
    if len(populations) != len(case_ids)*len(pools)*2 or populations.duplicated(['case_id','pool','minimum_native']).any():
        raise ValueError('Population accounting incomplete')
    lookup = {str(c): m for c, m in zip(case_ids, packed_masks)}
    groups = {k:g for k,g in memberships.groupby(['case_id','pool','minimum_native'], sort=False)}
    for r in populations.itertuples(index=False):
        support = fragments['observed' if r.minimum_native == 1 else 'observed_n5']
        count = int(count_bits(support & lookup[r.case_id] & pack(pools[r.pool])))
        if count != r.N or r.n_1024 != min(count,1024) or r.n_256 != min(count,256):
            raise ValueError('Sample population differs from independent support bitmap')
        if r.seed != str(seed_for(seed,day,r.case_id,r.pool,r.minimum_native,'masked_targets')):
            raise ValueError('Sample seed differs')
        group = groups.get((r.case_id,r.pool,r.minimum_native))
        if not r.N:
            if group is not None or not np.isnan(r.ipw_256) or not np.isnan(r.ipw_1024):
                raise ValueError('Empty population was replaced')
            continue
        if group is None or len(group)!=r.n_1024 or group.target_id.duplicated().any():
            raise ValueError('Sample count or identity differs')
        if not np.array_equal(group.sample_rank,np.arange(1,len(group)+1)):
            raise ValueError('Nested ranks differ')
        selected = ordered.iloc[group.target_id.to_numpy(dtype=int)]
        ids = selected.flat_grid_index.to_numpy(dtype=int)
        inside = (lookup[r.case_id][ids//8] & (1 << (ids%8))) != 0
        if not inside.all() or not pools[r.pool][ids].all() or not (selected.observed_native_pixels>=r.minimum_native).all():
            raise ValueError('Selected target is outside its mask/population')
        if r.ipw_256 != r.N/r.n_256 or r.ipw_1024 != r.N/r.n_1024:
            raise ValueError('Inclusion weights differ')
    expected_rows = int(populations.n_1024.sum())
    if expected_rows != len(memberships):
        raise ValueError('Unexpected memberships')
    return {'targets_match_source':True,'all_case_pool_minimum_populations':True,
            'populations_match_independent_bitmaps':True,'full_masks_and_pools_respected':True,
            'nested_unique_samples_and_weights':True,'empty_populations_preserved':True}
