"""Lossless, population-specific min5 evaluation inputs; no model scoring."""
import numpy as np
import pandas as pd

WINDOWS = (0, 10, 30)


def evaluation_block(features, members, populations, cases, distances, pool,
                     allowed, day, masks, feature_names):
    if not '2017-01-15' <= day <= '2019-12-17':
        raise ValueError('Forbidden tuning date')
    if not members.index.equals(pd.RangeIndex(len(members))) or not distances.index.equals(pd.RangeIndex(len(distances))):
        raise ValueError('Noncanonical source row index')
    if len(distances) != len(members) or not np.array_equal(distances.membership_row, np.arange(len(members))):
        raise ValueError('Membership distance identity differs')
    if features.target_id.duplicated().any() or features.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate target identity')
    if cases.case_id.duplicated().any() or set(cases.case_id) != set(masks):
        raise ValueError('Mask/case identity differs')
    selected = members.loc[members.pool.eq(pool) & members.minimum_native.eq(5) & members.sample_rank.le(256)].copy()
    pop = populations.loc[populations.pool.eq(pool) & populations.minimum_native.eq(5)].copy()
    if pop.case_id.duplicated().any() or set(pop.case_id) != set(cases.case_id):
        raise ValueError('Incomplete min5 population')
    case = pop[['case_id', 'N', 'n_256', 'ipw_256']].merge(cases[['case_id', 'arm']], on='case_id', validate='one_to_one')
    case = case.sort_values('case_id').reset_index(drop=True)
    case['date'] = day; case['pool'] = pool; case['minimum_native'] = 5
    if (case.N < 0).any() or not np.array_equal(case.n_256, np.minimum(case.N, 256)):
        raise ValueError('Population/sample count differs')
    for row in case.itertuples():
        sub = selected.loc[selected.case_id.eq(row.case_id)]
        if not np.array_equal(np.sort(sub.sample_rank), np.arange(1, row.n_256 + 1)) or sub.target_id.duplicated().any():
            raise ValueError('Min5 rank prefix differs')
        if row.N and (not np.isfinite(row.ipw_256) or row.ipw_256 != row.N / row.n_256):
            raise ValueError('Population weight differs')
        if not row.N and not np.isnan(row.ipw_256):
            raise ValueError('Empty population weight differs')
    if not set(selected.case_id) <= set(case.case_id):
        raise ValueError('Unknown membership case')
    n1 = populations.loc[populations.pool.eq(pool) & populations.minimum_native.eq(1)].set_index('case_id')
    if n1.index.duplicated().any() or set(n1.index) != set(case.case_id) or (case.N.to_numpy() > n1.loc[case.case_id, 'N'].to_numpy()).any():
        raise ValueError('Min5 population not nested in full min1 population')
    targets = features.set_index('target_id').loc[np.sort(selected.target_id.unique())].reset_index()
    grid = targets.flat_grid_index.to_numpy(int)
    if (grid < 0).any() or (grid >= len(allowed)).any() or not allowed[grid].all():
        raise ValueError('Geographic exclusion failed')
    if (targets.observed_native_pixels < 5).any() or (targets.observed_native_pixels > targets.geometry_native_pixels).any():
        raise ValueError('Native eligibility failed')
    if not np.isfinite(targets[['maiac_aod'] + feature_names].to_numpy()).all():
        raise ValueError('Nonfinite evaluation data')
    token_day = pd.Timestamp(day).strftime('%Y%j')
    if not targets.orbit_token.str.startswith(token_day).all() or not pd.to_datetime(targets.overpass_utc_ns).dt.strftime('%Y-%m-%d').eq(day).all():
        raise ValueError('Orbit date identity differs')
    targets['date'] = day
    tmap = pd.Series(np.arange(len(targets)), index=targets.target_id)
    cmap = pd.Series(np.arange(len(case)), index=case.case_id)
    links = pd.DataFrame({'eval_row': selected.target_id.map(tmap).to_numpy('i8'),
                          'case_row': selected.case_id.map(cmap).to_numpy('i8'),
                          'sample_rank': selected.sample_rank.to_numpy('u2'),
                          'membership_row': selected.index.to_numpy('i8')})
    for w in WINDOWS:
        for name in (f'distance_km_{w}', f'support_cells_{w}', f'nearest_grid_index_{w}'):
            links[name] = distances.loc[selected.index, name].to_numpy()
        d = links[f'distance_km_{w}'].to_numpy(); count = links[f'support_cells_{w}'].to_numpy(); nearest = links[f'nearest_grid_index_{w}'].to_numpy()
        if np.isnan(d).any() or (d < 0).any() or (count < 0).any() or not np.array_equal(np.isposinf(d), count == 0) or not np.array_equal(nearest == -1, count == 0):
            raise ValueError('Support/no-support identity differs')
    if ((links.distance_km_0 < links.distance_km_10) | (links.distance_km_10 < links.distance_km_30)
        | (links.support_cells_0 > links.support_cells_10) | (links.support_cells_10 > links.support_cells_30)).any():
        raise ValueError('Nested temporal support differs')
    for i, row in case.iterrows():
        q = links.loc[links.case_row.eq(i), 'eval_row'].to_numpy(int)
        if not np.asarray(masks[row.case_id], dtype=bool)[grid[q]].all():
            raise ValueError('Target outside full withheld mask')
    return targets, links, case
