"""Identity-defined fusion comparisons on common UTC-date clusters."""
from itertools import combinations
import numpy as np
import pandas as pd
from .balanced_statistics import balanced_date_mse

POOLS = ('primary', 'west', 'central', 'east')
CONTEXTS = (*POOLS, 'four_contexts')
FACTORS = ('base', 'gate', 'L', 'aspect', 'taper_end', 'density_constant')
KEYS = ('base', 'branch', 'gate', 'L', 'aspect', 'taper_end', 'density_constant')


def fusion_id(recipe, pool):
    return 'fusion::'+recipe+'::'+pool


def catalogue(recipes, rf_catalogue):
    if len({r['recipe'] for r in recipes}) != len(recipes): raise ValueError('Duplicate fusion recipe')
    external = rf_catalogue[rf_catalogue.cohort.isin(['baseline', 'refinement'])].copy()
    records = []
    for pool in CONTEXTS:
        part = external[external.pool == pool]
        if len(part) != 18 or part.cohort.value_counts().to_dict() != {'refinement': 16, 'baseline': 2}:
            raise ValueError('All sixteen RF and two CAMS references required in every context')
        for recipe in recipes:
            records.append(dict(result_id=fusion_id(recipe['recipe'], pool), pool=pool, kind='fusion', **recipe))
        for row in part.to_dict('records'):
            records.append(dict(result_id=row['result_id'], pool=pool, kind=row['cohort'],
                recipe=None, base=row['architecture']+'__'+row['sampling_arm'], branch='external_reference',
                gate=None, L=None, aspect=None, taper_end=None, density_constant=None, kernel=None,
                architecture=row['architecture'], sampling_arm=row['sampling_arm']))
    result = pd.DataFrame(records).sort_values('result_id').reset_index(drop=True)
    if result.result_id.duplicated().any(): raise ValueError('Duplicate result identity')
    return result


def contrast_catalogue(recipes, meta):
    lookup = {tuple(r[k] for k in KEYS): r for r in recipes}
    if len(lookup) != len(recipes): raise ValueError('Ambiguous recipe parameters')
    pairs = {}
    def add(candidate, reference, pool, family):
        if candidate == reference: raise ValueError('Self comparison')
        key = (candidate, reference, pool)
        pairs.setdefault(key, set()).add(family)
    def matched(r, **changes):
        wanted = {**r, **changes}
        key = tuple(wanted[k] for k in KEYS)
        if key not in lookup: raise ValueError('Missing matched component reference')
        return lookup[key]['recipe']
    for pool in CONTEXTS:
        references = meta[(meta.pool == pool) & meta.kind.isin(['baseline', 'refinement'])]
        for r in recipes:
            candidate = fusion_id(r['recipe'], pool)
            for ref in references.itertuples(): add(candidate, ref.result_id, pool, 'versus_all_rf_and_cams_references')
            if r['base'] is not None and r['branch'] != 'background':
                ref = matched(r, branch='background', gate=None, L=None, aspect=None, taper_end=None, density_constant=None)
                add(candidate, fusion_id(ref, pool), pool, 'versus_own_unchanged_rf')
            if r['branch'] == 'gate_fusion':
                ref = matched(r, branch='gate', L=None, aspect=None, taper_end=None, density_constant=None)
                add(candidate, fusion_id(ref, pool), pool, 'fusion_added_to_same_gate')
                ref = matched(r, branch='fusion', gate=None)
                add(candidate, fusion_id(ref, pool), pool, 'gate_added_to_same_fusion')
            if r['branch'] in ('fusion', 'gate_fusion'):
                ref = matched(r, base=None, branch='spatial_only', gate=None, aspect=1)
                add(candidate, fusion_id(ref, pool), pool, 'versus_isotropic_spatial_only')
        # Every unordered pair of levels for each axis with all other recipe
        # coordinates fixed. Numeric candidate is the larger level; base-family
        # comparisons use lexical identity and are descriptive, not causal.
        for factor in FACTORS:
            groups = {}
            for r in recipes:
                if r[factor] is None: continue
                key = tuple(r[k] for k in KEYS if k != factor)
                groups.setdefault(key, []).append(r)
            for group in groups.values():
                for reference, candidate in combinations(sorted(group, key=lambda r: r[factor]), 2):
                    add(fusion_id(candidate['recipe'], pool), fusion_id(reference['recipe'], pool), pool, 'axis_'+factor)
    rows = [dict(candidate=c, reference=r, pool=p, family=';'.join(sorted(f))) for (c, r, p), f in pairs.items()]
    result = pd.DataFrame(rows).sort_values(['pool', 'candidate', 'reference']).reset_index(drop=True)
    result.insert(0, 'contrast_id', [f'fusion_contrast_{i:06d}' for i in range(len(result))])
    positions = meta.set_index('result_id').pool
    if not result.candidate.isin(positions.index).all() or not result.reference.isin(positions.index).all(): raise ValueError('Unknown comparison result')
    if not (positions.loc[result.candidate].to_numpy() == result.pool.to_numpy()).all() or not (positions.loc[result.reference].to_numpy() == result.pool.to_numpy()).all():
        raise ValueError('Unpaired geographic context')
    return result


def audit_case_risks(stats, canonical, model_ids, stored_risk, stored_coverage):
    if canonical.case_id.duplicated().any() or stats.duplicated(['model', 'case_id']).any(): raise ValueError('Duplicate case identity')
    index = pd.MultiIndex.from_product([model_ids, canonical.case_id], names=['model', 'case_id'])
    if len(stats) != len(index) or set(stats.model) != set(model_ids): raise ValueError('Incomplete model/case scope')
    ordered = stats.set_index(['model', 'case_id']).reindex(index).reset_index()
    expected = pd.concat([canonical] * len(model_ids), ignore_index=True)
    try: pd.testing.assert_frame_equal(ordered[list(canonical)], expected, check_dtype=False)
    except AssertionError as exc: raise ValueError('Canonical target populations differ') from exc
    if not np.array_equal(ordered.target_rows, expected.n_256) or not np.array_equal(ordered.finite_predictions, expected.n_256):
        raise ValueError('Target sample counts differ')
    np.testing.assert_allclose(ordered.weight_sum, expected.N, rtol=1e-13, atol=1e-12)
    risks, coverage, diagnostics = balanced_date_mse(ordered, model_ids)
    pd.testing.assert_frame_equal(risks, stored_risk, rtol=1e-13, atol=1e-15)
    pd.testing.assert_frame_equal(coverage, stored_coverage)
    return risks, coverage, diagnostics


def append_contexts(raw, recipes, external, meta, dates):
    if raw.index.tolist() != dates or external.index.tolist() != dates or raw.columns.has_duplicates or external.columns.has_duplicates:
        raise ValueError('Common date/column identity differs')
    pieces = [raw]
    four = {}
    for r in recipes:
        ids = [fusion_id(r['recipe'], pool) for pool in POOLS]
        if not set(ids) <= set(raw): raise ValueError('Missing fusion geographic context')
        four[fusion_id(r['recipe'], 'four_contexts')] = raw[ids].mean(axis=1).to_numpy()
    pieces += [pd.DataFrame(four, index=raw.index), external]
    full = pd.concat(pieces, axis=1)
    if full.columns.has_duplicates or set(full) != set(meta.result_id): raise ValueError('Incomplete result catalogue')
    full = full.loc[:, meta.result_id]
    if not np.isfinite(full.to_numpy()).all() or (full.to_numpy() < 0).any(): raise ValueError('Invalid complete date risks')
    return full
