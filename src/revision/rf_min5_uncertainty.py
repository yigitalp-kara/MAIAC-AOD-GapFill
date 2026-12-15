"""Score-independent catalogue and complete paired min5 risk assembly."""
from itertools import combinations
import numpy as np
import pandas as pd
from .rf_stage_a import score_cases

POOLS = ('primary', 'west', 'central', 'east')
CONTEXTS = (*POOLS, 'four_contexts')


def candidate_key(row):
    return '::'.join(str(row[k]) for k in ('kind', 'training_minimum_native', 'architecture', 'sampling_arm'))


def catalogue(models):
    rows = []
    for m in models:
        native = m['training_minimum_native']
        if native not in (1, 5) or m['pool'] not in POOLS: raise ValueError('Unexpected forest identity')
        row = {k:m[k] for k in ('pool', 'architecture', 'sampling_arm', 'training_minimum_native')}
        row.update(kind='forest', source_result_id=m['result_id'], source_kind='models', order_group=native)
        rows.append(row)
    for pool in POOLS:
        for baseline in ('cams', 'cams_development_bias'):
            rows.append(dict(pool=pool, architecture=baseline, sampling_arm='none', training_minimum_native=0,
                kind='baseline', source_result_id=pool+'__'+baseline, source_kind='baselines', order_group=0))
    for r in rows:
        r['candidate_id'] = candidate_key(r)
        r['result_id'] = 'eval_native5::'+r['candidate_id']+'::'+r['pool']
        r['member_ids'] = []
    raw = pd.DataFrame(rows)
    if len(raw) != 80 or raw.result_id.duplicated().any() or raw.source_result_id.duplicated().any():
        raise ValueError('Exactly 72 unique forests and eight baselines required')
    for pool in POOLS:
        part = raw[raw.pool.eq(pool)]
        if part.training_minimum_native.value_counts().to_dict() != {1:16, 5:2, 0:2}:
            raise ValueError('Incomplete fixed native1/native5/baseline scope')
        for anchor in part[part.training_minimum_native.eq(5)].to_dict('records'):
            matched = part[part.training_minimum_native.eq(1) & part.architecture.eq(anchor['architecture']) & part.sampling_arm.eq(anchor['sampling_arm'])]
            if len(matched) != 1: raise ValueError('Matching native1 training anchor required')
    for _, group in raw.groupby('candidate_id', sort=True):
        if set(group.pool) != set(POOLS) or len(group) != 4: raise ValueError('Incomplete four-context candidate')
        row = group.iloc[0].to_dict()
        row.update(pool='four_contexts', source_result_id=None, source_kind='derived',
            result_id='eval_native5::'+row['candidate_id']+'::four_contexts',
            member_ids=group.set_index('pool').loc[list(POOLS), 'result_id'].tolist())
        rows.append(row)
    meta = pd.DataFrame(rows).sort_values('result_id').reset_index(drop=True)
    if len(meta) != 100: raise ValueError('Exactly 100 complete report series required')
    return meta


def contrast_catalogue(meta):
    rows = []
    if meta.result_id.duplicated().any(): raise ValueError('Duplicate report identity')
    for pool in CONTEXTS:
        part = meta[meta.pool.eq(pool)].sort_values(['order_group', 'candidate_id'])
        if len(part) != 20: raise ValueError('All twenty candidates required in every context')
        for reference, candidate in combinations(part.to_dict('records'), 2):
            matched = (candidate['training_minimum_native'] == 5 and reference['training_minimum_native'] == 1
                and candidate['architecture'] == reference['architecture'] and candidate['sampling_arm'] == reference['sampling_arm'])
            rows.append(dict(pool=pool, candidate=candidate['result_id'], reference=reference['result_id'],
                family='all_pairs;matched_native5_minus_native1_training' if matched else 'all_pairs',
                matched_training_native5_minus_native1=matched))
    out = pd.DataFrame(rows).sort_values(['pool', 'candidate', 'reference']).reset_index(drop=True)
    out.insert(0, 'contrast_id', [f'min5_contrast_{i:04d}' for i in range(len(out))])
    if len(out) != 950 or int(out.matched_training_native5_minus_native1.sum()) != 10:
        raise ValueError('Incomplete paired or matched-anchor comparisons')
    return out


def append_contexts(raw, meta, dates):
    base = meta[meta.source_kind.ne('derived')]
    if raw.columns.has_duplicates or set(raw) != set(base.result_id) or raw.index.tolist() != list(dates):
        raise ValueError('Complete common target/date identities required')
    if not np.isfinite(raw.to_numpy()).all() or (raw.to_numpy() < 0).any(): raise ValueError('Invalid daily risk')
    output = raw.copy()
    for row in meta[meta.source_kind.eq('derived')].to_dict('records'):
        output[row['result_id']] = raw[row['member_ids']].mean(axis=1)
    return output.loc[:, meta.result_id]


def audit_source_risk(stats, canonical, model_id, stored_risk, stored_coverage):
    # Case names repeat on every date. Their full identity is (UTC date, case).
    keys = ['date', 'case_id']
    if canonical.duplicated(keys).any() or stats.duplicated(keys).any(): raise ValueError('Duplicate date/case identity')
    if len(stats) != len(canonical) or set(stats.model) != {model_id}: raise ValueError('Incomplete model/case scope')
    wanted = pd.MultiIndex.from_frame(canonical[keys])
    ordered = stats.set_index(keys).reindex(wanted).reset_index()
    expected = canonical.reset_index(drop=True)
    try: pd.testing.assert_frame_equal(ordered[list(canonical)], expected, check_dtype=False)
    except AssertionError as exc: raise ValueError('Canonical target populations differ') from exc
    if not np.array_equal(ordered.target_rows, expected.n_256) or not np.array_equal(ordered.finite_predictions, expected.n_256):
        raise ValueError('Target sample counts differ')
    np.testing.assert_allclose(ordered.weight_sum, expected.N, rtol=1e-13, atol=1e-12)
    score, risks, coverage = score_cases(ordered, model_id)
    pd.testing.assert_frame_equal(risks, stored_risk, rtol=1e-13, atol=1e-15)
    pd.testing.assert_frame_equal(coverage, stored_coverage)
    return risks, coverage, score
