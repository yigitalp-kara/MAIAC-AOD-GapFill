"""Registered 1024-row refinement and unchanged-target training-size comparison."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
from .rf_stage_a import POOLS, ANCHORS, training_block
from .rf_stage_b import enriched_block


def verify_candidate_selection(recorded, recomputed):
    def keys(rows):
        if len(rows) != 16 or any(set(row) != {'architecture', 'sampling_arm'} for row in rows):
            raise ValueError('Registered candidate selection differs')
        result = [(row['architecture'], row['sampling_arm']) for row in rows]
        if len(set(result)) != 16:
            raise ValueError('Duplicate registered candidate')
        return set(result)
    # JSON sorts dictionary keys, but list order survives. Model identities,
    # rather than the iteration order of the architecture dictionary, define
    # the selection. Preserve the recorded list for execution and provenance.
    if keys(recorded) != keys(recomputed):
        raise ValueError('Registered candidate selection differs')
    return deepcopy(recorded)


def refinement_blocks(source, sampling, pool, allowed, features, day, quota_weights):
    # Adapt only a private metadata copy to the validated stratum kernel. The
    # original screening quotas and all source files remain unchanged.
    adapted = deepcopy(sampling)
    meta = adapted['enriched'][pool + '_n1']
    if 'tuning_refinement' not in meta['stage_n_h']:
        raise ValueError('Missing registered refinement quotas')
    meta['stage_n_h']['screening'] = list(meta['stage_n_h']['tuning_refinement'])
    natural, natural_meta = training_block(source, sampling, pool, allowed, features, day, cap=1024)
    enriched, enriched_meta = enriched_block(source, adapted, pool, allowed, features, day, quota_weights, cap=1024)
    if any(natural_meta[key] != enriched_meta[key] for key in ('N', 'n')):
        raise ValueError('Refinement sampling budgets differ')
    enriched_meta['sampling_stage'] = 'tuning_refinement'
    return natural, enriched, natural_meta, enriched_meta


def verify_nested_rows(natural, enriched, old_natural, old_enriched, pool, features):
    columns = ['date', 'orbit_token', 'flat_grid_index', 'maiac_aod', 'observed_native_pixels', 'overpass_utc_ns'] + features
    columns = list(dict.fromkeys(columns))
    if len(natural) < len(old_natural):
        raise ValueError('Natural sample shrank')
    for col in columns:
        if not np.array_equal(natural[col].iloc[:len(old_natural)].to_numpy(), old_natural[col].to_numpy()):
            raise ValueError('Natural screening prefix changed: ' + col)
    for h in range(8):
        prior = old_enriched[old_enriched.aod_stratum == h]
        current = enriched[enriched.aod_stratum == h]
        if len(current) < len(prior):
            raise ValueError('Enriched stratum sample shrank')
        for col in columns + ['aod_stratum', 'rank_enriched_' + pool + '_n1']:
            if not np.array_equal(current[col].iloc[:len(prior)].to_numpy(), prior[col].to_numpy()):
                raise ValueError('Enriched screening prefix changed: ' + col)


def compare_training_sizes(current_cases, current_risk, previous_cases, previous_risk, model_id, case_columns):
    if not current_cases[case_columns].equals(previous_cases[case_columns]):
        raise ValueError('Training-size comparison case populations differ')
    if list(current_risk.columns) != [model_id] or list(previous_risk.columns) != [model_id]:
        raise ValueError('Training-size comparison model identity differs')
    if not current_risk.index.equals(previous_risk.index):
        raise ValueError('Training-size comparison scoring dates differ')
    paired = pd.DataFrame({'stage_b_256': previous_risk[model_id], 'refinement_1024': current_risk[model_id]})
    if not np.isfinite(paired.to_numpy()).all() or (paired.to_numpy() < 0).any():
        raise ValueError('Invalid paired daily risk')
    old = float(np.sqrt(paired.stage_b_256.mean())); new = float(np.sqrt(paired.refinement_1024.mean()))
    return paired, {'stage_b_256_balanced_rmse': old, 'refinement_1024_balanced_rmse': new,
                    'rmse_difference_1024_minus_256': new-old, 'paired_scorable_dates': len(paired)}


def rank_refinement(scores, candidates):
    pairs = {(c['architecture'], c['sampling_arm']) for c in candidates}
    expected = {(p, a, arm) for p in POOLS for a, arm in pairs}
    actual = set(zip(scores.pool, scores.architecture, scores.sampling_arm))
    if len(candidates) != 16 or len(pairs) != 16 or len(scores) != 64 or actual != expected or not np.isfinite(scores.balanced_mse).all():
        raise ValueError('Incomplete registered 64-fit refinement')
    ranking = scores.groupby(['architecture', 'sampling_arm'], as_index=False).balanced_mse.mean()
    ranking = ranking.rename(columns={'balanced_mse': 'mean_four_context_mse'})
    ranking['balanced_rmse_four_contexts'] = np.sqrt(ranking.mean_four_context_mse)
    ranking = ranking.sort_values(['mean_four_context_mse', 'architecture', 'sampling_arm']).reset_index(drop=True)
    confirmation = ranking[['architecture', 'sampling_arm']].head(2).to_dict('records')
    for anchor in ANCHORS:
        if (anchor, 'natural') not in pairs:
            raise ValueError('Natural reference anchor absent')
        row = {'architecture': anchor, 'sampling_arm': 'natural'}
        if row not in confirmation:
            confirmation.append(row)
    return ranking, confirmation
