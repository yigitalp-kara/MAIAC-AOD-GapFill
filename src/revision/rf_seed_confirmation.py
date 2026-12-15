"""Validation and descriptive statistics for the registered RF seed sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rf_stage_a import POOLS
from .rf_refinement import rank_refinement


def verified_candidates(scores, refinement_candidates, recorded):
    if (scores.balanced_mse < 0).any():
        raise ValueError('Negative refinement risk')
    _, selected = rank_refinement(scores, refinement_candidates)
    fields = {'architecture', 'sampling_arm'}
    if any(set(c) != fields for c in recorded['candidates']):
        raise ValueError('Invalid confirmation candidate identity')
    keys = lambda rows: [(r['architecture'], r['sampling_arm']) for r in rows]
    actual = keys(recorded['candidates'])
    if len(actual) != len(set(actual)) or set(actual) != set(keys(selected)):
        raise ValueError('Confirmation candidates differ from complete refinement')
    if (recorded['training_cap'], recorded['pools'], recorded['seeds'], recorded['existing_seed'],
            recorded['pending_seeds'], recorded['production_selection']) != (
                1024, list(POOLS), [42, 1729, 20261206], 42, [1729, 20261206], False):
        raise ValueError('Confirmation scope differs')
    return selected


def paired_seed_risk(current_cases, current_risk, previous_cases, previous_risk,
                     current_id, previous_id, seed, case_columns):
    if not current_cases[case_columns].equals(previous_cases[case_columns]):
        raise ValueError('Seed comparison case populations differ')
    if list(current_risk.columns) != [current_id] or list(previous_risk.columns) != [previous_id]:
        raise ValueError('Seed comparison model identity differs')
    if not current_risk.index.equals(previous_risk.index) or current_risk.index.has_duplicates:
        raise ValueError('Seed comparison scoring dates differ')
    if seed not in (1729, 20261206):
        raise ValueError('Unregistered new seed')
    paired = pd.DataFrame({'seed_42': previous_risk[previous_id], 'seed_' + str(seed): current_risk[current_id]})
    if len(paired) == 0 or not np.isfinite(paired.to_numpy()).all() or (paired.to_numpy() < 0).any():
        raise ValueError('Invalid paired daily risk')
    base, new = np.sqrt(paired.mean()).to_numpy()
    return paired, {'seed_42_balanced_rmse': float(base), 'current_seed_balanced_rmse': float(new),
                    'rmse_difference_from_seed_42': float(new-base), 'paired_scorable_dates': len(paired)}


def summarize_seeds(scores, candidates, seeds=(42, 1729, 20261206)):
    pairs = {(c['architecture'], c['sampling_arm']) for c in candidates}
    expected = {(p, a, arm, seed) for p in POOLS for a, arm in pairs for seed in seeds}
    actual = set(zip(scores.pool, scores.architecture, scores.sampling_arm, scores.seed))
    if (len(pairs) != len(candidates) or not 2 <= len(pairs) <= 4 or actual != expected or len(scores) != len(expected)
            or not np.isfinite(scores.balanced_mse).all() or (scores.balanced_mse < 0).any()):
        raise ValueError('Incomplete seed-by-candidate-by-pool scope')
    if not np.allclose(scores.balanced_rmse, np.sqrt(scores.balanced_mse), rtol=1e-13, atol=1e-15):
        raise ValueError('RMSE and MSE disagree')
    context = scores.groupby(['architecture', 'sampling_arm', 'seed'], as_index=False).balanced_mse.mean()
    context = context.rename(columns={'balanced_mse': 'mean_four_context_mse'})
    context['balanced_rmse_four_contexts'] = np.sqrt(context.mean_four_context_mse)
    rows = []
    for (architecture, arm), group in context.groupby(['architecture', 'sampling_arm'], sort=True):
        rmse = group.balanced_rmse_four_contexts
        rows.append({'architecture': architecture, 'sampling_arm': arm, 'seeds': len(group),
                     'mean_seed_rmse': float(rmse.mean()), 'sd_seed_rmse': float(rmse.std(ddof=1)),
                     'min_seed_rmse': float(rmse.min()), 'max_seed_rmse': float(rmse.max()),
                     'sqrt_mean_seed_mse': float(np.sqrt(group.mean_four_context_mse.mean())),
                     'seed_42_rmse': float(group.loc[group.seed.eq(42), 'balanced_rmse_four_contexts'].iloc[0]),
                     'ensemble_prediction_metric': False, 'production_selection': False})
    return context, pd.DataFrame(rows)
