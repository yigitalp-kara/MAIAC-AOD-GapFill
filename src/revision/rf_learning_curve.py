"""Nested 2048-row training samples and matched-target learning curves."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
from .rf_stage_a import training_block
from .rf_stage_b import enriched_block


def learning_blocks(source, sampling, allowed, features, day, quota_weights):
    adapted = deepcopy(sampling)
    meta = adapted['enriched']['primary_n1']
    if 'final_training' not in meta['stage_n_h']:
        raise ValueError('Missing registered 2048-row quotas')
    meta['stage_n_h']['screening'] = list(meta['stage_n_h']['final_training'])
    natural, nmeta = training_block(source, sampling, 'primary', allowed, features, day, cap=2048)
    enriched, emeta = enriched_block(source, adapted, 'primary', allowed, features, day, quota_weights, cap=2048)
    if any(nmeta[k] != emeta[k] for k in ('N', 'n')):
        raise ValueError('Learning-curve sampling budgets differ')
    emeta['sampling_stage'] = 'final_training'
    return natural, enriched, nmeta, emeta


def compare_caps(cases_by_cap, risks_by_cap, model_id, case_columns):
    caps = (256, 1024, 2048)
    if set(cases_by_cap) != set(caps) or set(risks_by_cap) != set(caps):
        raise ValueError('All three registered training caps required')
    first_cases = cases_by_cap[256][case_columns]; first_risk = risks_by_cap[256]
    for cap in caps:
        risk = risks_by_cap[cap]
        if not cases_by_cap[cap][case_columns].equals(first_cases):
            raise ValueError('Learning-curve case populations differ')
        if list(risk.columns) != [model_id] or risk.index.has_duplicates or not risk.index.equals(first_risk.index):
            raise ValueError('Learning-curve model or scoring dates differ')
    paired = pd.DataFrame({'cap_' + str(cap): risks_by_cap[cap][model_id] for cap in caps})
    if not len(paired) or not np.isfinite(paired.to_numpy()).all() or (paired.to_numpy() < 0).any():
        raise ValueError('Invalid learning-curve risks')
    rmse = {cap: float(np.sqrt(paired['cap_' + str(cap)].mean())) for cap in caps}
    return paired, {**{'rmse_' + str(cap): rmse[cap] for cap in caps},
                    'rmse_difference_2048_minus_256': rmse[2048]-rmse[256],
                    'rmse_difference_2048_minus_1024': rmse[2048]-rmse[1024],
                    'paired_scorable_dates': len(paired)}


def validate_curve_scores(scores, candidates):
    pairs = {(c['architecture'], c['sampling_arm']) for c in candidates}
    expected = {(a, arm, cap) for a, arm in pairs for cap in (256, 1024, 2048)}
    actual = set(zip(scores.architecture, scores.sampling_arm, scores.training_cap))
    if (not 2 <= len(candidates) <= 4 or len(pairs) != len(candidates) or len(scores) != len(expected)
            or actual != expected or not scores.pool.eq('primary').all() or not scores.seed.eq(42).all()):
        raise ValueError('Incomplete registered learning-curve scope')
    if not np.isfinite(scores.balanced_mse).all() or (scores.balanced_mse < 0).any():
        raise ValueError('Invalid learning-curve score')
    if not np.allclose(scores.balanced_rmse, np.sqrt(scores.balanced_mse), rtol=1e-13, atol=1e-15):
        raise ValueError('Learning-curve RMSE and MSE disagree')
    if not scores.reused.eq(scores.training_cap.ne(2048)).all():
        raise ValueError('Existing training-size results must be reused')
