"""Minimum-five-native training sensitivity with unchanged evaluation targets."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .rf_stage_a import POOLS, ANCHORS


def training_block(source, sampling, pool, allowed, features, day, cap=1024):
    if pool not in POOLS or cap < 1 or not '2003-01-01' <= day <= '2016-12-17':
        raise ValueError('Training pool/cap/date forbidden')
    # Use the original n5 reservoir, not an n5 filter of an n1 sample.
    rank = 'rank_' + pool + '_n5'; meta = sampling['natural'][pool + '_n5']
    N = int(meta['N']); n = min(cap, N)
    if N < 0 or int(meta['n']) < n:
        raise ValueError('Insufficient registered n5 reservoir')
    chosen = source[source[rank].between(1, cap)].sort_values(rank).copy()
    if len(chosen) != n or not np.array_equal(chosen[rank], np.arange(1, n+1)):
        raise ValueError('Natural n5 rank/population differs')
    ids = chosen.flat_grid_index.to_numpy(dtype=int)
    if (ids < 0).any() or (ids >= len(allowed)).any():
        raise ValueError('Training grid index outside domain')
    if n and (not allowed[ids].all() or not chosen.training_sample.astype(bool).all()
              or not chosen.training_eligible.astype(bool).all() or not chosen.date.eq(day).all()
              or (chosen.observed_native_pixels < 5).any()):
        raise ValueError('Training geographic/date/native exclusion failed')
    if chosen.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate training target')
    if not np.isfinite(chosen[features+['maiac_aod']].to_numpy()).all():
        raise ValueError('Nonfinite training data')
    columns = list(dict.fromkeys(['date', 'orbit_token', 'flat_grid_index', 'maiac_aod',
                                 'overpass_utc_ns', 'observed_native_pixels', rank]+features))
    block = chosen[columns].reset_index(drop=True)
    block['weight'] = np.full(n, 1/n if n else 0., dtype='f8')
    return block, {'date': day, 'pool': pool, 'minimum_native': 5, 'N': N, 'n': n,
                   'date_weight': 1. if n else 0., 'inclusion_probability': n/N if N else 0.}


def compare_native(current_cases, current_risk, previous_cases, previous_risk, model_id, case_columns):
    if not current_cases[case_columns].equals(previous_cases[case_columns]):
        raise ValueError('Native-sensitivity case populations differ')
    for risk in (previous_risk, current_risk):
        if (list(risk.columns) != [model_id] or risk.index.has_duplicates
                or not risk.index.equals(previous_risk.index)):
            raise ValueError('Native-sensitivity model/scoring dates differ')
    paired = pd.DataFrame({'train_native_1': previous_risk[model_id], 'train_native_5': current_risk[model_id]})
    if not len(paired) or not np.isfinite(paired.to_numpy()).all() or (paired.to_numpy() < 0).any():
        raise ValueError('Invalid native-sensitivity risk')
    old, new = np.sqrt(paired.mean()).to_numpy()
    return paired, {'native_1_balanced_rmse': float(old), 'native_5_balanced_rmse': float(new),
                    'rmse_difference_native_5_minus_1': float(new-old), 'paired_scorable_dates': len(paired)}


def validate_scores(scores):
    expected = {(p, a, n) for p in POOLS for a in ANCHORS for n in (1, 5)}
    if (len(scores) != 16 or set(zip(scores.pool, scores.architecture, scores.training_minimum_native)) != expected
            or not scores.sampling_arm.eq('natural').all() or not scores.seed.eq(42).all()
            or not scores.training_cap.eq(1024).all() or not scores.evaluation_minimum_native.eq(1).all()):
        raise ValueError('Incomplete registered native-sensitivity scope')
    if not scores.reused.eq(scores.training_minimum_native.eq(1)).all():
        raise ValueError('Existing n1 fits must be reused')
    if not np.isfinite(scores.balanced_mse).all() or (scores.balanced_mse < 0).any():
        raise ValueError('Invalid native-sensitivity scores')
    if not np.allclose(scores.balanced_rmse, np.sqrt(scores.balanced_mse), rtol=1e-13, atol=1e-15):
        raise ValueError('Native-sensitivity RMSE differs')
