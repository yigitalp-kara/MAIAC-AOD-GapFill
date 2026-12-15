"""Feature/target/sampling factorial with matched budgets and equal-date risk."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .full_sampling import quotas, strata
from .rf_stage_a import POOLS

ARMS = ('natural', 'enriched', 'enriched_ipw')
FEATURE_SETS = ('raw_with_coordinates', 'raw_without_coordinates',
                'derived_with_coordinates', 'derived_without_coordinates')


def architectures(protocol):
    result = {}
    complete = protocol['feature_sets']['derived_with_coordinates']
    for target in ('direct', 'residual'):
        for name in FEATURE_SETS:
            features = protocol['feature_sets'][name]
            expected = (28 if name.startswith('raw') else 42) - (2 if 'without' in name else 0)
            if len(features) != expected or len(set(features)) != len(features) or not set(features) <= set(complete):
                raise ValueError('Invalid registered feature set')
            if 'is_land' not in features or (('lat' in features or 'lon' in features) != ('without' not in name)):
                raise ValueError('Coordinate feature policy differs')
            result[target + '_' + name] = {'target': target, 'feature_set': name, 'features': features}
    return result


def enriched_block(source, sampling, pool, allowed, features, day, quota_weights, cap=256):
    if not 2003 <= int(day[:4]) <= 2016:
        raise ValueError('Training year forbidden')
    meta = sampling['enriched'][pool + '_n1']
    counts = np.asarray(meta['N_h'], dtype='i8')
    n_h = np.asarray(meta['stage_n_h']['screening'], dtype='i8')
    if meta.get('phase_purged', False) or counts.shape != (8,) or n_h.shape != (8,):
        raise ValueError('Invalid enriched population')
    N = int(counts.sum())
    if N != int(sampling['natural'][pool + '_n1']['N']) or not np.array_equal(n_h, quotas(counts, quota_weights, cap)):
        raise ValueError('Quota or matched population differs')
    rank = 'rank_enriched_' + pool + '_n1'
    pieces = []
    for h, count in enumerate(n_h):
        block = source[(source.aod_stratum == h) & source[rank].between(1, int(count))].sort_values(rank).copy()
        if len(block) != count or not np.array_equal(block[rank], np.arange(1, count + 1)):
            raise ValueError('Enriched stratum rank differs')
        if count:
            block['weight_enriched'] = 1. / int(n_h.sum())
            block['weight_ipw'] = (int(counts[h]) / int(count)) / N
        else:
            block['weight_enriched'] = pd.Series(dtype='f8')
            block['weight_ipw'] = pd.Series(dtype='f8')
        pieces.append(block)
    chosen = pd.concat(pieces, ignore_index=True)
    ids = chosen.flat_grid_index.to_numpy(dtype=int)
    if len(chosen) != min(cap, N):
        raise ValueError('Matched training budget differs')
    if len(chosen) and (not allowed[ids].all() or not chosen.training_sample.astype(bool).all()
                       or not chosen.training_eligible.astype(bool).all() or not chosen.date.eq(day).all()
                       or (chosen.observed_native_pixels < 1).any()):
        raise ValueError('Training geographic/date/native exclusion failed')
    if chosen.duplicated(['orbit_token', 'flat_grid_index']).any():
        raise ValueError('Duplicate enriched target')
    if not np.isfinite(chosen[features + ['maiac_aod']].to_numpy(dtype='f8')).all():
        raise ValueError('Nonfinite enriched data')
    if not np.array_equal(strata(chosen.maiac_aod, chosen.is_land), chosen.aod_stratum):
        raise ValueError('Enriched stratum assignment differs')
    for column in ('weight_enriched', 'weight_ipw'):
        if len(chosen) and ((chosen[column] <= 0).any() or not np.isclose(chosen[column].sum(), 1., rtol=0, atol=1e-14)):
            raise ValueError('Enriched date weights differ')
    columns = list(dict.fromkeys(['date', 'orbit_token', 'flat_grid_index', 'maiac_aod',
                                 'overpass_utc_ns', 'observed_native_pixels', 'aod_stratum', rank]
                                + features + ['weight_enriched', 'weight_ipw']))
    return chosen[columns], {'date': day, 'pool': pool, 'N': N, 'n': len(chosen),
                             'N_h': counts.tolist(), 'n_h': n_h.tolist()}


def fit_factorial(X, y, cams, weights, all_features, architecture, setting, defaults, seed, n_jobs):
    names = architecture['features']
    if architecture['target'] not in ('direct', 'residual') or len(set(names)) != len(names) or not set(names) <= set(all_features):
        raise ValueError('Invalid factorial architecture')
    indices = [all_features.index(f) for f in names]
    X = np.asarray(X, dtype='f4'); y = np.asarray(y, dtype='f8')
    cams = np.asarray(cams, dtype='f8'); weights = np.asarray(weights, dtype='f8')
    if X.shape != (len(y), len(all_features)) or cams.shape != y.shape or weights.shape != y.shape:
        raise ValueError('Training array shapes differ')
    if not all(np.isfinite(a).all() for a in (X, y, cams, weights)) or (weights <= 0).any():
        raise ValueError('Invalid training values')
    params = {**defaults, **{k: v for k, v in setting.items() if k != 'id'}, 'random_state': seed, 'n_jobs': n_jobs}
    model = RandomForestRegressor(**params)
    model.fit(X[:, indices], y - cams if architecture['target'] == 'residual' else y, sample_weight=weights)
    return model, indices


def predict_factorial(model, X, cams, indices, target):
    if target not in ('direct', 'residual'):
        raise ValueError('Unknown target definition')
    prediction = model.predict(np.asarray(X, dtype='f4')[:, indices]).astype('f8')
    if target == 'residual':
        prediction += np.asarray(cams, dtype='f8')
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite model prediction')
    return prediction


def rank_factorial(scores, architecture_names):
    expected = {(p, a, arm) for p in POOLS for a in architecture_names for arm in ARMS}
    actual = set(zip(scores.pool, scores.architecture, scores.sampling_arm))
    if len(scores) != 96 or actual != expected or not np.isfinite(scores.balanced_mse).all():
        raise ValueError('Incomplete 96-context factorial')
    ranking = scores.groupby(['architecture', 'sampling_arm'], as_index=False).balanced_mse.mean()
    ranking = ranking.rename(columns={'balanced_mse': 'mean_four_context_mse'})
    ranking['balanced_rmse_four_contexts'] = np.sqrt(ranking.mean_four_context_mse)
    ranking = ranking.sort_values(['mean_four_context_mse', 'architecture', 'sampling_arm']).reset_index(drop=True)
    refinement = []
    for name in architecture_names:
        nonnatural = ranking[(ranking.architecture == name) & (ranking.sampling_arm != 'natural')]
        best = nonnatural.sort_values(['mean_four_context_mse', 'sampling_arm']).iloc[0].sampling_arm
        refinement.extend([{'architecture': name, 'sampling_arm': arm} for arm in ('natural', best)])
    return ranking, refinement
