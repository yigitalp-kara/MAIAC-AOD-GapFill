"""Equal-date, equal-real-mask-arm risk for registered tuning comparisons.

Input consists of per-model, per-case sufficient statistics calculated with the
declared target sampling weights. It includes zero-target cases explicitly.
This module never interprets tuning intervals as final confirmatory evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def balanced_date_mse(cases, models, arms=('calendar', 'weather')):
    models = list(models)
    if not models or len(models) != len(set(models)) or not arms or len(arms) != len(set(arms)):
        raise ValueError('Unique models and arms are required')
    columns = ['date', 'arm', 'case_id', 'model', 'target_rows', 'finite_predictions', 'weighted_sse', 'weight_sum']
    f = cases[columns].copy()
    if f[columns[:4]].isna().any().any() or f.duplicated(columns[:4]).any():
        raise ValueError('Case identities must be present and unique')
    if set(f.model) != set(models):
        raise ValueError('Unexpected or missing models')
    numbers = f[columns[4:]].to_numpy(float)
    if not np.isfinite(numbers).all() or (numbers < 0).any():
        raise ValueError('Invalid sufficient statistics')
    if (f.target_rows != np.floor(f.target_rows)).any() or (f.finite_predictions != f.target_rows).any():
        raise ValueError('Ranking forbids missing model predictions or noninteger counts')
    empty = f.target_rows.eq(0)
    if (f.loc[empty, ['weight_sum', 'weighted_sse']].to_numpy() != 0).any() or (f.loc[~empty, 'weight_sum'] <= 0).any():
        raise ValueError('Empty and nonempty target populations disagree with weights')
    keys = ['date', 'arm', 'case_id']
    groups = f.groupby(keys, sort=True)
    if not groups.size().eq(len(models)).all() or not groups.target_rows.nunique().eq(1).all():
        raise ValueError('Models must share every case and target population')
    if not groups.weight_sum.nunique().eq(1).all():
        raise ValueError('Models must use identical target weights')
    primary = f[f.arm.isin(arms)].copy()
    if primary.empty:
        raise ValueError('No registered real-mask cases')
    populated = primary[primary.target_rows > 0].copy()
    if populated.empty:
        raise ValueError('No nonempty real-mask target cases')
    populated['mse'] = populated.weighted_sse / populated.weight_sum
    # First average donors, then arms, then dates. Circle multiplicity never
    # silently gives the stress tests 25/31 of the model-selection weight.
    per_arm = populated.groupby(['date', 'arm', 'model']).mse.mean()
    date_values = per_arm.groupby(['date', 'model']).mean().unstack('model').reindex(columns=models).sort_index()
    if date_values.isna().any().any():
        raise ValueError('Model date coverage differs')
    coverage = primary[primary.model == models[0]].groupby(['date', 'arm']).agg(
        registered_cases=('case_id', 'size'), nonempty_cases=('target_rows', lambda x: int((x > 0).sum())))
    expected = pd.MultiIndex.from_product([sorted(primary.date.unique()), list(arms)], names=['date', 'arm'])
    coverage = coverage.reindex(expected, fill_value=0)
    diagnostics = {'registered_dates': int(primary.date.nunique()), 'scorable_dates': len(date_values),
        'empty_date_arms': int(coverage.nonempty_cases.eq(0).sum()),
        'empty_cases': int(primary.loc[primary.model == models[0], 'target_rows'].eq(0).sum()),
        'excluded_stress_case_rows': int((~f.arm.isin(arms)).sum()),
        'estimand': 'sqrt(mean_dates(mean_present_arms(mean_nonempty_cases(weighted_sse/weight_sum))))',
        'scientific_closure': False}
    return date_values, coverage, diagnostics


def date_bootstrap(date_mse, repetitions=5000, seed=20261206):
    x = np.asarray(date_mse, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Finite nonnegative risks on at least two dates required')
    if repetitions < 2:
        raise ValueError('At least two repetitions required')
    rng = np.random.default_rng(seed)
    samples = np.empty((repetitions, x.shape[1]))
    for start in range(0, repetitions, 128):
        end = min(start + 128, repetitions)
        draws = rng.integers(len(x), size=(end - start, len(x)))
        samples[start:end] = np.sqrt(x[draws].mean(axis=1))
    return {'point_rmse': np.sqrt(x.mean(axis=0)), 'bootstrap_rmse': samples,
            'dates': len(x), 'seed': seed, 'status': 'exploratory_tuning_only'}
