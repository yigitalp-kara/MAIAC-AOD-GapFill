"""Development audit of daily overpass composition, preserving missing passes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from .build_daily_features import atomic_json, identity_hash, sha256_file
from .time_alignment_experiment import point_metrics

PROJECT = Path(__file__).resolve().parents[2]
VERSION = 'daily_overpass_composition_development_v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def temporal_weights(geometry_counts, platforms, rule):
    counts = np.asarray(geometry_counts, float)
    platforms = np.asarray(platforms)
    require(np.isfinite(counts).all() and (counts >= 0).all(), 'Invalid geometry counts')
    present = counts > 0
    weights = np.zeros(len(counts))
    if rule == 'geometry_pixel_overpasses':
        weights = counts.copy()
    elif rule == 'equal_overpasses':
        weights[present] = 1
    elif rule == 'equal_platforms':
        for platform in np.unique(platforms[present]):
            use = present & (platforms == platform)
            weights[use] = 1/use.sum()
    else:
        raise ValueError('Unknown temporal rule')
    return weights/weights.sum() if weights.sum() else weights


def compose(predictions, reference, geometry_counts, platforms, rule):
    predictions = np.asarray(predictions, float)
    reference = np.asarray(reference, float)
    require(predictions.ndim == 2 and len(predictions) == len(reference), 'Pass dimensions differ')
    w = temporal_weights(geometry_counts, platforms, rule)
    present = w > 0
    require(len(w) == len(reference), 'Geometry/reference dimensions differ')
    valid = np.isfinite(predictions) & present[:, None]
    count = int(present.sum())
    reference_complete = bool(count and np.isfinite(reference[present]).all())
    daily_reference = float(np.dot(w[present], reference[present])) if reference_complete else np.nan
    available_mass = (w[:, None]*valid).sum(axis=0)
    numerator = (np.where(valid, predictions, 0)*w[:, None]).sum(axis=0)
    partial = np.divide(numerator, available_mass, out=np.full(predictions.shape[1], np.nan),
                        where=available_mass > 0)
    complete = (valid.sum(axis=0) == count) & (count > 0)
    prediction = np.where(complete, numerator, np.nan)
    result = []
    for j in range(predictions.shape[1]):
        result.append({'reference_aod550': daily_reference, 'prediction': float(prediction[j]),
            'available_passes_diagnostic': float(partial[j]),
            'required_passes': count, 'available_passes': int(valid[:, j].sum()),
            'reference_passes': int(np.isfinite(reference[present]).sum()),
            'required_platforms': len(np.unique(np.asarray(platforms)[present])),
            'reference_complete': reference_complete, 'prediction_complete': bool(complete[j]),
            'available_geometry_weight': float(available_mass[j]),
            'missing_geometry_weight': float(1-available_mass[j]) if count else np.nan,
            'terra_geometry_weight': float(w[np.asarray(platforms) == 'Terra'].sum()),
            'aqua_geometry_weight': float(w[np.asarray(platforms) == 'Aqua'].sum())})
    return result


def collapse(frame, design):
    ids = design['variants']
    output = []
    for (day, site, support, policy), f in frame.groupby(
            ['date', 'AERONET_Site', 'support', 'pixel_policy'], sort=True):
        if support not in design['supports']:
            continue
        keys = ['platform', 'overpass_utc']
        metadata = ['support_geometry_native_pixels', 'aeronet_aod550']
        require(not f.duplicated(keys+['variant']).any(), 'Duplicate platform/pass/variant')
        require((f.groupby(keys)[metadata].nunique(dropna=False) == 1).all().all(),
                'Geometry or reference depends on weighting method')
        wide = f.pivot(index=keys, columns='variant', values='prediction').reindex(columns=ids)
        meta = f[keys+metadata].drop_duplicates().set_index(keys).reindex(wide.index)
        require(len(wide)*len(ids) == len(f), 'Incomplete factor set')
        counts = meta.support_geometry_native_pixels.to_numpy()
        platform = wide.index.get_level_values('platform').to_numpy()
        for rule in design['temporal_rules']:
            records = compose(wide.to_numpy(), meta.aeronet_aod550.to_numpy(), counts, platform, rule)
            for variant, record in zip(ids, records):
                output.append({'date': day, 'AERONET_Site': site, 'support': support,
                               'pixel_policy': policy, 'temporal_rule': rule, 'variant': variant, **record})
    return pd.DataFrame(output)


def check_sources(spec):
    for name, digest in spec['source_sha256'].items():
        require(sha256_file(PROJECT/name) == digest, f'Source changed: {name}')


def process_day(spec, day):
    check_sources(spec)
    src = PROJECT/spec['source']/'days'/f'{day}.parquet'
    require(sha256_file(src) == spec['day_sha256'][day], 'Source day changed')
    frame = collapse(pd.read_parquet(src), spec)
    path = Path(spec['out_dir'])/'days'/f'{day}.parquet'
    frame.to_parquet(path, index=False)
    check_sources(spec)
    record = {'date': day, 'signature': spec['signature'], 'rows': len(frame),
              'source_sha256': spec['day_sha256'][day], 'parquet_sha256': sha256_file(path)}
    atomic_json(path.with_suffix('.json'), record)
    return record


def summarize(frame, design, output):
    metrics, coverage = [], []
    for keys, f in frame.groupby(['support', 'pixel_policy', 'temporal_rule'], sort=True):
        support, policy, rule = keys
        common = f.groupby(['date', 'AERONET_Site']).prediction.transform(lambda s: np.isfinite(s).all())
        base = f[f.variant == 'equal']
        coverage.append({'support': support, 'pixel_policy': policy, 'temporal_rule': rule,
            'station_days': len(base), 'no_geometry_days': int((base.required_passes == 0).sum()),
            'one_pass_days': int((base.required_passes == 1).sum()),
            'multiple_pass_days': int((base.required_passes > 1).sum()),
            'both_platform_days': int((base.required_platforms == 2).sum()),
            'full_reference_days': int(base.reference_complete.sum()),
            'full_equal_prediction_days': int(base.prediction_complete.sum()),
            'partial_equal_prediction_days': int(((base.available_passes > 0) & ~base.prediction_complete).sum()),
            'no_equal_prediction_days': int(((base.available_passes == 0) & (base.required_passes > 0)).sum())})
        for variant in design['variants']:
            b = f[f.variant == variant]
            full_ref = np.isfinite(b.reference_aod550)
            for sample, selected in [('method_available_days', full_ref & b.prediction_complete),
                                     ('all_method_common_days', full_ref & common.loc[b.index])]:
                for label, lo, hi in [('overall', -np.inf, np.inf), ('le_0.2', -np.inf, .2),
                                      ('0.2_0.8', .2, .8), ('0.8_1.5', .8, 1.5), ('gt_1.5', 1.5, np.inf)]:
                    use = selected & (b.reference_aod550 > lo) & (b.reference_aod550 <= hi)
                    sub = b[use]
                    point = point_metrics(sub.reference_aod550, sub.prediction) if len(sub) else {'n': 0}
                    metrics.append({'support': support, 'pixel_policy': policy, 'temporal_rule': rule,
                        'variant': variant, 'sample': sample, 'aod_regime': label,
                        'dates': sub.date.nunique(), 'stations': sub.AERONET_Site.nunique(), **point})
    pd.DataFrame(metrics).to_csv(output/'metrics.csv', index=False)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv', index=False)
    return {'metric_rows': len(metrics), 'coverage_rows': len(coverage)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=PROJECT/'config/daily_target_development_v1.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only-dates', nargs='+')
    args = parser.parse_args(argv); args.design = args.design.resolve(); args.out_dir = args.out_dir.resolve()
    design = json.loads(args.design.read_text()); source = PROJECT/design['source']
    dates = sorted(args.only_dates or design['dates'])
    require(design['version'] == VERSION and 1 <= args.workers <= 4, 'Invalid design or workers')
    require(dates and len(set(dates)) == len(dates) and set(dates) <= set(design['dates']), 'Invalid dates')
    require(all(2003 <= int(d[:4]) <= 2016 for d in design['dates']), 'Only development years allowed')
    audit = json.loads((source/'completion_audit.json').read_text())
    original = json.loads((source/'plan.json').read_text())
    require(audit['state'] == 'passed' and original['signature'] == design['source_signature'], 'Unaudited or different source')
    require(set(design['dates']) == set(original['dates']), 'Source calendar changed')
    code = {**original['source_sha256'], 'src/revision/daily_target_audit.py': sha256_file(Path(__file__)),
            str(args.design.relative_to(PROJECT)): sha256_file(args.design)}
    spec = {**design, 'dates': dates, 'out_dir': str(args.out_dir), 'source_sha256': code,
            'day_sha256': {d: json.loads((source/'days'/f'{d}.json').read_text())['parquet_sha256'] for d in dates},
            'source_audit_sha256': sha256_file(source/'completion_audit.json')}
    spec['signature'] = identity_hash({k: v for k, v in spec.items() if k != 'out_dir'})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (args.out_dir/'plan.json').exists(), 'Use a fresh output directory')
        (args.out_dir/'days').mkdir(exist_ok=True); atomic_json(args.out_dir/'plan.json', spec)
        state = {'state': 'running', 'stage': 'daily_composition', 'started_utc': now(),
            'signature': spec['signature'], 'total_dates': len(dates), 'completed_dates': [],
            'workers': args.workers, 'model_fit_performed': False, 'target_selected': False,
            'final_test_values_opened': False, 'scientific_reviewer_closure': False}
        status = args.out_dir/'status.json'; atomic_json(status, state)
        try:
            records = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                pending = {pool.submit(process_day, spec, day): day for day in dates}
                for future in as_completed(pending):
                    try:
                        records.append(future.result())
                    except Exception as exc:
                        state.update(state='failed', failed_date=pending[future], error=str(exc), updated_utc=now())
                        atomic_json(status, state)
                        for other in pending:
                            other.cancel()
                        raise
                    state.update(completed_dates=sorted(r['date'] for r in records), updated_utc=now())
                    atomic_json(status, state); print(f'daily_composition: {len(records)}/{len(dates)}', flush=True)
            frames = []
            for r in sorted(records, key=lambda r: r['date']):
                path = args.out_dir/'days'/(r['date']+'.parquet')
                require(sha256_file(path) == r['parquet_sha256'], 'Daily output checksum differs')
                frames.append(pd.read_parquet(path))
            check_sources(spec)
            frame = pd.concat(frames, ignore_index=True)
            frame.to_parquet(args.out_dir/'station_days.parquet', index=False)
            state.update(stage='coverage_and_metrics', updated_utc=now()); atomic_json(status, state)
            summary = summarize(frame, spec, args.out_dir)
            atomic_json(args.out_dir/'summary.json', {'state': 'complete', 'signature': spec['signature'],
                'days': len(dates), 'station_days': len(frame[['date', 'AERONET_Site']].drop_duplicates()),
                'rows': len(frame), **summary, 'claim_limits': design['claim_limits'],
                'scientific_reviewer_closure': False, 'completed_utc': now()})
            state.update(state='complete', stage=None, completed_utc=now())
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}', updated_utc=now())
            raise
        finally:
            atomic_json(status, state)


if __name__ == '__main__':
    main()
