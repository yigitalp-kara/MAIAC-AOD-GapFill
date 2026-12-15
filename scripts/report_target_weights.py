#!/usr/bin/env python3
"""Descriptive development weighting report; never choose a production target."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def main(root):
    audit = json.loads((root/'completion_audit.json').read_text())
    assert audit['state'] == 'passed'
    for name, digest in audit['outputs_sha256'].items():
        assert sha256_file(root/name) == digest, name
    contrasts = json.loads((root/'paired_contrasts.json').read_text())['contrasts']
    frame = pd.read_parquet(root/'station_overpass_weights.parquet')
    metrics = pd.read_csv(root/'metrics.csv')
    records = []
    for support in sorted(frame.support.unique()):
        equal = frame[(frame.support == support) & (frame.variant == 'equal')]
        valid_ref = equal[equal.aeronet_aod550.notna()]
        detail = {'support': support, 'policies': {}}
        for policy, f in valid_ref.groupby('pixel_policy'):
            available = f[f.prediction.notna()].copy()
            available['sse'] = (available.prediction-available.aeronet_aod550)**2
            by_date = available.groupby('date').sse.sum().sort_values(ascending=False)
            total = float(available.sse.sum())
            detail['policies'][policy] = {'reference_rows': len(f), 'available_equal_rows': len(available),
                'used_native_pixels_below_five': int((available.used_native_pixels < 5).sum()),
                'mean_geometry_native_pixels': float(f.support_geometry_native_pixels.mean()),
                'common_target_native_fraction_pooled': float(f.support_common_valid_pixels.sum()/f.support_valid_target_pixels.sum()),
                'sse': total, 'largest_date_sse_share': float(by_date.iloc[0]/total) if total else None,
                'largest_date': str(by_date.index[0]) if len(by_date) else None}
        records.append(detail)
    selected = metrics[(metrics.stratum == 'overall') & (metrics['sample'] == 'all_method_common_rows') &
                       (metrics.pixel_policy == 'common_pixels')]
    report = {'days': audit['days'], 'reference_rows': audit['reference_rows'],
        'reference_AERONET_rows': audit['reference_AERONET_rows'], 'variants': audit['variants'],
        'support_diagnostics': records, 'common_pixel_and_row_metrics': selected.to_dict('records'),
        'paired_contrasts': contrasts, 'scientific_closure': False, 'target_selected': False,
        'interpretation': [
            'Weight contrasts are paired within a fixed spatial estimand, pixel set and reference-row set.',
            'Different supports and available/common pixel policies have different populations; their RMSE differences are not isolated causal gridding effects.',
            'Sparse grid neighbourhoods can contain fewer than five native pixels. These remain visible under the frozen design; native-radius estimates require five.',
            'Common-pixel exclusions can alter the estimate as well as coverage. High-error station/date observations are retained without fault attribution.',
            'Unadjusted date-bootstrap intervals are exploratory development evidence, not final superiority tests.',
            'These are within-pass weighting results; daily temporal compositing remains a separate question.'],
        'source_audit_sha256': sha256_file(root/'completion_audit.json'),
        'script_sha256': sha256_file(Path(__file__))}
    atomic_json(root/'weighting_report.json', report)
    variants = [c['variant'] for c in contrasts if c['support'] == 'native_25km']
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), sharey=True)
    for ax, support, title in zip(axes, ['native_25km','single_cell'], ['Native pixels within 25 km','Station grid cell']):
        data = {c['variant']: c for c in contrasts if c['support'] == support}
        for i, variant in enumerate(variants):
            c = data[variant]; lo, hi = c['date_bootstrap_95_interval']; delta = c['delta_rmse_variant_minus_equal']
            ax.plot([lo, hi], [i,i], color='#38758b', lw=2)
            ax.scatter(delta, i, s=28, color='#153b50', zorder=3)
        ax.axvline(0, color='#b45443', linestyle='--', lw=1)
        ax.set_title(f"{title}\n{next(iter(data.values()))['n']:,} common reference pairs", fontsize=12)
        ax.set_xlabel('RMSE difference versus equal weights (AOD)')
        ax.set_yticks(range(len(variants))); ax.set_yticklabels(variants, fontsize=9)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('Within-pass MAIAC weighting: 75 development dates, 2003–2016', fontsize=15)
    fig.text(.5, .025, 'Same pixels and reference pairs within each panel; 95% date-bootstrap intervals.\nExploratory, unadjusted comparisons. Different panels use different samples.', ha='center', fontsize=10)
    fig.tight_layout(rect=[0,.07,1,.95]); fig.savefig(root/'weighting_effects.png', dpi=160); plt.close(fig)
    print(json.dumps({'report': str(root/'weighting_report.json'), 'figure': str(root/'weighting_effects.png')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    main(p.parse_args().root)
