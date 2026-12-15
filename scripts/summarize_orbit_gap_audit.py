"""Summarize completed development gap geometry without fitting a model."""
import argparse
from datetime import datetime, timezone
import json
from importlib.metadata import version
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.orbit_gap_audit import distance_summary

BIN_NAMES = ['0_25', '25_50', '50_100', '100_200', 'over_200_finite', 'no_support']


def combined_distances(records):
    counts = {key: sum(r['distance_bins_km'][key] for r in records) for key in BIN_NAMES}
    n = sum(r['cells'] for r in records)
    if sum(counts.values()) != n:
        raise ValueError('Distance population count differs')
    return {'cells': n, 'bins': counts,
            'fraction_beyond_100km_including_no_support': (counts['100_200']+counts['over_200_finite']+counts['no_support'])/n if n else None,
            'fraction_beyond_200km_including_no_support': (counts['over_200_finite']+counts['no_support'])/n if n else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    names = ['status.json', 'summary.json', 'input_audit.json', 'case_summary.json', 'plan.json']
    documents = {name: json.loads((root/name).read_text()) for name in names}
    hashes = {name: sha256_file(root/name) for name in names}
    status, summary = documents['status.json'], documents['summary.json']
    if status['state'] != 'complete' or summary['state'] != 'complete':
        raise ValueError('Wait for the entire audit and gap experiment to finish')
    if any(d['signature'] != status['signature'] for d in documents.values()):
        raise ValueError('Mismatched source signatures')
    audits = documents['input_audit.json']['dates']
    cases = documents['case_summary.json']['cases']
    if len(audits) != summary['days'] or len(cases) != summary['case_count']:
        raise ValueError('Incomplete results')
    from global_land_mask import globe
    from src.revision.build_daily_features import LAT, LON
    lat, lon = np.meshgrid(LAT, LON, indexing='ij')
    land = globe.is_land(lat, lon)
    surface_case_counts = {}
    # Verify every persisted full mask/sample file and its case metadata.
    for r in cases:
        directory = root/'cases'/r['target_date']
        individual = json.loads((directory/(r['case_id']+'.json')).read_text())
        if individual != r:
            raise ValueError('Individual case differs from combined summary')
        for name, digest in r['output_sha256'].items():
            if sha256_file(directory/name) != digest:
                raise ValueError('Mask/sample output checksum differs')
            with np.load(directory/name, allow_pickle=False) as data:
                mask, withheld, retained = data['mask'], data['withheld'], data['retained']
                sampled = data['sampled_flat_grid_index']
                if (mask & retained).any() or (withheld & retained).any() or not withheld.ravel()[sampled].all():
                    raise ValueError('Persisted full mask/support/sample overlap is invalid')
                if int(withheld.sum()) != r['withheld_cells'] or int(retained.sum()) != r['retained_cells']:
                    raise ValueError('Persisted mask counts differ')
                surface_case_counts[(r['target_date'], r['case_id'])] = {
                    'land': int((withheld & land).sum()), 'water': int((withheld & ~land).sum())}
        if sum(r['distances']['distance_bins_km'].values()) != r['withheld_cells']:
            raise ValueError('Case distance count differs')
    actual = combined_distances([d['gap_distances'] for d in audits])
    surface_distances = {'land': [], 'water': []}
    surface_geometry = {'land': 0, 'water': 0}
    input_dir = Path(documents['plan.json']['input_dir'])
    for day in documents['plan.json']['dates']:
        manifest_path = input_dir/'days'/day/'manifest.json'
        if sha256_file(manifest_path) != documents['plan.json']['manifest_sha256'][day]:
            raise ValueError('Input day manifest changed')
        manifest = json.loads(manifest_path.read_text())
        path = manifest_path.parent/'daily_support.npz'
        if sha256_file(path) != manifest['output_sha256']['daily_support.npz']:
            raise ValueError('Input daily support changed')
        with np.load(path, allow_pickle=False) as data:
            geometry = (data['native_pixel_count'] > 0) & ~data['spatial_exclusion'] & data['geometry_present']
            gaps = geometry & ~data['retrieval_present']
            for name, mask in [('land', land), ('water', ~land)]:
                surface_geometry[name] += int((geometry & mask).sum())
                surface_distances[name].append(distance_summary(data['nearest_daily_observation_km'][gaps & mask]))
    actual_by_surface = {name: {**combined_distances(rows), 'geometry_cell_dates': surface_geometry[name]}
                         for name, rows in surface_distances.items()}
    groups = {'real_transplant': [r for r in cases if r['kind'] == 'real_transplant']}
    for radius in documents['plan.json']['circle_radii_km']:
        groups[f'circle_{radius:g}km'] = [r for r in cases if r.get('radius_km') == radius]
    aggregate = {}
    for key, values in groups.items():
        aggregate[key] = {**combined_distances([r['distances'] for r in values]),
            'case_count': len(values), 'dates': len({r['target_date'] for r in values}),
            'empty_cases': sum(r['empty_case_retained'] for r in values),
            'sampled_cell_cases': sum(r['sampled_cells'] for r in values),
            'withheld_cell_cases_by_surface': {surface: sum(surface_case_counts[(r['target_date'], r['case_id'])][surface]
                                                         for r in values) for surface in ['land', 'water']}}
    associations = pd.DataFrame([{'date': d['date'], **row} for d in audits for row in d['missingness_associations']])
    associations = associations.groupby(['platform', 'variable', 'stratum'], as_index=False)[['geometry_rows', 'missing_rows']].sum()
    associations['missing_fraction'] = associations.missing_rows / associations.geometry_rows
    report = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'state': 'passed',
        'input_sha256': hashes, 'script_sha256': sha256_file(Path(__file__)),
        'days': summary['days'], 'orbit_rows_checked': summary['orbit_rows_checked'],
        'verified_input_files': summary['files_verified'], 'verified_mask_files': len(cases),
        'actual_daily_retrieval_gaps': actual, 'mask_experiments': aggregate,
        'actual_daily_gaps_by_surface': actual_by_surface,
        'surface_mask_library': {'package': 'global-land-mask', 'version': version('global-land-mask')},
        'missingness_associations': associations.to_dict('records'),
        'valid_negative_targets_retained': sum(d['valid_negative_targets_retained'] for d in audits),
        'limitations': documents['case_summary.json']['limitations'],
        'model_fit_performed': False, 'scientific_reviewer_closure': False,
        'count_units': {'actual': 'cell-date occurrences', 'transplants': 'cell-date-mask occurrences, with repeats',
                        'missingness_associations': 'geometry-supported orbit-fragment rows outside spatial holdout'},
        'comparison_limit': 'Actual gap targets are unobserved; transferred/circular targets are observed on the target date. These populations differ. Geometry agreement does not prove MNAR validity.'}
    atomic_json(root/'geometry_report.json', report)
    plot_groups = {'Actual missing': actual, 'Transferred': aggregate['real_transplant'],
                   **{f'Circle {r:g} km': aggregate[f'circle_{r:g}km'] for r in documents['plan.json']['circle_radii_km']}}
    colors = ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c', '#e6550d']
    labels = ['0–25 km', '25–50 km', '50–100 km', '100–200 km', '>200 km', 'No support']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.7, 1]})
    bottom = np.zeros(len(plot_groups))
    for key, label, color in zip(BIN_NAMES, labels, colors):
        percent = np.array([100*d['bins'][key]/d['cells'] if d['cells'] else 0 for d in plot_groups.values()])
        axes[0].bar(np.arange(len(plot_groups)), percent, bottom=bottom, color=color, label=label)
        bottom += percent
    axes[0].set_xticks(np.arange(len(plot_groups)), list(plot_groups), rotation=25, ha='right')
    axes[0].set_ylabel('Cell occurrences (%)')
    axes[0].set_ylim(0, 100)
    axes[0].set_title('Distance to retained same-day observation')
    axes[0].legend(loc='upper left', bbox_to_anchor=(0, -.31), ncol=3, frameon=False)
    surfaces = associations[associations.variable == 'surface'].groupby('stratum')[['geometry_rows', 'missing_rows']].sum()
    axes[1].bar(surfaces.index, 100*surfaces.missing_rows/surfaces.geometry_rows, color=['#547d4c', '#5286aa'])
    axes[1].set_ylabel('Missing retrieval among orbit-fragment rows (%)')
    axes[1].set_ylim(0, 100)
    axes[1].set_title('Surface strata outside the held-out region')
    fig.suptitle(f'{summary["days"]}-day development diagnostic — no model accuracy results', fontsize=13)
    fig.text(.02, .015, 'Daily support includes different overpasses. Actual and transplanted target populations differ. Nonconsecutive dates: persistence untested.', fontsize=9)
    fig.subplots_adjust(bottom=.31, top=.84, wspace=.35)
    fig.savefig(root/'gap_geometry.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ['days', 'orbit_rows_checked', 'actual_daily_retrieval_gaps', 'mask_experiments']}, indent=2))


if __name__ == '__main__':
    main()
