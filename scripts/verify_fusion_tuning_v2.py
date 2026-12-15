#!/usr/bin/env python3
"""Independent real-data family oracle and immutable completed-resume checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file, LAT, LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_numerics import support_rows, collapse_support, kernel_moments
from src.revision.fusion_family import KERNELS
from scripts.run_fusion_tuning_v2 import completed


def main(root):
    plan = json.loads((root/'plan.json').read_text()); summary = completed(root)
    if not plan['moments_only'] or summary['days'] != 3 or summary['fusion_scores_computed']:
        raise ValueError('Three complete moments-only dates required')
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z: allowed = support_pools(z)
    queries = 0; contexts = 0
    for day in plan['dates']:
        sr = PROJECT/plan['target_source']/'days'/day
        f = pd.read_parquet(sr/'targets.parquet'); innovations = pd.read_parquet(PROJECT/plan['innovation_source']/'days'/day/'innovations.parquet')
        np.testing.assert_array_equal(innovations.source_row, np.arange(len(f))); f['cams_aod550'] = innovations.cams_aod550.to_numpy()
        with np.load(sr/'fragment_support.npz', allow_pickle=False) as z: tokens = z['tokens'].tolist()
        with np.load(PROJECT/plan['mask_source']/'days'/day/'masks.npz', allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(), z['masks']))
        er = PROJECT/plan['evaluation_source']/'cache/evaluation'/day
        for pool in plan['pools']:
            targets, links, cases = [pd.read_parquet(er/(pool+'_'+name+'.parquet')) for name in ('targets', 'links', 'cases')]
            with np.load(root/'days'/day/(pool+'_moments.npz'), allow_pickle=False) as z: persisted = {k: z[k] for k in z.files}
            # Positions fixed by ordering, never by prediction errors or benefit.
            for pos in np.unique(np.linspace(0, len(links)-1, min(6, len(links)), dtype=int)):
                link = links.iloc[pos]; target = targets.iloc[int(link.eval_row)]; case = cases.iloc[int(link.case_row)]
                support = collapse_support(support_rows(f, tokens, target.orbit_token, masks[case.case_id], allowed[pool]))
                ids = support.flat_grid_index.to_numpy(dtype=int); qid = int(target.flat_grid_index)
                for k, (L, aspect) in enumerate(KERNELS):
                    oracle = kernel_moments([LAT[qid//len(LON)]], [LON[qid%len(LON)]], [target.era5_u10], [target.era5_v10],
                        LAT[ids//len(LON)], LON[ids%len(LON)], support.innovation, support.maiac_aod, support.retrieval_fraction, L, aspect)
                    for field, value in oracle.items():
                        if value.dtype.kind in 'bu': np.testing.assert_array_equal(persisted[field][k, pos], value[0])
                        else: np.testing.assert_allclose(persisted[field][k, pos], value[0], rtol=3e-12, atol=1e-12)
                    queries += 1
                contexts += 1
        print('Verified full-family real support', day, flush=True)
    files = [p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock', 'status.json', 'independent_verification.json', 'run.log')]
    before = {str(p.relative_to(root)): sha256_file(p) for p in files}
    subprocess.run([sys.executable, str(PROJECT/'scripts/run_fusion_tuning_v2.py'), '--config', str(PROJECT/'config/fusion_tuning_v2.json'),
        '--out-dir', str(root), '--workers', '1', '--moments-only'], cwd=PROJECT, check=True, capture_output=True, text=True)
    if before != {str(p.relative_to(root)): sha256_file(p) for p in files}: raise ValueError('Completed resume mutated files')
    report = {'state': 'passed', 'verified_utc': now(), 'support_contexts': contexts, 'kernel_queries': queries,
        'unchanged_resume_files': len(files), 'fusion_scores_computed': False, 'scientific_closure': False,
        'checks': {'independent_selection_then_reduction': True, 'all_twelve_frozen_kernel_oracles': True,
            'persisted_membership_order': True, 'completed_resume_unchanged': True}}
    atomic_json(root/'independent_verification.json', report); print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True); main(p.parse_args().root.resolve())
