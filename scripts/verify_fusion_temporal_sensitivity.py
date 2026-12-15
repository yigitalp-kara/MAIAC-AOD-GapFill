#!/usr/bin/env python3
"""Independent real support windows, signed scores and matched inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file, LAT, LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_family import KERNELS
from src.revision.fusion_numerics import support_rows, collapse_support, kernel_moments
from scripts.run_fusion_temporal_sensitivity import completed
from scripts.run_fusion_uncertainty import require_completion
from scripts.run_rf_stage_a import identity


def real_checks(root,plan):
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z: allowed = support_pools(z)
    contexts = queries = score_checks = 0
    selected = [r for i,r in enumerate(plan['recipes']) if r['kernel'] is None or i % 37 == 0]
    for day in plan['integration_dates']:
        sr = PROJECT/plan['target_source']/'days'/day; f = pd.read_parquet(sr/'targets.parquet')
        innovation = pd.read_parquet(PROJECT/plan['innovation_source']/'days'/day/'innovations.parquet'); np.testing.assert_array_equal(innovation.source_row,np.arange(len(f)))
        f['cams_aod550'] = innovation.cams_aod550.to_numpy()
        with np.load(sr/'fragment_support.npz',allow_pickle=False) as z: tokens = z['tokens'].tolist()
        with np.load(PROJECT/plan['mask_source']/'days'/day/'masks.npz',allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(),z['masks']))
        cache = PROJECT/plan['evaluation_source']/'cache/evaluation'/day
        for pool in plan['pools']:
            targets,links,cases = [pd.read_parquet(cache/(pool+'_'+n+'.parquet')) for n in ('targets','links','cases')]
            qi,ci = links.eval_row.to_numpy(int),links.case_row.to_numpy(int)
            if not plan['moments_only']:
                truth = targets.maiac_aod.to_numpy('f8')[qi]; cams = targets.cams_aod550.to_numpy('f8')[qi]
                off = plan['evaluation_offsets'][pool][day]; lo,hi = off['start'],off['start']+off['rows']; backgrounds = {}; dispersions = {}
                for c in plan['candidates']:
                    base = c['architecture']+'__'+c['sampling_arm']; mid = pool+'__'+base
                    backgrounds[base] = np.load(PROJECT/plan['rf_source']/'models'/mid/'predictions.npy',mmap_mode='r')[lo:hi][qi]
                    dispersions[base] = np.load(PROJECT/plan['gate_source']/'models'/mid/'tree_sd.npy',mmap_mode='r')[lo:hi][qi]
            for window in plan['computed_windows']:
                stem = f'w{window}_{pool}'
                with np.load(root/'days'/day/(stem+'_moments.npz'),allow_pickle=False) as z: moments = {k:z[k] for k in z.files}
                for pos in np.unique(np.linspace(0,len(links)-1,min(6,len(links)),dtype=int)):
                    link = links.iloc[pos]; target = targets.iloc[int(link.eval_row)]; case = cases.iloc[int(link.case_row)]
                    support = collapse_support(support_rows(f,tokens,target.orbit_token,masks[case.case_id],allowed[pool],window,1))
                    ids = support.flat_grid_index.to_numpy(int); qid = int(target.flat_grid_index)
                    for k,(L,aspect) in enumerate(KERNELS):
                        oracle = kernel_moments([LAT[qid//len(LON)]],[LON[qid % len(LON)]],[target.era5_u10],[target.era5_v10],
                            LAT[ids//len(LON)],LON[ids % len(LON)],support.innovation,support.maiac_aod,support.retrieval_fraction,L,aspect)
                        for field,value in oracle.items():
                            if value.dtype.kind in 'bu': np.testing.assert_array_equal(moments[field][k,pos],value[0])
                            else: np.testing.assert_allclose(moments[field][k,pos],value[0],rtol=3e-12,atol=1e-12)
                        queries += 1
                    contexts += 1
                if plan['moments_only']: continue
                stats = pd.read_parquet(root/'days'/day/(stem+'_case_metrics.parquet')).set_index(['model','case_id'])
                for r in selected:
                    prediction = cams.copy() if r['base'] is None else backgrounds[r['base']].copy()
                    if r['gate'] is not None: prediction = np.where(dispersions[r['base']] < r['gate'],prediction,cams)
                    if r['kernel'] is not None:
                        k = r['kernel']; z = np.clip((moments['nearest_km'][k]-r['L'])/(r['L']*(r['taper_end']-1)),0,1)
                        weight = np.clip((1-np.exp(-moments['density'][k]/r['density_constant']))*(1-3*z*z+2*z*z*z),0,1)
                        analysis = moments['observation'][k] if r['branch']=='spatial_only' else cams+moments['innovation'][k]
                        use = weight > 0; prediction[use] = (1-weight[use])*prediction[use]+weight[use]*analysis[use]
                    for row,case in cases.iterrows():
                        use = ci == row; n = int(use.sum()); error = prediction[use]-truth[use]; factor = case.N/n if n else 0.
                        actual = stats.loc[(pool+'__'+r['recipe'],case.case_id),['weighted_sse','weighted_error','weighted_absolute_error']].to_numpy(float)
                        expected = factor*np.array([np.sum(error**2),np.sum(error),np.sum(np.abs(error))])
                        np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-9); score_checks += 1
        print('INDEPENDENT TEMPORAL SOURCES '+day,flush=True)
    return dict(support_contexts=contexts,kernel_queries=queries,source_case_prediction_comparisons=score_checks)


def interval_checks(root,plan):
    out = root/'analysis'; summary = require_completion(out,plan['signature'])
    if (summary['reported_results'],summary['contrasts_per_method'],summary['dates']) != (13500,13500,1067): raise ValueError('Complete interval scope required')
    risks = pd.read_parquet(out/'date_mse.parquet'); meta = pd.read_parquet(out/'catalogue.parquet'); contrasts = pd.read_parquet(out/'contrasts.parquet')
    if risks.index.tolist() != plan['dates'] or risks.columns.tolist() != meta.result_id.tolist(): raise ValueError('Temporal interval identity differs')
    values = risks.to_numpy(); point = np.sqrt(values.mean(axis=0)); positions = {rid:i for i,rid in enumerate(meta.result_id)}; n = len(risks); reps = plan['repetitions']
    for row in meta[meta.pool.eq('four_contexts')].itertuples():
        cols = [f'w{row.window_minutes}::{row.recipe}::{p}' for p in ('primary','west','central','east')]
        np.testing.assert_allclose(risks[row.result_id],sum(risks[c].to_numpy() for c in cols)/4,rtol=1e-14,atol=1e-15)
    checked = direct = 0
    for method in plan['methods']:
        folder = out/'methods'/method; rng = np.random.default_rng(plan['seed'])
        if method == 'utc_date': indices = rng.integers(n,size=(reps,n)); starts = np.empty((reps,0),dtype=int)
        else:
            starts = rng.integers(n-28+1,size=(reps,(n+27)//28))
            indices = np.array([[i for first in row for i in range(first,first+28)][:n] for row in starts],dtype='i4')
        np.testing.assert_array_equal(indices,np.load(folder/'date_indices.npy')); np.testing.assert_array_equal(starts,np.load(folder/'block_starts.npy'))
        samples = np.load(folder/'bootstrap_rmse.npy',mmap_mode='r')
        for k in (0,1,127,128,reps//2,reps-1):
            np.testing.assert_allclose(samples[k],np.sqrt(values[indices[k]].mean(axis=0)),rtol=1e-13,atol=1e-15); direct += 1
        metrics = pd.read_parquet(folder/'rmse_intervals.parquet')
        if metrics.result_id.tolist() != meta.result_id.tolist(): raise ValueError('Temporal metric order differs')
        np.testing.assert_allclose(metrics.point_rmse,point,rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(metrics.bootstrap_mean_rmse,samples.mean(axis=0),rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(metrics[['ci95_lower','ci95_upper']],np.quantile(samples,[.025,.975],axis=0,method='linear').T,rtol=1e-13,atol=1e-15)
        pairs = pd.read_parquet(folder/'paired_intervals.parquet'); pd.testing.assert_frame_equal(pairs[list(contrasts)],contrasts)
        for row in pairs.itertuples():
            c,r = positions[row.candidate],positions[row.reference]; delta = samples[:,c]-samples[:,r]
            expected = [point[c]-point[r],delta.mean(),*np.quantile(delta,[.025,.975],method='linear')]
            np.testing.assert_allclose([row.point_difference,row.bootstrap_mean_difference,row.ci95_lower,row.ci95_upper],expected,rtol=1e-12,atol=1e-14); checked += 1
        exposure = pd.read_parquet(folder/'date_exposure.parquet')
        np.testing.assert_array_equal(exposure.mean_selections_per_repetition,np.bincount(indices.ravel(),minlength=n)/reps)
        if pairs.multiplicity_adjusted.any() or not pairs.exploratory_tuning.all() or pairs.production_selection.any(): raise ValueError('Temporal inference flags differ')
    return dict(paired_interval_rows_checked=checked,direct_multivariate_replicates=direct)


def main(root):
    plan = json.loads((root/'plan.json').read_text()); identity(plan); completed(plan,root)
    details = real_checks(root,plan)
    if not plan['moments_only']: details.update(interval_checks(root,plan))
    files = [p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock','status.json','run.log','independent_verification.json')]
    before = {str(p.relative_to(root)):sha256_file(p) for p in files}
    command = [sys.executable,str(PROJECT/'scripts/run_fusion_temporal_sensitivity.py'),'--config',str(PROJECT/'config/fusion_temporal_sensitivity_v1.json'),'--out-dir',str(root),'--workers','1']
    if plan['moments_only']: command.append('--moments-only')
    subprocess.run(command,cwd=PROJECT,check=True,capture_output=True,text=True)
    if before != {str(p.relative_to(root)):sha256_file(p) for p in files}: raise ValueError('Completed temporal resume mutated outputs')
    report = {'state':'passed','plan_signature':plan['signature'],'verified_utc':now(),**details,'unchanged_resume_files':len(files),
        'fusion_scores_computed':not plan['moments_only'],'scientific_closure':False,'checks':{'independent_window_source_selection':True,
        'all_twelve_single_kernel_oracles':True,'canonical_membership_order':True,'direct_case_scores_or_moments_only':True,
        'all_paired_intervals_or_moments_only':True,'completed_resume_unchanged':True}}
    atomic_json(root/'independent_verification.json',report)
    status = json.loads((root/'status.json').read_text()); status.update(state='complete_and_independently_verified',stage=None,verified_utc=now(),updated_utc=now())
    atomic_json(root/'status.json',status); print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True); root = p.parse_args().root.resolve()
    try: main(root)
    except Exception as exc:
        status = json.loads((root/'status.json').read_text()); status.update(state='failed_independent_verification',error=str(exc),updated_utc=now()); atomic_json(root/'status.json',status); raise
