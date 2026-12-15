#!/usr/bin/env python3
"""Independent complete min5 case, resampling, contrast and safe-resume audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now


def main(root):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
    if summary['state']!='complete':raise ValueError('Full analysis required')
    risks=pd.read_parquet(root/'date_mse.parquet');meta=pd.read_parquet(root/'catalogue.parquet')
    contrasts=pd.read_parquet(root/'contrasts.parquet');n=len(risks);reps=plan['repetitions']
    assert n==1067 and len(meta)==100 and len(contrasts)==950
    positions={rid:i for i,rid in enumerate(meta.result_id)};independent_source_rows=0
    # Independently recompute every date for all 80 input series.
    days=plan['dates']
    for record in plan['records']:
        source=PROJECT/record['folder'];cases=pd.read_parquet(source/'case_metrics.parquet')
        selected=cases[cases.arm.isin(['calendar','weather']) & cases.target_rows.gt(0)].copy()
        selected['manual_mse']=selected.weighted_sse/selected.weight_sum
        arm_means=selected.groupby(['date','arm']).manual_mse.mean()
        manual=arm_means.groupby('date').mean().reindex(days)
        if manual.isna().any():raise ValueError('Incomplete independent date coverage')
        np.testing.assert_allclose(risks.loc[days,record['metadata']['result_id']],manual,rtol=1e-13,atol=1e-15)
        independent_source_rows+=len(days)
    for record in meta[meta.pool=='four_contexts'].to_dict('records'):
        expected=sum(risks[rid].to_numpy() for rid in record['member_ids'])/4
        np.testing.assert_allclose(risks[record['result_id']],expected,rtol=1e-14,atol=1e-15)
    assert len(contrasts[contrasts.matched_training_native5_minus_native1])==10
    for row in contrasts.itertuples():
        c=meta.iloc[positions[row.candidate]];r=meta.iloc[positions[row.reference]]
        assert c.pool==r.pool==row.pool
        if row.matched_training_native5_minus_native1:
            assert (c.training_minimum_native,r.training_minimum_native)==(5,1)
            assert (c.architecture,c.sampling_arm)==(r.architecture,r.sampling_arm)
    full_quantile_rows=0;direct_replicates=0
    for method in plan['methods']:
        folder=root/'methods'/method;stored=np.load(folder/'date_indices.npy',mmap_mode='r')
        rng=np.random.default_rng(plan['seed'])
        if method=='utc_date':expected=rng.integers(n,size=(reps,n));starts=np.empty((reps,0),dtype=int)
        else:
            starts=rng.integers(n-28+1,size=(reps,(n+27)//28))
            expected=np.array([[j for start in row for j in range(start,start+28)][:n] for row in starts],dtype='i4')
        original=PROJECT/plan['draw_source']/'methods'/method
        np.testing.assert_array_equal(stored,np.load(original/'date_indices.npy'))
        np.testing.assert_array_equal(stored,expected);np.testing.assert_array_equal(np.load(folder/'block_starts.npy'),starts)
        samples=np.load(folder/'bootstrap_rmse.npy',mmap_mode='r')
        probes=np.unique(np.r_[0,1,127,128,reps//2,reps-1])
        for k in probes:
            manual=np.sqrt(np.stack([risks.iloc[int(i)].to_numpy() for i in expected[k]]).mean(axis=0))
            np.testing.assert_allclose(samples[k],manual,rtol=1e-13,atol=1e-15);direct_replicates+=1
        model_table=pd.read_parquet(folder/'rmse_intervals.parquet')
        point=np.sqrt(risks.to_numpy().mean(axis=0))
        np.testing.assert_allclose(model_table.point_rmse,point,rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(model_table.bootstrap_mean_rmse,samples.mean(axis=0),rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(model_table[['ci95_lower','ci95_upper']],np.quantile(samples,[.025,.975],axis=0,method='linear').T,rtol=1e-13,atol=1e-15)
        pair_table=pd.read_parquet(folder/'paired_intervals.parquet')
        assert pair_table.contrast_id.tolist()==contrasts.contrast_id.tolist()
        for row in pair_table.itertuples():
            c=positions[row.candidate];r=positions[row.reference];diff=samples[:,c]-samples[:,r]
            np.testing.assert_allclose([row.point_difference,row.bootstrap_mean_difference,row.ci95_lower,row.ci95_upper],
                [point[c]-point[r],diff.mean(),*np.quantile(diff,[.025,.975],method='linear')],rtol=1e-12,atol=1e-14)
            full_quantile_rows+=1
        exposure=pd.read_parquet(folder/'date_exposure.parquet')
        np.testing.assert_array_equal(exposure.mean_selections_per_repetition,np.bincount(expected.ravel(),minlength=n)/reps)
        assert not pair_table.multiplicity_adjusted.any() and pair_table.exploratory_tuning.all()
    from scripts.run_rf_min5_uncertainty import verify_completed
    verify_completed(root)
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('status.json','.run.lock','independent_verification.json')]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    command=[sys.executable,str(PROJECT/'scripts/run_rf_min5_uncertainty.py'),'--config',str(PROJECT/'config/rf_min5_uncertainty_v1.json'),
             '--out-dir',str(root),'--workers','1']
    subprocess.run(command,cwd=PROJECT,check=True,capture_output=True,text=True)
    assert before=={str(p.relative_to(root)):sha256_file(p) for p in files}
    record={'state':'passed','verified_utc':now(),'plan_signature':plan['signature'],
        'checks':{'independent_source_case_arithmetic':True,'all_four_context_date_means':True,
            'all_date_and_block_draw_indices':True,'full_multivariate_direct_replicates':True,
            'every_interval_quantile_and_paired_sign':True,'separate_original_point_and_bootstrap_mean':True,
            'endpoint_exposure':True,'resume_four_to_one_workers_unchanged':True},
        'source_date_values_checked':independent_source_rows, 'dates':n, 'reported_results':len(meta), 'contrasts_per_method':len(contrasts),'direct_multivariate_replicates':direct_replicates,
        'paired_interval_rows_checked':full_quantile_rows,'unchanged_files_on_resume':len(files),'scientific_closure':False,
        'verifier_sha256':sha256_file(Path(__file__))}
    atomic_json(root/'independent_verification.json',record)
    status=json.loads((root/'status.json').read_text());status.update(state='complete_and_independently_verified',independently_verified_utc=now())
    atomic_json(root/'status.json',status);print(json.dumps(record))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root.resolve())
