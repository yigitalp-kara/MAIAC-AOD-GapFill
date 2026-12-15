#!/usr/bin/env python3
"""Independent original-n5-reservoir, persisted matrix and resume verification."""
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
    plan=json.loads((root/'plan.json').read_text()); dates=['2003-01-01','2011-06-03','2016-12-17']
    if not plan['verification_subset'] or plan['development_dates']!=dates: raise ValueError('Unexpected integration calendar')
    if json.loads((root/'status.json').read_text())['state']!='prepared_and_audited': raise ValueError('Preparation incomplete')
    pools=['primary','west','central','east']; expected={p:[] for p in pools}; sources={}; counts={p:0 for p in pools}
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz') as z:
        allowed={'primary':~z['primary_excluded'].ravel()}
        for p in pools[1:]: allowed[p]=allowed['primary']&~z[p+'_excluded'].ravel()
    for day in dates:
        src=PROJECT/plan['development_source']/'days'/day
        source=pd.read_parquet(src/'samples.parquet'); sampling=json.loads((src/'sampling.json').read_text())
        sources[day]={name:sha256_file(src/name) for name in ('samples.parquet','sampling.json')}
        for pool in pools:
            rank='rank_'+pool+'_n5'; N=sampling['natural'][pool+'_n5']['N']; n=min(1024,N)
            oracle=source[(source[rank]>0)&(source[rank]<=1024)].sort_values(rank).copy()
            assert len(oracle)==n; np.testing.assert_array_equal(oracle[rank],np.arange(1,n+1))
            oracle['weight']=1/n if n else 0.
            assert oracle.observed_native_pixels.ge(5).all() and allowed[pool][oracle.flat_grid_index.to_numpy(dtype=int)].all()
            assert oracle.date.eq(day).all() and oracle.training_eligible.all() and oracle.training_sample.all()
            stored=pd.read_parquet(root/'cache'/day/(pool+'__natural.parquet'))
            for column in stored.columns: np.testing.assert_array_equal(stored[column],oracle[column])
            expected[pool].append(oracle); counts[pool]+=n
    for pool,blocks in expected.items():
        oracle=pd.concat(blocks,ignore_index=True); matrix=root/'matrices'/(pool+'__natural')
        arrays={'train_X':oracle[plan['feature_names']].to_numpy('f4'),'train_y':oracle.maiac_aod.to_numpy('f8'),'train_weight':oracle.weight.to_numpy('f8')}
        for name,values in arrays.items(): np.testing.assert_array_equal(np.load(matrix/(name+'.npy'),mmap_mode='r'),values)
        ids=pd.read_parquet(matrix/'training_identity.parquet')
        for column in ids: np.testing.assert_array_equal(ids[column],np.arange(len(oracle)) if column=='matrix_row' else oracle[column])
        date_meta=pd.read_parquet(matrix/'training_dates.parquet')
        assert date_meta.date.tolist()==dates and date_meta.minimum_native.eq(5).all()
        assert date_meta.n.tolist()==[len(b) for b in blocks]
        assert sha256_file(PROJECT/plan['stage_a_source']/'matrices'/pool/'manifest.json')==plan['stage_a_matrix_sha256'][pool]
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('status.json','.run.lock','integration_verification.json')]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    command=[sys.executable,str(PROJECT/'scripts/run_rf_min_native.py'),'--config',str(PROJECT/'config/rf_min_native_v1.json'),
        '--out-dir',str(root),'--cache-workers','1','--prepare-only','--development-dates',*dates]
    subprocess.run(command,cwd=PROJECT,check=True,capture_output=True,text=True)
    assert before=={str(p.relative_to(root)):sha256_file(p) for p in files}
    result=subprocess.run([a for a in command if a!='--prepare-only'],cwd=PROJECT,capture_output=True,text=True)
    assert result.returncode!=0 and 'Integration subsets cannot fit research models' in result.stderr
    assert not (root/'models').exists()
    for day,hashes in sources.items():
        for name,digest in hashes.items(): assert sha256_file(PROJECT/plan['development_source']/'days'/day/name)==digest
    report={'state':'passed','completed_utc':now(),'plan_signature':plan['signature'],
        'checks':{'original_n5_reservoirs':True,'all_features_targets_identities':True,'minimum_five_native':True,
            'geographic_phase_exclusions':True,'equal_date_weights':True,'four_persisted_matrices':True,
            'unchanged_n1_evaluation':True,'resume_3_to_1_workers_unchanged':True,'subset_fit_guard':True,
            'source_files_unchanged':True,'no_research_fit':True},'rows_checked':counts,'dates':dates,
        'unchanged_files_on_resume':len(files),'source_sha256':sources,'scientific_closure':False,
        'verifier_sha256':sha256_file(Path(__file__))}
    atomic_json(root/'integration_verification.json',report)
    print(json.dumps({k:report[k] for k in ('state','rows_checked','unchanged_files_on_resume')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root.resolve())
