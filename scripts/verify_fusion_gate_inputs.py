#!/usr/bin/env python3
"""Independent dense tree standard deviations and immutable completed resume."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import joblib
import numpy as np
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now


def main(root):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
    if summary['state']!='complete':raise ValueError('Complete dispersion run required')
    comparisons=0
    for item in plan['models']:
        mid=item['model_id'];bundle=joblib.load(PROJECT/plan['rf_source']/'models'/mid/'bundle.joblib');m=bundle['metadata']
        X=np.load(PROJECT/plan['evaluation_source']/'matrices'/item['pool']/'eval_X.npy',mmap_mode='r')
        rows=np.unique(np.linspace(0,len(X)-1,64,dtype=int));tree=np.stack([t.predict(np.asarray(X[rows],dtype='f4')[:,m['input_feature_indices']]) for t in bundle['model'].estimators_])
        actual=np.load(root/'models'/mid/'tree_sd.npy',mmap_mode='r');np.testing.assert_allclose(actual[rows],tree.std(axis=0,ddof=0),rtol=1e-12,atol=1e-14);comparisons+=len(rows)
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock','status.json','independent_verification.json','run.log')]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    subprocess.run([sys.executable,str(PROJECT/'scripts/prepare_fusion_gate_inputs.py'),'--config',str(PROJECT/'config/fusion_gate_inputs_v1.json'),
        '--out-dir',str(root),'--workers','1','--threads','1'],cwd=PROJECT,check=True,capture_output=True,text=True)
    assert before=={str(p.relative_to(root)):sha256_file(p) for p in files}
    report={'state':'passed','verified_utc':now(),'models':len(plan['models']),'independent_tree_dispersion_rows':comparisons,
        'unchanged_resume_files':len(files),'checks':{'all_model_dense_tree_variance_oracle':True,'completed_outputs_unchanged_on_resume':True},
        'gate_scores_computed':False,'scientific_closure':False}
    atomic_json(root/'independent_verification.json',report);print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);main(p.parse_args().root.resolve())
