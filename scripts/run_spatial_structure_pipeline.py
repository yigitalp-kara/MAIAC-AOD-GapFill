#!/usr/bin/env python3
"""Verified common-support structure integration, full run and independent proof."""
import fcntl,sys,subprocess
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from scripts.run_spatial_structure import read,require,check
from src.revision.build_daily_features import atomic_json,sha256_file,identity_hash
from src.revision.tuning_masks import now

def main():
    base=PROJECT/'results/rebuild_2026_12_08';integ=base/'spatial_structure_integration_v1';out=base/'spatial_structure_v1';root=base/'spatial_structure_pipeline_v1';root.mkdir(exist_ok=True)
    with (root/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ip=read(integ/'plan.json');v=read(integ/'independent_verification.json');ver=PROJECT/'scripts/verify_spatial_structure.py'
        require(v['state']=='passed' and v['signature']==ip['signature'] and all(v['checks'].values()) and v['verifier_sha256']==sha256_file(ver),'Independent integration required')
        files=[Path(__file__),ver,PROJECT/'scripts/run_spatial_structure.py',integ/'plan.json',integ/'independent_verification.json'];p={'integration_signature':ip['signature'],'source_sha256':{str(f):sha256_file(f) for f in files},'workers':16,'verification_workers':8};p['signature']=identity_hash(p)
        if (root/'plan.json').exists():require(read(root/'plan.json')==p,'Pipeline changed')
        else:atomic_json(root/'plan.json',p)
        try:
            atomic_json(root/'status.json',dict(state='running_full_structure',started_utc=now()))
            subprocess.run([sys.executable,str(PROJECT/'scripts/run_spatial_structure.py'),'--out-dir',str(out),'--integration-dir',str(integ),'--workers','16'],cwd=PROJECT,check=True)
            for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Pipeline source changed')
            atomic_json(root/'status.json',dict(state='running_independent_verification',updated_utc=now()));subprocess.run([sys.executable,str(ver),'--out-dir',str(out),'--workers','8'],cwd=PROJECT,check=True);v=read(out/'independent_verification.json');require(v['state']=='passed','Structure proof failed');atomic_json(root/'status.json',dict(state='complete_and_independently_verified',signature=v['signature'],completed_utc=now()))
        except Exception as e:atomic_json(root/'status.json',dict(state='failed',error=repr(e),updated_utc=now()));raise
if __name__=='__main__':main()
