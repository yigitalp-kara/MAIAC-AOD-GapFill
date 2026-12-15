#!/usr/bin/env python3
"""One-shot verified integration -> full daily scoring -> independent audit."""
import json,sys,subprocess
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from scripts.run_aeronet_daily_scores_v2 import read,require,check
from src.revision.build_daily_features import atomic_json,sha256_file,identity_hash
from src.revision.tuning_masks import now
import fcntl

def main():
    base=PROJECT/'results/rebuild_2026_12_08';integ=base/'aeronet_daily_scores_integration_v2';out=base/'aeronet_daily_scores_v2';root=base/'aeronet_daily_scores_pipeline_v2';root.mkdir(exist_ok=True)
    with (root/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(integ/'plan.json');v=read(integ/'independent_verification.json');check(p);ver=PROJECT/'scripts/verify_aeronet_daily_scores.py'
        require(v['state']=='passed' and v['signature']==p['signature'] and all(v['checks'].values()) and v['verifier_sha256']==sha256_file(ver),'Independent integration proof required')
        files=[Path(__file__),ver,PROJECT/'scripts/run_aeronet_daily_scores_v2.py',integ/'plan.json',integ/'independent_verification.json'];plan={'integration_signature':p['signature'],'source_sha256':{str(f):sha256_file(f) for f in files},'workers':16,'verification_workers':8};plan['signature']=identity_hash(plan)
        if (root/'plan.json').exists():require(read(root/'plan.json')==plan,'Pipeline registration changed')
        else:atomic_json(root/'plan.json',plan)
        try:
            atomic_json(root/'status.json',dict(state='running_full_daily_scores',started_utc=now()))
            subprocess.run([sys.executable,str(PROJECT/'scripts/run_aeronet_daily_scores_v2.py'),'--out-dir',str(out),'--integration-dir',str(integ),'--workers','16'],cwd=PROJECT,check=True)
            for f,h in plan['source_sha256'].items():require(sha256_file(Path(f))==h,'Pipeline source changed')
            atomic_json(root/'status.json',dict(state='running_independent_verification',updated_utc=now()))
            subprocess.run([sys.executable,str(ver),'--out-dir',str(out),'--workers','8'],cwd=PROJECT,check=True)
            v=read(out/'independent_verification.json');require(v['state']=='passed','Daily proof failed');atomic_json(root/'status.json',dict(state='complete_and_independently_verified',signature=v['signature'],completed_utc=now()))
        except Exception as e:atomic_json(root/'status.json',dict(state='failed',error=repr(e),updated_utc=now()));raise
if __name__=='__main__':main()
