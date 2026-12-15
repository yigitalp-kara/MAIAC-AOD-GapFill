#!/usr/bin/env python3
"""Run full native5 fusion once the independent score-free integration passes."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_rf_min5_uncertainty import read_plan,independent
from scripts.run_rf_seed_confirmation import signature


def main(root):
    plan=json.loads((root/'plan.json').read_text())
    if signature({k:v for k,v in plan.items() if k!='signature'})!=plan['signature']:raise ValueError('Pipeline identity changed')
    source=PROJECT/plan['integration_root'];out=PROJECT/plan['full_output']
    with open(root/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(state='waiting_for_independent_integration',started_utc=now(),model_fit_performed=False,
            calibration_or_final_values_opened=False,production_model_selected=False,scientific_closure=False)
        def update(**kw):status.update(kw,updated_utc=now());atomic_json(root/'status.json',status)
        try:
            while True:
                for name,digest in plan['frozen_sha256'].items():
                    if sha256_file(PROJECT/name)!=digest:raise ValueError('Frozen pipeline input changed: '+name)
                ip=read_plan(source,plan['integration_signature'])
                if (source/'independent_verification.json').exists():
                    independent(source,ip)
                    s=json.loads((source/'summary.json').read_text());a=json.loads((source/'completion_audit.json').read_text())
                    if not ip['moments_only'] or s['days']!=3 or s['fusion_scores_computed'] or s['signature']!=ip['signature'] or a['state']!='passed' or not all(a['checks'].values()) or a['summary_sha256']!=sha256_file(source/'summary.json'):
                        raise ValueError('Complete score-free integration required')
                    break
                state=json.loads((source/'status.json').read_text()) if (source/'status.json').exists() else {}
                if 'failed' in state.get('state',''):raise RuntimeError('Integration failed: '+state.get('error',''))
                update(integration_dates_completed=state.get('dates_completed',0),integration_stage=state.get('state','preparing_source_identity'))
                time.sleep(30)
            update(state='running_full_min5_fusion',integration_dates_completed=3)
            subprocess.run([sys.executable,str(PROJECT/'scripts/run_fusion_min5.py'),'--config',str(PROJECT/plan['config']),
                '--out-dir',str(out),'--workers','16','--verify-after'],cwd=PROJECT,check=True)
            op=read_plan(out);independent(out,op)
            update(state='complete_and_independently_verified',completed_utc=now(),full_signature=op['signature'],dates=1067,recipes_per_pool=900)
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);main(p.parse_args().out_dir.resolve())
