#!/usr/bin/env python3
"""One-shot dependency chain: verified min5 inputs, fixed-forest evaluation."""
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
from scripts.run_rf_stage_a import identity


def main(root):
    plan=json.loads((root/'plan.json').read_text());source=PROJECT/plan['input_source'];output=PROJECT/plan['evaluation_output']
    with open(root/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status={'state':'waiting_for_independent_input_audit','started_utc':now(),'input_source':plan['input_source'],
            'evaluation_output':plan['evaluation_output'],'model_fit_performed':False,'calibration_or_final_values_opened':False}
        def update(**kw):status.update(kw,updated_utc=now());atomic_json(root/'status.json',status)
        try:
            while True:
                for name,digest in plan['frozen_sha256'].items():
                    if sha256_file(PROJECT/name)!=digest:raise ValueError('Pipeline/preflight identity changed: '+name)
                ip=json.loads((source/'plan.json').read_text())
                if ip['signature']!=plan['expected_input_signature']:raise ValueError('Input plan differs')
                if (source/'independent_verification.json').exists():
                    audit=json.loads((source/'completion_audit.json').read_text());verification=json.loads((source/'independent_verification.json').read_text())
                    if audit['state']!='passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar'] or audit['summary_sha256']!=sha256_file(source/'summary.json'):
                        raise ValueError('Input completion audit differs')
                    if verification['state']!='passed' or verification['plan_signature']!=ip['signature'] or not all(verification['checks'].values()) or verification['dates']!=1067:
                        raise ValueError('Full independent input verification differs')
                    identity(ip);break
                upstream=json.loads((source/'status.json').read_text()) if (source/'status.json').exists() else {}
                if upstream.get('state') in ('failed','independent_verification_failed'):raise RuntimeError('Input preparation failed: '+upstream.get('error',''))
                update(input_dates_completed=upstream.get('dates_completed',0),input_stage=upstream.get('stage'))
                time.sleep(30)
            update(state='running_fixed_forest_evaluation',input_dates_completed=1067)
            command=[sys.executable,str(PROJECT/'scripts/run_rf_min5_evaluation.py'),'--config',str(PROJECT/plan['evaluation_config']),
                '--out-dir',str(output),'--workers','4','--threads','4','--verify-after']
            subprocess.run(command,cwd=PROJECT,check=True)
            # On resumption, a previously completed scoring stage may still need verification.
            if not (output/'independent_verification.json').exists():
                subprocess.run([sys.executable,str(PROJECT/'scripts/verify_rf_min5_evaluation.py'),'--out-dir',str(output)],cwd=PROJECT,check=True)
            result=json.loads((output/'independent_verification.json').read_text())
            if result['state']!='passed' or not all(result['checks'].values()):raise ValueError('Evaluation verification failed')
            update(state='complete_and_independently_verified',completed_utc=now(),models=72,baselines=8)
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args();main(a.out_dir.resolve())
