#!/usr/bin/env python3
"""One-shot chain: wait for verified fixed-forest min5 results, audit intervals."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now
from scripts.run_rf_min5_uncertainty import read_plan, independent
from scripts.run_rf_seed_confirmation import signature


def main(root):
    plan = json.loads((root/'plan.json').read_text())
    if signature({k:v for k,v in plan.items() if k != 'signature'}) != plan['signature']: raise ValueError('Pipeline plan changed')
    source = PROJECT/plan['evaluation_source']; output = PROJECT/plan['analysis_output']; design = json.loads((PROJECT/plan['analysis_config']).read_text())
    with open(root/'.run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = dict(state='waiting_for_independent_evaluation_audit', started_utc=now(), evaluation_source=plan['evaluation_source'],
            analysis_output=plan['analysis_output'], model_fit_performed=False, calibration_or_final_values_opened=False)
        def update(**kw): status.update(kw, updated_utc=now()); atomic_json(root/'status.json', status)
        try:
            while True:
                for name, digest in plan['frozen_sha256'].items():
                    if sha256_file(PROJECT/name) != digest: raise ValueError('Pipeline/preflight identity changed: '+name)
                if (source/'independent_verification.json').exists():
                    ep = read_plan(source); independent(source, ep)
                    if ep['models'] != plan['models'] or ep['evaluation_signature'] != design['inputs_signature'] or ep['verification_subset']:
                        raise ValueError('Completed evaluation differs from frozen score-free scope')
                    break
                upstream = json.loads((source/'status.json').read_text()) if (source/'status.json').exists() else {}
                dependency = PROJECT/plan['evaluation_pipeline']/'status.json'
                depstate = json.loads(dependency.read_text()) if dependency.exists() else {}
                for state in (upstream, depstate):
                    if state.get('state') in ('failed', 'independent_verification_failed'): raise RuntimeError('Evaluation dependency failed: '+state.get('error', ''))
                update(evaluation_state=upstream.get('state', depstate.get('state')), evaluation_models_completed=upstream.get('models_completed', 0))
                time.sleep(30)
            update(state='auditing_and_computing_paired_intervals')
            subprocess.run([sys.executable, str(PROJECT/'scripts/run_rf_min5_uncertainty.py'), '--config', str(PROJECT/plan['analysis_config']),
                '--out-dir', str(output), '--workers', '4'], cwd=PROJECT, check=True)
            if not (output/'independent_verification.json').exists():
                subprocess.run([sys.executable, str(PROJECT/'scripts/verify_rf_min5_uncertainty.py'), '--root', str(output)], cwd=PROJECT, check=True)
            op = read_plan(output); independent(output, op)
            update(state='complete_and_independently_verified', completed_utc=now(), analysis_signature=op['signature'], reported_results=100, contrasts_per_method=950)
        except Exception as exc: update(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out-dir', type=Path, required=True)
    main(p.parse_args().out_dir.resolve())
