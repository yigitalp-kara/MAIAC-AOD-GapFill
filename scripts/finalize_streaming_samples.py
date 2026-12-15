#!/usr/bin/env python3
"""One-shot completion stage for an already running sample preparation job."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--smoke',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();status_path=root/'finalization_status.json';code=PROJECT/'scripts/audit_streaming_samples.py'
    source_hash=sha256_file(code);deadline=time.monotonic()+6*3600
    state={'state':'waiting_for_sample_preparation','started_utc':datetime.now(timezone.utc).isoformat(),
           'audit_script_sha256':source_hash,'model_fit_performed':False,'scientific_closure':False}
    atomic_json(status_path,state)
    try:
        while True:
            status=json.loads((root/'status.json').read_text())
            if status['state']=='failed':raise RuntimeError('Sample preparation failed: '+status.get('error','unknown'))
            if status['state']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Six-hour one-shot finalization deadline reached')
            time.sleep(20)
        if sha256_file(code)!=source_hash:raise RuntimeError('Audit source changed while preparation was running')
        state.update(state='auditing',updated_utc=datetime.now(timezone.utc).isoformat());atomic_json(status_path,state)
        subprocess.run([sys.executable,str(code),str(root),'--smoke',str(a.smoke.resolve())],cwd=PROJECT,check=True)
        audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not all(audit['checks'].values()):raise RuntimeError('Completion audit did not pass')
        state.update(state='complete_and_audited',audit_sha256=sha256_file(root/'completion_audit.json'),days=audit['days'],sample_rows=audit['sample_rows'],output_data_bytes=audit['output_data_bytes'])
    except Exception as exc:
        state.update(state='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(status_path,state)


if __name__=='__main__':main()
