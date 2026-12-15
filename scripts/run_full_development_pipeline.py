#!/usr/bin/env python3
"""One-shot background preparation followed by the full completion audit."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=a.out_dir.resolve();root.mkdir(parents=True,exist_ok=True);state_path=root/'pipeline_status.json'
    auditor=PROJECT/'scripts/audit_full_development.py';digest=sha256_file(auditor)
    state={'state':'running','stage':'full_development_preparation','started_utc':datetime.now(timezone.utc).isoformat(),'audit_script_sha256':digest,'model_fit_performed':False,'scientific_closure':False}
    atomic_json(state_path,state)
    try:
        cmd=[sys.executable,'-u','-m','src.revision.full_development','--out-dir',str(root),'--workers',str(a.workers)]
        if a.resume:cmd.append('--resume')
        subprocess.run(cmd,cwd=PROJECT,check=True)
        if sha256_file(auditor)!=digest:raise RuntimeError('Completion audit code changed during preparation')
        state.update(stage='completion_audit',updated_utc=datetime.now(timezone.utc).isoformat());atomic_json(state_path,state)
        subprocess.run([sys.executable,'-u',str(auditor),str(root)],cwd=PROJECT,check=True)
        audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not audit['full_development_calendar']:raise RuntimeError('Full calendar audit did not pass')
        state.update(state='complete_and_audited',stage=None,days=audit['days'],eligible_days=audit['eligible_days'],training_rows=audit['training_rows'],weather_rows=audit['weather_rows'],output_data_bytes=audit['output_data_bytes'],audit_sha256=sha256_file(root/'completion_audit.json'))
    except Exception as exc:
        state.update(state='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat();atomic_json(state_path,state)


if __name__=='__main__':main()
