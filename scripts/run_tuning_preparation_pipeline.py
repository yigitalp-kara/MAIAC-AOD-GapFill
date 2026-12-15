#!/usr/bin/env python3
"""One-shot preparation of all tuning dates, followed by a complete audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.full_development import now


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=a.out_dir.resolve();root.mkdir(parents=True,exist_ok=True)
    state={'state':'running','stage':'tuning_input_preparation','started_utc':now(),'model_fit_performed':False,'scientific_closure':False}
    atomic_json(root/'pipeline_status.json',state)
    try:
        cmd=[sys.executable,'-u','-m','src.revision.tuning_preparation','--out-dir',str(root),'--workers',str(a.workers)]
        if a.resume:cmd.append('--resume')
        subprocess.run(cmd,cwd=PROJECT,check=True)
        state.update(stage='completion_audit',updated_utc=now());atomic_json(root/'pipeline_status.json',state)
        if not (root/'completion_audit.json').exists():
            subprocess.run([sys.executable,'-u',str(PROJECT/'scripts/audit_tuning_preparation.py'),'--root',str(root),'--workers',str(a.workers)],cwd=PROJECT,check=True)
        audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not audit['full_tuning_calendar']:raise RuntimeError('Full tuning audit required')
        if audit['summary_sha256']!=sha256_file(root/'summary.json'):raise RuntimeError('Summary identity changed')
        state.update(state='complete_and_audited',stage=None,days=audit['days'],eligible_days=audit['eligible_days'],target_rows=audit['target_rows'],audit_sha256=sha256_file(root/'completion_audit.json'))
    except Exception as exc:
        state.update(state='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_utc']=now();atomic_json(root/'pipeline_status.json',state)


if __name__=='__main__':main()
