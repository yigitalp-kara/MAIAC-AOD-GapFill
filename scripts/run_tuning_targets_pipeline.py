#!/usr/bin/env python3
"""One-shot dependency chain: successful mask audit, then target sampling."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    root=a.out_dir.resolve();masks=PROJECT/'results/rebuild_2026_12_06/benchmark_masks_tuning_v1'
    status_path=root.with_name(root.name+'_pipeline_status.json')
    frozen={str(p.relative_to(PROJECT)):sha256_file(p) for p in [Path(__file__),
        PROJECT/'scripts/prepare_tuning_target_samples.py',PROJECT/'src/revision/mask_target_samples.py',
        PROJECT/'config/tuning_target_samples_v1.json',PROJECT/'config/expanded_tuning_protocol_v1.json',
        masks/'plan.json',masks/'summary.json']}
    status={'state':'running','stage':'awaiting_mask_audit','started_utc':now(),'workers':a.workers,
        'dependency':'phd-aod-tuning-masks-v1.service','input_and_code_sha256':frozen,
        'model_fit_performed':False,'scientific_closure':False}
    atomic_json(status_path,status)
    try:
        while True:
            if not all(sha256_file(PROJECT/n)==h for n,h in frozen.items()):raise ValueError('Queued inputs/code changed')
            dependency=json.loads((masks/'pipeline_status.json').read_text())
            if dependency['state']=='failed':raise ValueError('Mask pipeline failed: '+dependency.get('error','unknown'))
            if dependency['state']=='complete_and_audited':
                audit=json.loads((masks/'completion_audit.json').read_text())
                if (audit['state']!='passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar']
                    or dependency['audit_sha256']!=sha256_file(masks/'completion_audit.json')
                    or audit['summary_sha256']!=sha256_file(masks/'summary.json')):
                    raise ValueError('Mask completion audit identity invalid')
                status['dependency_audit_sha256']=sha256_file(masks/'completion_audit.json')
                break
            time.sleep(30)
        status.update(stage='masked_target_sampling',updated_utc=now());atomic_json(status_path,status)
        command=[sys.executable,'-u',str(PROJECT/'scripts/prepare_tuning_target_samples.py'),
            '--config',str(PROJECT/'config/tuning_target_samples_v1.json'),'--out-dir',str(root),'--workers',str(a.workers)]
        subprocess.run(command,cwd=PROJECT,check=True)
        audit=json.loads((root/'completion_audit.json').read_text())
        if audit['state']!='passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar']:
            raise ValueError('Full target sample audit did not pass')
        if not all(sha256_file(PROJECT/n)==h for n,h in frozen.items()):raise ValueError('Pipeline identity changed')
        status.update(state='complete_and_audited',stage=None,days=audit['days'],audit_sha256=sha256_file(root/'completion_audit.json'))
    except Exception as exc:
        status.update(state='failed',error=str(exc));raise
    finally:
        status['updated_utc']=now();atomic_json(status_path,status)


if __name__=='__main__':
    main()
