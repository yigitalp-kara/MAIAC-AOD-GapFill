#!/usr/bin/env python3
"""One-shot tuning-mask preparation and audit; never starts model fitting."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.tuning_masks import now


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--audit-workers', type=int, default=4)
    a = p.parse_args()
    root = a.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    auditor = PROJECT / 'scripts/audit_tuning_masks.py'
    config = PROJECT / 'config/tuning_benchmark_masks_v1.json'
    digest = sha256_file(auditor)
    status = {'state': 'running', 'stage': 'tuning_masks', 'started_utc': now(),
              'model_fit_performed': False, 'scientific_closure': False}
    atomic_json(root / 'pipeline_status.json', status)
    try:
        subprocess.run([sys.executable, '-u', '-m', 'src.revision.tuning_masks', '--config', str(config),
                        '--out-dir', str(root), '--workers', str(a.workers)], cwd=PROJECT, check=True)
        if sha256_file(auditor) != digest:
            raise ValueError('Audit source changed')
        if not (root / 'completion_audit.json').exists():
            status.update(stage='completion_audit', updated_utc=now())
            atomic_json(root / 'pipeline_status.json', status)
            subprocess.run([sys.executable, '-u', str(auditor), '--root', str(root),
                            '--workers', str(a.audit_workers)], cwd=PROJECT, check=True)
        audit = json.loads((root / 'completion_audit.json').read_text())
        if audit['state'] != 'passed' or not all(audit['checks'].values()) or not audit['full_tuning_calendar']:
            raise ValueError('Full tuning mask audit failed')
        if audit['summary_sha256'] != sha256_file(root / 'summary.json') or audit['audit_script_sha256'] != digest:
            raise ValueError('Completed audit identity changed')
        if audit['case_summary_sha256'] != sha256_file(root / 'case_summary.parquet'):
            raise ValueError('Completed case summary changed')
        status.update(state='complete_and_audited', stage=None, days=audit['days'], cases=audit['cases'],
                      audit_sha256=sha256_file(root / 'completion_audit.json'))
    except Exception as exc:
        status.update(state='failed', error=str(exc))
        raise
    finally:
        status['updated_utc'] = now()
        atomic_json(root / 'pipeline_status.json', status)


if __name__ == '__main__':
    main()
