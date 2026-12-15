#!/usr/bin/env python3
"""One-shot full development mask generation and completion audit; no model fit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args();root = a.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    auditor = PROJECT / 'scripts/audit_benchmark_masks.py'
    digest = sha256_file(auditor)
    status = {'state': 'running', 'stage': 'mask_materialisation', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'model_fit_performed': False, 'scientific_closure': False, 'audit_script_sha256': digest}
    atomic_json(root / 'pipeline_status.json', status)
    try:
        subprocess.run([sys.executable, '-u', '-m', 'src.revision.benchmark_masks', '--out-dir', str(root), '--workers', str(a.workers)], cwd=PROJECT, check=True)
        if sha256_file(auditor) != digest:
            raise ValueError('Completion audit code changed during preparation')
        status.update(stage='completion_audit', updated_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(root / 'pipeline_status.json', status)
        subprocess.run([sys.executable, '-u', str(auditor), '--root', str(root)], cwd=PROJECT, check=True)
        audit = json.loads((root / 'completion_audit.json').read_text())
        if audit['state'] != 'passed' or not audit['full_development_calendar']:
            raise ValueError('Full mask audit did not pass')
        status.update(state='complete_and_audited', stage=None, days=audit['days'], cases=audit['cases'], audit_sha256=sha256_file(root / 'completion_audit.json'))
    except Exception as exc:
        status.update(state='failed', error=str(exc));raise
    finally:
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(root / 'pipeline_status.json', status)


if __name__ == '__main__':
    main()
