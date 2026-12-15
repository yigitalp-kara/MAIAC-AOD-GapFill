"""Run development grid-input smoke checks, then the frozen 75-day build."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file
from src.models.model_registry import get_feature_lists


def verify_smoke(directory):
    state = json.loads((directory/'status.json').read_text())
    if state['state'] != 'complete' or len(state['completed_dates']) != 2:
        raise ValueError('Two-day smoke did not complete')
    checks, rows, missing = [], 0, 0
    for day in state['completed_dates']:
        root = directory/'days'/day
        record = json.loads((root/'manifest.json').read_text())
        for item in record['orbit_fragments']:
            name = item['token']+'.parquet'
            if sha256_file(root/name) != record['output_sha256'][name]:
                raise ValueError('Smoke output checksum mismatch')
            f = pd.read_parquet(root/name)
            cols = get_feature_lists()['all_derived']
            eligible = f.training_eligible.astype(bool)
            observed = f.observed_native_pixels > 0
            checks.extend([bool(np.isfinite(f[cols].to_numpy()).all()),
                           bool((f.observed_native_pixels <= f.geometry_native_pixels).all()),
                           bool((f.geometry_native_pixels > 0).all()),
                           bool(f.loc[~eligible, 'maiac_aod'].isna().all()),
                           bool(f.loc[eligible & observed, 'maiac_aod'].notna().all()),
                           bool(f.loc[~observed, 'maiac_aod'].isna().all()),
                           not bool(f.flat_grid_index.duplicated().any()),
                           not any('12utc' in c or c.startswith('noon_') for c in f)])
            rows += len(f); missing += int((~observed).sum())
    if not checks or not all(checks) or missing == 0:
        raise ValueError('Smoke must validate observed and missing target cells')
    result = {'state': 'passed', 'dates': state['completed_dates'], 'grid_rows': rows,
              'rows_without_retrieval': missing, 'fragment_checks': len(checks),
              'checked_utc': datetime.now(timezone.utc).isoformat(),
              'scientific_reviewer_closure': False}
    atomic_json(directory/'verification.json', result)
    return result


def main():
    base = PROJECT/'results/rebuild_2026_12_05'
    status = base/'orbit_grid_pipeline_v1_status.json'
    files = ['scripts/run_orbit_grid_pipeline.py', 'src/revision/orbit_grid_builder.py',
             'config/orbit_grid_development_v1.json']
    hashes = {p: sha256_file(PROJECT/p) for p in files}
    state = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'source_sha256': hashes, 'completed_stages': [], 'model_selection_performed': False}
    def publish():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(status, state)
    with (base/'.orbit_grid_pipeline_v1.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for stage, folder, extra in [
                ('two_day_grid_smoke', 'orbit_grid_smoke_v1', ['--only-dates', '2003-01-05', '2012-04-18']),
                ('75_day_grid_inputs', 'orbit_grid_development_v1', [])]:
                if any(sha256_file(PROJECT/p) != h for p, h in hashes.items()):
                    raise ValueError('Grid code/design changed after dispatch')
                state.update(current_stage=stage); publish()
                print(f'START {stage}', flush=True)
                subprocess.run([sys.executable, '-u', '-m', 'src.revision.orbit_grid_builder',
                                '--out-dir', str(base/folder), *extra], cwd=PROJECT, check=True)
                if stage == 'two_day_grid_smoke':
                    state['smoke_verification'] = verify_smoke(base/folder)
                state['completed_stages'].append(stage); publish()
                print(f'COMPLETE {stage}', flush=True)
            state.update(state='complete', current_stage=None)
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            publish()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
