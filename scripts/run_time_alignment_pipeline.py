"""One-shot overpass-only v2 chain: indices -> smoke -> 75-day development.

This does not download data, run a final test, or select a production model.
The active index job owns its own lock. Failures stop the chain explicitly.
"""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json
from src.revision.subdaily import digest


def main():
    root = PROJECT/'results/rebuild_2026_12_05'
    root.mkdir(parents=True, exist_ok=True)
    status_path = root/'time_alignment_pipeline_v2_status.json'
    sources = [PROJECT/p for p in ['src/revision/subdaily.py', 'src/revision/geometry_clock.py',
               'src/revision/time_alignment_experiment.py', 'src/revision/native_collocation.py',
               'src/revision/build_daily_features.py', 'config/time_alignment_development_v2.json',
               'config/revision_protocol.json', 'scripts/run_time_alignment_pipeline.py']]
    fingerprints = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
    state = {'state': 'waiting_for_indices', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'source_sha256': fingerprints, 'completed_stages': [], 'final_test_values_opened': False,
             'design': str(PROJECT/'config/time_alignment_development_v2.json'), 'predictor_mode': 'overpass_only'}
    def publish():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, state)
    def unchanged():
        if any(digest(p) != fingerprints[str(p.relative_to(PROJECT))] for p in sources):
            raise ValueError('Code/design changed after background dispatch; record a new run')
    with (root/'.time_alignment_pipeline_v2.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish()
        try:
            deadline = time.monotonic()+4*3600
            while True:
                unchanged()
                indices = json.loads((PROJECT/'data/subdaily_predictors/header_index_v1/status.json').read_text())
                state['index_completed_sources'] = len(indices['completed'])
                state['index_total_sources'] = indices['total_sources']
                if indices['state'] == 'complete':
                    break
                if indices['state'] == 'failed':
                    raise RuntimeError('Index stage failed; inspect its status/log')
                if time.monotonic() > deadline:
                    raise TimeoutError('Index wait exceeded 4 hours; no experiment started')
                publish()
                time.sleep(10)
            state['completed_stages'].append('header_indices')
            stages = [('two_day_smoke', ['--out-dir', str(root/'overpass_smoke_v2'),
                                        '--only-dates', '2003-01-05', '2012-04-18']),
                      ('75_day_development_e01_e02', ['--out-dir', str(root/'overpass_development_v2')])]
            for stage, extra in stages:
                unchanged()
                state.update(state='running', current_stage=stage)
                publish()
                print(f"[{state['updated_utc']}] START {stage}", flush=True)
                subprocess.run([sys.executable, '-u', '-m', 'src.revision.time_alignment_experiment', *extra],
                               cwd=PROJECT, check=True)
                state['completed_stages'].append(stage)
                publish()
                print(f"[{state['updated_utc']}] COMPLETE {stage}", flush=True)
            state.update(state='complete', current_stage=None)
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            publish()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
