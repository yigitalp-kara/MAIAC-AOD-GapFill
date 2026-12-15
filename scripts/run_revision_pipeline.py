"""Run the raw-data pilot and tuning experiments as one resumable background job.

Calibration and final-test years are deliberately excluded at this stage.
"""
import argparse
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_dates(manifest, protocol):
    """Reject cross-phase dates before a builder can open raw files."""
    phases = protocol['phase_years']
    def require(day, phase):
        parsed = date.fromisoformat(day)
        lo, hi = phases[phase]
        if not lo <= parsed.year <= hi:
            raise ValueError(f'{day} is outside the permitted {phase} years')
        return day
    development = [require(day, 'development') for day in manifest['development_dates']]
    if not development:
        raise ValueError('No development dates')
    tuning = []
    for case in manifest['tuning_cases']:
        target = require(case['target_date'], 'tuning')
        donor = require(case['donor_date'], 'tuning')
        if target == donor:
            raise ValueError('A missingness donor must differ from the target date')
        tuning.extend([target, donor])
    if not tuning:
        raise ValueError('No tuning cases')
    return sorted(set(development + tuning))


def write_status(path, state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temp = path.with_suffix('.json.partial')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT/'results/rebuild_2026_11_30')
    parser.add_argument('--protocol', type=Path, default=PROJECT/'config/revision_protocol.json')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--n-jobs', type=int, default=8)
    parser.add_argument('--candidate-set', choices=['fast', 'full'], default='fast')
    args = parser.parse_args(argv)
    manifest_path = args.manifest or args.root/'pilot_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    protocol = json.loads(args.protocol.read_text())
    dates = selected_dates(manifest, protocol)
    if args.workers < 1 or args.n_jobs < 1:
        parser.error('workers and n-jobs must be positive')
    args.root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    status_path = args.root/'pipeline_status.json'
    experiment_out = args.root/'experiments'/run_id
    source_paths = [PROJECT/'src/revision/build_daily_features.py',
                    PROJECT/'src/revision/run_experiments.py', Path(__file__).resolve()]
    identity = {str(p.relative_to(PROJECT)): sha256(p) for p in source_paths}
    state = dict(run_id=run_id, state='starting', pid=os.getpid(),
                 started_utc=datetime.now(timezone.utc).isoformat(),
                 dates=dates, total_daily_files=len(dates), completed_stages=[],
                 protocol_sha256=sha256(args.protocol), manifest_sha256=sha256(manifest_path),
                 source_sha256=identity, experiment_directory=str(experiment_out),
                 candidate_set=args.candidate_set, final_test_opened=False)
    with (args.root/'.revision_pipeline.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another revision pipeline is running', file=sys.stderr)
            return 75
        write_status(status_path, state)
        stages = [
            ('build_raw_daily_features', [sys.executable, '-u', str(source_paths[0]),
             '--dates', *dates, '--out-dir', str(args.root), '--workers', str(args.workers), '--resume']),
            ('development_and_tuning_experiments', [sys.executable, '-u', '-m', 'src.revision.run_experiments',
             '--protocol', str(args.protocol), '--manifest', str(manifest_path),
             '--daily-dir', str(args.root/'daily'), '--out-dir', str(experiment_out),
             '--candidate-set', args.candidate_set, '--n-jobs', str(args.n_jobs),
             '--train-samples-per-day', '12000', '--test-samples-per-mask', '3000',
             '--bootstrap-reps', '1000', '--seed', str(protocol['seed'])])
        ]
        try:
            for name, command in stages:
                if sha256(args.protocol) != state['protocol_sha256'] or sha256(manifest_path) != state['manifest_sha256']:
                    raise RuntimeError('Protocol or manifest changed during the run')
                if any(sha256(p) != identity[str(p.relative_to(PROJECT))] for p in source_paths):
                    raise RuntimeError('Pipeline source changed during the run; start a new recorded run')
                state.update(state='running', current_stage=name, command=command)
                write_status(status_path, state)
                print(f'[{state["updated_utc"]}] START {name}', flush=True)
                subprocess.run(command, cwd=PROJECT, check=True)
                state['completed_stages'].append(name)
                write_status(status_path, state)
                print(f'[{state["updated_utc"]}] COMPLETE {name}', flush=True)
            state.update(state='complete', current_stage=None, completed_utc=datetime.now(timezone.utc).isoformat())
            write_status(status_path, state)
            return 0
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            write_status(status_path, state)
            traceback.print_exc()
            return 1


if __name__ == '__main__':
    sys.exit(main())
