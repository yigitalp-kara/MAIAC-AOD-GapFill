"""Build reusable GRIB header/offset indices; never decode scientific arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.subdaily import build_index, load_sources, digest
from src.revision.build_daily_features import atomic_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=PROJECT/'config/subdaily_download_plan_by_utc_v1.json')
    p.add_argument('--completion', type=Path, default=PROJECT/'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json')
    p.add_argument('--out-dir', type=Path, default=PROJECT/'data/subdaily_predictors/header_index_v1')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error('positive workers required')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = load_sources(args.manifest, args.completion)
        state = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                 'total_sources': len(sources), 'completed': [], 'scientific_values_decoded': False,
                 'manifest_sha256': digest(args.manifest), 'code_sha256': digest(PROJECT/'src/revision/subdaily.py')}
        atomic_json(args.out_dir/'status.json', state)
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(build_index, s, args.out_dir): s['id'] for s in sources}
                for future in as_completed(futures):
                    state['completed'].append(future.result())
                    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
                    atomic_json(args.out_dir/'status.json', state)
                    print(f"Indexed {len(state['completed'])}/{len(sources)}: {futures[future]}", flush=True)
            state['state'] = 'complete'
        except Exception as exc:
            state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            state['updated_utc'] = datetime.now(timezone.utc).isoformat()
            atomic_json(args.out_dir/'status.json', state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
