"""Inventory raw filenames for all dates without opening final-test data arrays."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maiac-dir', type=Path, default=PROJECT.parent/'MAIAC')
    parser.add_argument('--out-dir', type=Path, default=PROJECT/'results/rebuild_2026_11_30')
    args = parser.parse_args()
    counts, collections, tiles = Counter(), Counter(), defaultdict(Counter)
    malformed = []
    pattern = re.compile(r'^MCD19A2\.A(\d{4})(\d{3})\.(h\d{2}v\d{2})\.(\d+)\..*\.hdf$')
    for year in range(2003, 2026):
        for path in sorted((args.maiac_dir/str(year)).glob('*.hdf')):
            match = pattern.match(path.name)
            if not match:
                malformed.append(str(path)); continue
            yyyy, doy, tile, collection = match.groups()
            day = date(int(yyyy), 1, 1) + timedelta(days=int(doy)-1)
            if day.year != year:
                malformed.append(str(path)); continue
            key = day.isoformat()
            counts[key] += 1; tiles[key][tile] += 1; collections[collection] += 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    missing, duplicate_days = [], []
    with (args.out_dir/'raw_maiac_calendar.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['date', 'raw_hdf_files', 'unique_tiles', 'duplicated_tile_ids'])
        day = date(2003, 1, 1)
        while day <= date(2025, 12, 31):
            key = day.isoformat(); duplicates = sorted(t for t, n in tiles[key].items() if n > 1)
            writer.writerow([key, counts[key], len(tiles[key]), '|'.join(duplicates)])
            if not counts[key]: missing.append(key)
            if duplicates: duplicate_days.append({'date': key, 'tiles': duplicates})
            day += timedelta(days=1)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'raw_root': str(args.maiac_dir),
              'calendar_days': 8401, 'raw_hdf_files': sum(counts.values()),
              'collections': dict(collections), 'missing_dates': missing,
              'duplicate_tile_dates': duplicate_days, 'malformed_paths': malformed,
              'data_arrays_opened': 0,
              'limitation': 'Filename/calendar inventory only, not HDF corruption or scientific validity verification.'}
    (args.out_dir/'raw_maiac_inventory.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['malformed_paths', 'duplicate_tile_dates']}, indent=2))


if __name__ == '__main__':
    main()
