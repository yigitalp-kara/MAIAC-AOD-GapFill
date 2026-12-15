#!/usr/bin/env python3
"""Inventory nominal MAIAC orbit UTC timestamps without decoding science arrays.

Only HDF global attributes and SDS.info() dimension metadata are accessed. Tile
intersection is analytic on the sinusoidal grid. Every orbit of an intersecting
tile is retained: no QA, AOD, pixel-time, or per-orbit day/night inference is made.
Year shards are resumable only with identical source stat and script identities.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

PROJECT = Path(__file__).resolve().parents[1]
VERSION = 'nominal_orbit_header_audit_v1'
DOMAIN = (10.0, 50.0, -30.0, 70.0)  # south, north, west, east
FILE_RE = re.compile(r'MCD19A2\.A(\d{7})\.(h\d{2}v\d{2})\.061\.(\d{13})\.hdf$')
STAMP_RE = re.compile(r'(\d{11})([TA])')
FILE_COLUMNS = ['date', 'tile', 'path', 'source_root', 'processing', 'size', 'mtime_ns',
                'status', 'orbit_count', 'domain_intersects', 'core_daynight_flag',
                'header_start_utc', 'header_end_utc', 'terra_min_hour', 'terra_max_hour',
                'aqua_min_hour', 'aqua_max_hour', 'error_type', 'error']
ORBIT_COLUMNS = ['date', 'tile', 'path', 'source_root', 'orbit_index', 'platform',
                 'stamp_utc', 'relative_hour', 'utc_date_offset', 'domain_intersects']


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w') as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


@dataclass(frozen=True)
class Source:
    date: str
    tile: str
    path: str
    source_root: str
    source_rank: int
    processing: str
    size: int
    mtime_ns: int


def parse_filename(name):
    match = FILE_RE.fullmatch(name)
    if not match:
        raise ValueError('Unexpected MAIAC filename')
    day = datetime.strptime(match[1], '%Y%j')
    if day.strftime('%Y%j') != match[1]:
        raise ValueError('Invalid filename year/day-of-year')
    processed = datetime.strptime(match[3], '%Y%j%H%M%S')
    if processed.strftime('%Y%j%H%M%S') != match[3]:
        raise ValueError('Invalid processing timestamp')
    return day.date().isoformat(), match[2], match[3]


def inventory_year(roots, year):
    """Stat-only inventory, one year in memory. Latest processing wins per tile/day."""
    candidates, invalid = [], []
    for rank, root in enumerate(roots):
        directory = Path(root) / str(year)
        if not directory.exists():
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.lower().endswith('.hdf') or not entry.is_file():
                    continue
                try:
                    day, tile, processing = parse_filename(entry.name)
                    if int(day[:4]) != year:
                        raise ValueError('Filename year differs from directory')
                    stat = entry.stat()
                    candidates.append(Source(day, tile, entry.path, str(root), rank,
                                             processing, stat.st_size, stat.st_mtime_ns))
                except Exception as error:
                    invalid.append({'path': entry.path, 'error_type': type(error).__name__, 'error': str(error)})
    candidates.sort(key=lambda x: (x.date, x.tile, x.processing, x.source_rank, x.path))
    groups = defaultdict(list)
    for item in candidates:
        groups[(item.date, item.tile)].append(item)
    chosen, duplicates = [], []
    for key, items in sorted(groups.items()):
        # Identical processing timestamps prefer the original root, then path.
        winner = max(items, key=lambda x: (x.processing, -x.source_rank, x.path))
        chosen.append(winner)
        if len(items) > 1:
            duplicates.extend({**asdict(item), 'selected': item == winner,
                               'selection_rule': 'newest_processing_then_original_root_then_path'} for item in items)
    digest = hashlib.sha256()
    for item in candidates:
        digest.update(json.dumps(asdict(item), sort_keys=True, separators=(',', ':')).encode() + b'\n')
    for row in invalid:
        digest.update(json.dumps(row, sort_keys=True).encode() + b'\n')
    return chosen, duplicates, invalid, digest.hexdigest(), len(candidates)


def parse_stamps(raw, granule_date, orbit_count):
    if isinstance(raw, bytes):
        raw = raw.decode('ascii')
    tokens = list(STAMP_RE.finditer(str(raw)))
    remainder = STAMP_RE.sub('', str(raw))
    if remainder.strip(' \t\r\n,;\x00') or len(tokens) != orbit_count or not tokens:
        raise ValueError('Orbit timestamp syntax/count does not match SDS dimension')
    midnight = datetime.fromisoformat(granule_date).replace(tzinfo=timezone.utc)
    result = []
    for index, token in enumerate(tokens):
        stamp = datetime.strptime(token[1], '%Y%j%H%M').replace(tzinfo=timezone.utc)
        if stamp.strftime('%Y%j%H%M') != token[1]:
            raise ValueError('Invalid orbit timestamp year/day roundtrip')
        result.append({'orbit_index': index, 'platform': token[2],
                       'stamp_utc': stamp.isoformat(),
                       'relative_hour': (stamp - midnight).total_seconds() / 3600,
                       'utc_date_offset': (stamp.date() - midnight.date()).days})
    return result


def parse_geometry(structure, shape, domain=DOMAIN):
    """Exact positive-area intersection for this northern domain spanning lon=0."""
    if isinstance(structure, bytes):
        structure = structure.decode('ascii')
    if 'GCTP_SNSOID' not in structure:
        raise ValueError('Expected MODIS sinusoidal projection')
    coords = []
    for key in ('UpperLeftPointMtrs', 'LowerRightMtrs'):
        match = re.search(rf'{key}\s*=\s*\(([^)]+)\)', structure)
        if not match:
            raise ValueError('Missing sinusoidal tile bounds')
        coords.extend(float(value) for value in match[1].split(','))
    radius_match = re.search(r'ProjParams\s*=\s*\(\s*([^,]+)', structure)
    if not radius_match:
        raise ValueError('Missing sinusoidal sphere radius')
    radius = float(radius_match[1])
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid sinusoidal sphere radius')
    ulx, uly, lrx, lry = coords
    if not all(math.isfinite(x) for x in coords) or lrx <= ulx or uly <= lry:
        raise ValueError('Invalid sinusoidal tile bounds')
    xdim = re.search(r'XDim\s*=\s*(\d+)', structure)
    ydim = re.search(r'YDim\s*=\s*(\d+)', structure)
    if not xdim or not ydim or (int(ydim[1]), int(xdim[1])) != tuple(shape):
        raise ValueError('StructMetadata and SDS dimensions disagree')
    south, north, west, east = domain
    if not (0 <= south < north < 90 and west <= 0 <= east):
        raise ValueError('Analytic intersection requires northern domain spanning longitude zero')
    low = max(math.radians(south), lry / radius)
    high = min(math.radians(north), uly / radius)
    intersects = False
    if high > low:
        # At the clipped southern latitude cos(lat) is greatest. Because west
        # <=0<=east, this is the union of domain x intervals across the tile.
        allowed_west = radius * math.cos(low) * math.radians(west)
        allowed_east = radius * math.cos(low) * math.radians(east)
        intersects = min(lrx, allowed_east) > max(ulx, allowed_west)
    return {'domain_intersects': bool(intersects), 'sphere_radius_m': radius,
            'upper_left_m': [ulx, uly], 'lower_right_m': [lrx, lry]}


def read_header(source, sd_factory=None):
    """The only HDF reader: global attribute access and SDS.info(), never SDS.get()."""
    result = {**asdict(source), 'scientific_array_reads': 0}
    try:
        if sd_factory is None:
            from pyhdf.SD import SD, SDC
            hdf = SD(source.path, SDC.READ)
        else:
            hdf = sd_factory(source.path)
        try:
            stamps = getattr(hdf, 'Orbit_time_stamp')
            structure = getattr(hdf, 'StructMetadata.0')
            try:
                core = getattr(hdf, 'CoreMetadata.0')
            except (AttributeError, KeyError):
                core = ''
            if isinstance(core, bytes):
                core = core.decode('ascii')
            flag = re.search(r'OBJECT\s*=\s*DAYNIGHTFLAG\b.*?VALUE\s*=\s*"([^"]+)"', core, re.S)
            result['core_daynight_flag'] = flag[1] if flag else 'not_recorded'
            sds = hdf.select('Optical_Depth_055')
            try:
                info = sds.info()
            finally:
                sds.endaccess()
            if info[1] != 3 or len(info[2]) != 3:
                raise ValueError('Expected AOD orbit,y,x dimensions')
            result.update(parse_geometry(structure, info[2][1:]))
            result['orbits'] = parse_stamps(stamps, source.date, int(info[2][0]))
            result['orbit_count'] = len(result['orbits'])
        finally:
            hdf.end()
        stat = Path(source.path).stat()
        if stat.st_size != source.size or stat.st_mtime_ns != source.mtime_ns:
            raise ValueError('Source stat changed during header audit')
        stamps = [row['stamp_utc'] for row in result['orbits']]
        result.update(status='ok', header_start_utc=min(stamps), header_end_utc=max(stamps))
        for platform, label in [('T', 'terra'), ('A', 'aqua')]:
            hours = [row['relative_hour'] for row in result['orbits'] if row['platform'] == platform]
            result[label + '_min_hour'] = min(hours) if hours else ''
            result[label + '_max_hour'] = max(hours) if hours else ''
    except Exception as error:
        result.update(status='error', error_type=type(error).__name__, error=str(error)[:400], orbits=[])
    return result


def bracket_times(stamp, spacing_hours):
    """Temporal interpolation endpoints, with explicit neighbouring UTC dates."""
    stamp = datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp
    midnight = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
    seconds = (stamp - midnight).total_seconds()
    step = spacing_hours * 3600
    lower = midnight + timedelta(seconds=math.floor(seconds / step) * step)
    return [lower] if lower == stamp else [lower, lower + timedelta(seconds=step)]


def observe_stat(stats, key, orbit):
    item = stats.setdefault(key, {'orbit_count': 0, 'min_relative_hour': orbit['relative_hour'],
                                 'max_relative_hour': orbit['relative_hour'],
                                 'first_stamp_utc': orbit['stamp_utc'], 'last_stamp_utc': orbit['stamp_utc']})
    item['orbit_count'] += 1
    item['min_relative_hour'] = min(item['min_relative_hour'], orbit['relative_hour'])
    item['max_relative_hour'] = max(item['max_relative_hour'], orbit['relative_hour'])
    item['first_stamp_utc'] = min(item['first_stamp_utc'], orbit['stamp_utc'])
    item['last_stamp_utc'] = max(item['last_stamp_utc'], orbit['stamp_utc'])


def add_requirements(requirements, day, orbit):
    for dataset, spacing in [('cams', 3), ('era5', 1)]:
        for endpoint in bracket_times(orbit['stamp_utc'], spacing):
            utc_date = endpoint.date().isoformat()
            key = dataset + '/' + utc_date
            item = requirements.setdefault(key, {'dataset': dataset, 'date': utc_date, 'hours_utc': [],
                                                 'source_granule_date_min': day, 'source_granule_date_max': day,
                                                 'has_cross_date_dependency': False})
            hour = endpoint.strftime('%H:00')
            if hour not in item['hours_utc']:
                item['hours_utc'].append(hour)
                item['hours_utc'].sort()
            item['source_granule_date_min'] = min(item['source_granule_date_min'], day)
            item['source_granule_date_max'] = max(item['source_granule_date_max'], day)
            item['has_cross_date_dependency'] |= utc_date != day


def new_year_summary(year):
    return {'year': year, 'files_scanned': 0, 'files_ok': 0, 'errors': 0,
            'orbit_count': 0, 'domain_orbit_count': 0, 'domain_intersecting_files': 0,
            'scientific_array_reads': 0, 'available_dates': [], 'stats_all_tiles': {},
            'stats_domain_tiles': {}, 'requirements': {}, 'core_daynight_flags': {},
            'orbit_utc_date_offsets': {}}


def observe(summary, row):
    summary['files_scanned'] += 1
    if row['status'] != 'ok':
        summary['errors'] += 1
        return
    summary['files_ok'] += 1
    summary['orbit_count'] += row['orbit_count']
    summary['domain_intersecting_files'] += int(row['domain_intersects'])
    if row['date'] not in summary['available_dates']:
        summary['available_dates'].append(row['date'])
    flag = row['core_daynight_flag']
    summary['core_daynight_flags'][flag] = summary['core_daynight_flags'].get(flag, 0) + 1
    for orbit in row['orbits']:
        offset = str(orbit['utc_date_offset'])
        summary['orbit_utc_date_offsets'][offset] = summary['orbit_utc_date_offsets'].get(offset, 0) + 1
        keys = [f"platform/{orbit['platform']}", f"year/{row['date'][:4]}/{orbit['platform']}",
                f"month/{row['date'][:7]}/{orbit['platform']}", f"tile/{row['tile']}/{orbit['platform']}"]
        for key in keys:
            observe_stat(summary['stats_all_tiles'], key, orbit)
        if row['domain_intersects']:
            summary['domain_orbit_count'] += 1
            for key in keys:
                observe_stat(summary['stats_domain_tiles'], key, orbit)
            add_requirements(summary['requirements'], row['date'], orbit)


def shard_valid(directory, signature, config_hash):
    path = directory / 'summary.json'
    if not path.exists():
        return False
    previous = json.loads(path.read_text())
    if previous.get('status') != 'complete':
        return False
    if previous['source_stat_sha256'] != signature or previous['config_sha256'] != config_hash:
        raise ValueError(f'Resume source/config identity mismatch: {directory}')
    for name, metadata in previous['output_files'].items():
        output = directory / name
        if not output.exists() or output.stat().st_size != metadata['bytes'] or digest_file(output) != metadata['sha256']:
            raise ValueError(f'Resume output integrity mismatch: {output}')
    return previous


def process_year(pool, sources, directory, summary, progress, chunk_size):
    directory.mkdir(parents=True, exist_ok=True)
    partials = {name: directory / (name + '.partial') for name in ('files.csv', 'orbits.csv', 'errors.csv')}
    with partials['files.csv'].open('w', newline='') as ff, partials['orbits.csv'].open('w', newline='') as of, partials['errors.csv'].open('w', newline='') as ef:
        fw = csv.DictWriter(ff, fieldnames=FILE_COLUMNS, extrasaction='ignore'); fw.writeheader()
        ow = csv.DictWriter(of, fieldnames=ORBIT_COLUMNS, extrasaction='ignore'); ow.writeheader()
        ew = csv.DictWriter(ef, fieldnames=['date', 'tile', 'path', 'error_type', 'error'], extrasaction='ignore'); ew.writeheader()
        for start in range(0, len(sources), chunk_size):
            for row in pool.map(read_header, sources[start:start + chunk_size], chunksize=8):
                fw.writerow(row)
                if row['status'] != 'ok':
                    ew.writerow(row)
                else:
                    for orbit in row['orbits']:
                        ow.writerow({**{k: row[k] for k in ('date', 'tile', 'path', 'source_root', 'domain_intersects')}, **orbit})
                observe(summary, row)
            for handle in (ff, of, ef):
                handle.flush()
            progress(summary)
        for handle in (ff, of, ef):
            handle.flush(); os.fsync(handle.fileno())
    output_files = {}
    for name, partial in partials.items():
        destination = directory / name
        partial.replace(destination)
        output_files[name] = {'bytes': destination.stat().st_size, 'sha256': digest_file(destination)}
    return output_files


def merge_summaries(summaries):
    combined = new_year_summary('all')
    for summary in summaries:
        for key in ('files_scanned', 'files_ok', 'errors', 'orbit_count', 'domain_orbit_count', 'domain_intersecting_files'):
            combined[key] += summary[key]
        combined['available_dates'].extend(summary['available_dates'])
        for key in ('core_daynight_flags', 'orbit_utc_date_offsets'):
            counts = Counter(combined[key]); counts.update(summary[key]); combined[key] = dict(counts)
        for category in ('stats_all_tiles', 'stats_domain_tiles'):
            for key, incoming in summary[category].items():
                if key not in combined[category]:
                    combined[category][key] = dict(incoming)
                else:
                    current = combined[category][key]
                    current['orbit_count'] += incoming['orbit_count']
                    for metric in ('min_relative_hour', 'first_stamp_utc'):
                        current[metric] = min(current[metric], incoming[metric])
                    for metric in ('max_relative_hour', 'last_stamp_utc'):
                        current[metric] = max(current[metric], incoming[metric])
        for key, incoming in summary['requirements'].items():
            if key not in combined['requirements']:
                combined['requirements'][key] = {**incoming, 'hours_utc': list(incoming['hours_utc'])}
            else:
                current = combined['requirements'][key]
                current['hours_utc'] = sorted(set(current['hours_utc']) | set(incoming['hours_utc']))
                current['source_granule_date_min'] = min(current['source_granule_date_min'], incoming['source_granule_date_min'])
                current['source_granule_date_max'] = max(current['source_granule_date_max'], incoming['source_granule_date_max'])
                current['has_cross_date_dependency'] |= incoming['has_cross_date_dependency']
    return combined


def finalize_summary(out, summaries, start_year, end_year, status, config, counters, seconds):
    merged = merge_summaries(summaries)
    requirements = sorted(merged.pop('requirements').values(), key=lambda x: (x['dataset'], x['date']))
    required_csv = out / 'required_dates.csv'
    with required_csv.with_suffix('.csv.partial').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset', 'date', 'hours_utc', 'source_granule_date_min', 'source_granule_date_max', 'has_cross_date_dependency'])
        writer.writeheader()
        for row in requirements:
            writer.writerow({**row, 'hours_utc': ';'.join(row['hours_utc'])})
    required_csv.with_suffix('.csv.partial').replace(required_csv)
    hours, per_month, ranges = {'cams': set(), 'era5': set()}, {}, {}
    for row in requirements:
        hours[row['dataset']].update(row['hours_utc'])
        month = per_month.setdefault(row['date'][:7], {'cams': set(), 'era5': set()})
        month[row['dataset']].update(row['hours_utc'])
    for dataset in hours:
        dates = [r['date'] for r in requirements if r['dataset'] == dataset]
        ranges[dataset] = [min(dates), max(dates)] if dates else []
    first, last = date(start_year, 1, 1), date(end_year, 12, 31)
    available = set(merged.pop('available_dates'))
    missing = [(first + timedelta(days=n)).isoformat() for n in range((last-first).days + 1) if (first + timedelta(days=n)).isoformat() not in available]
    summary = {**merged, 'version': VERSION, 'status': status, 'created_utc': utc_now(),
               'config': config, 'elapsed_seconds': seconds,
               'coverage': {'start_date': first.isoformat(), 'end_date': last.isoformat(),
                            'expected_calendar_days': (last-first).days + 1, 'available_dates': len(available),
                            'missing_dates': missing, **counters,
                            **{k: merged[k] for k in ('files_scanned', 'files_ok', 'errors', 'scientific_array_reads')}},
               'required_hours': {k: sorted(v) for k, v in hours.items()},
               'per_month': {k: {ds: sorted(v) for ds, v in month.items()} for k, month in sorted(per_month.items())},
               'required_date_range': ranges,
               'boundary_requirements': {'cross_date_dataset_date_rows': sum(r['has_cross_date_dependency'] for r in requirements),
                                         'orbit_utc_date_offsets': merged['orbit_utc_date_offsets']},
               'required_dates_csv': {'path': str(required_csv), 'sha256': digest_file(required_csv), 'bytes': required_csv.stat().st_size},
               'year_shards': [str(out / str(s['year']) / 'summary.json') for s in summaries],
               'limitations': ['Nominal tile-orbit timestamps, not exact pixel overpass times.',
                               'Every orbit of an analytically intersecting tile contributes; no AOD/QA or day/night filtering.',
                               'Completeness means all selected existing files were audited successfully; absent source dates remain explicit.',
                               'Required hours are conservative interpolation brackets, grouped by the actual UTC download date.']}
    atomic_json(out / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-root', type=Path, default=PROJECT.parent / 'MAIAC')
    parser.add_argument('--recovery-root', type=Path, default=PROJECT / 'data/raw_recovery/MAIAC')
    parser.add_argument('--out-dir', type=Path, default=PROJECT / 'results/rebuild_2026_11_30/time_alignment/full_orbit_audit_v1')
    parser.add_argument('--start-year', type=int, default=2003)
    parser.add_argument('--end-year', type=int, default=2025)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--chunk-size', type=int, default=500)
    parser.add_argument('--limit', type=int, default=0, help='Benchmark only; forces status=partial')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.end_year < args.start_year or args.chunk_size < 1 or args.limit < 0:
        parser.error('Invalid year range, chunk size or limit')
    roots = [args.original_root.resolve(), args.recovery_root.resolve()]
    if not roots[0].is_dir():
        parser.error('Original MAIAC root does not exist')
    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    config = {'version': VERSION, 'script_sha256': digest_file(__file__), 'roots': list(map(str, roots)),
              'domain_s_n_w_e': DOMAIN, 'start_year': args.start_year, 'end_year': args.end_year,
              'scientific_array_reads': 0, 'timestamp_semantics': 'nominal_tile_orbit_UTC_no_QA_no_daynight_filter'}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summaries = []; signatures = {}; counters = {'selected_files': 0, 'candidate_files': 0, 'duplicate_candidates': 0, 'invalid_filenames': 0}
    with (out / '.audit.lock').open('a') as lock, ProcessPoolExecutor(max_workers=args.workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(out / 'progress.json', {'status': 'starting', 'started_utc': utc_now(), 'scientific_array_reads': 0})
        for year in range(args.start_year, args.end_year + 1):
            chosen, duplicates, invalid, signature, candidate_count = inventory_year(roots, year)
            directory = out / str(year)
            signatures[year] = signature
            counters['selected_files'] += len(chosen); counters['candidate_files'] += candidate_count
            counters['duplicate_candidates'] += len(duplicates); counters['invalid_filenames'] += len(invalid)
            previous = shard_valid(directory, signature, config_hash) if args.resume and not args.limit else False
            if previous:
                summaries.append(previous)
                print(json.dumps({'year': year, 'status': 'resumed', 'files_ok': previous['files_ok']}), flush=True)
                continue
            if directory.joinpath('summary.json').exists() and not args.resume:
                raise ValueError(f'Existing shard requires --resume: {directory}')
            selected = chosen[:max(0, args.limit - sum(s['files_scanned'] for s in summaries))] if args.limit else chosen
            summary = new_year_summary(year)
            summary.update(source_stat_sha256=signature, config_sha256=config_hash, selected_files=len(chosen),
                           candidate_files=candidate_count, duplicate_candidates=len(duplicates), invalid_filenames=invalid)
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / 'duplicates.json', duplicates)
            atomic_json(directory / 'invalid_filenames.json', invalid)
            baseline = sum(s['files_scanned'] for s in summaries)
            def progress(current):
                row = {'status': 'running', 'year': year, 'year_files_scanned': current['files_scanned'],
                       'year_selected_files': len(chosen), 'files_scanned': baseline + current['files_scanned'],
                       'errors': sum(s['errors'] for s in summaries) + current['errors'],
                       'elapsed_seconds': round(time.monotonic() - started, 3), 'scientific_array_reads': 0}
                atomic_json(out / 'progress.json', row)
                print(json.dumps(row), flush=True)
            summary['output_files'] = process_year(pool, selected, directory, summary, progress, args.chunk_size)
            summary['status'] = 'complete' if not args.limit and not summary['errors'] and not invalid and summary['files_ok'] == len(chosen) else ('partial' if args.limit else 'failed')
            atomic_json(directory / 'summary.json', summary)
            summaries.append(summary)
            if args.limit and sum(s['files_scanned'] for s in summaries) >= args.limit:
                break
        status = 'partial' if args.limit else ('failed' if any(s['status'] != 'complete' for s in summaries) else 'complete')
        # Detect additions/replacements during the audit before declaring completion.
        if status == 'complete':
            for year, signature in signatures.items():
                if inventory_year(roots, year)[3] != signature:
                    raise ValueError(f'Source inventory changed during audit: {year}')
        result = finalize_summary(out, summaries, args.start_year, args.end_year, status, config, counters, round(time.monotonic()-started, 3))
        atomic_json(out / 'progress.json', {'status': status, 'files_scanned': result['files_scanned'],
                                           'files_ok': result['files_ok'], 'errors': result['errors'],
                                           'scientific_array_reads': 0, 'elapsed_seconds': result['elapsed_seconds']})
        print(json.dumps({'status': status, 'summary': str(out / 'summary.json'),
                          'files_scanned': result['files_scanned'], 'errors': result['errors'],
                          'seconds': result['elapsed_seconds'], 'required_hours': result['required_hours']}), flush=True)
        return 1 if status == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
