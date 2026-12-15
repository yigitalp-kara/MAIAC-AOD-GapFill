"""Indexed, phase-restricted GRIB access and explicit temporal support.

Indices contain headers and byte offsets only. Values are decoded on demand for
authorised years. The acquisition manifest, not filenames, resolves source files.
No nominal orbit clock is inferred from an AOD target or retrieval QA here.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.interpolate import RegularGridInterpolator

VERSION = "subdaily_indexed_validity_v1"
CAMS = {210213: "aod469", 210207: "aod550", 210215: "aod865",
        210211: "bcaod550", 210209: "duaod550", 210210: "omaod550",
        210208: "ssaod550", 210212: "suaod550", 210072: "pm1",
        210073: "pm2p5", 210074: "pm10"}
ERA5 = {165: "u10", 166: "v10", 168: "d2m", 167: "t2m", 151: "msl",
        228029: "i10fg", 235055: "avg_tprate", 231: "ishf", 164: "tcc",
        39: "swvl1", 27: "cvl", 145: "bld", 159: "blh", 228003: "zust"}
VARIABLES = {"cams": CAMS, "era5": ERA5}
INTERVAL = {235055: "avg", 145: "accum"}
HEADER_KEYS = ("validityDate", "validityTime", "paramId", "dataDate", "dataTime",
               "stepType", "startStep", "endStep", "stepUnits", "typeOfLevel", "level")
GRID_KEYS = ("gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
             "longitudeOfFirstGridPointInDegrees", "latitudeOfLastGridPointInDegrees",
             "longitudeOfLastGridPointInDegrees", "iDirectionIncrementInDegrees",
             "jDirectionIncrementInDegrees", "iScansNegatively", "jScansPositively",
             "jPointsAreConsecutive", "alternativeRowScanning")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat_identity(path):
    path = Path(path).resolve()
    s = path.stat()
    return {"path": str(path), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def load_sources(manifest_path, completion_path):
    """Trust recorded acquisition SHA provenance, checking current size/mtime.

    This is not a repeated whole-archive checksum. Decoded messages and the source
    identity are checked again by the value reader.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    completion = json.loads(Path(completion_path).read_text())
    if completion["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Acquisition manifest differs from completion evidence")
    recorded = {r["job_id"]: r for r in completion["files"]}
    sources = []
    for job in manifest["jobs"]:
        path = Path(manifest["output_root"]) / job["target_relative"]
        identity = stat_identity(path)
        evidence = recorded[job["id"]]
        if any(identity[k] != evidence[k] for k in identity):
            raise ValueError(f"Acquired file identity changed: {path}")
        sources.append({"id": job["id"], "dataset": job["dataset"], **identity,
                        "recorded_sha256": evidence["recorded_sha256"],
                        "expected_count": evidence["validated_message_count"],
                        "dates": job["expected_dates"], "hours": job["expected_hours"],
                        "params": job["expected_param_ids"], "grid": job["expected_grid"],
                        "allow_identical_duplicates": False})
    for reuse in manifest.get("reused_sources", []):
        # The old noon ERA5 is explicitly listed; no glob-based source merging.
        if reuse["dataset"] != "era5" or reuse["utc_hours"] != ["12:00"]:
            raise ValueError("Unsupported reused source")
        identity = stat_identity(reuse["path"])
        if identity["bytes"] != reuse["bytes"]:
            raise ValueError("Reused source size changed")
        template = next(s for s in sources if s["dataset"] == "era5" and len(s["dates"]) == 8401)
        sources.append({"id": "era5_original_12utc", "dataset": "era5", **identity,
                        "recorded_sha256": None, "dates": template["dates"],
                        "hours": reuse["utc_hours"], "params": template["params"],
                        "grid": template["grid"], "expected_count": len(template["dates"])*len(template["params"])+185,
                        "allow_identical_duplicates": True})
    return sources


def index_path(source, directory):
    return Path(directory) / (source["id"] + ".sqlite")


def verify_source(source):
    if any(stat_identity(source["path"])[k] != source[k] for k in ("path", "bytes", "mtime_ns")):
        raise ValueError(f"GRIB source changed: {source['path']}")


def index_signature(source):
    return hashlib.sha256(json.dumps({"version": VERSION, "source": source}, sort_keys=True).encode()).hexdigest()


def valid_index(source, directory):
    path = index_path(source, directory)
    if not path.exists():
        return False
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='summary'").fetchone()
        info = json.loads(row[0]) if row else {}
    return info.get("signature") == index_signature(source) and info.get("complete") is True


def build_index(source, directory):
    """One transaction per source; identical duplicates only, never averaging."""
    import eccodes as ec
    verify_source(source)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = index_path(source, directory)
    if valid_index(source, directory):
        return {"id": source["id"], "state": "reused", "path": str(destination)}
    partial = destination.with_suffix(".sqlite.partial")
    partial.unlink(missing_ok=True)
    dates = {int(x.replace("-", "")) for x in source["dates"]}
    hours = {int(x.replace(":", "")) for x in source["hours"]}
    params = set(source["params"])
    count = duplicates = position = 0
    with sqlite3.connect(partial) as db, open(source["path"], "rb", buffering=0) as stream, open(source["path"], "rb", buffering=0) as duplicate_stream:
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("""CREATE TABLE messages (valid_date INTEGER, valid_time INTEGER,
                   param INTEGER, offset INTEGER, length INTEGER, header TEXT,
                   PRIMARY KEY(valid_date,valid_time,param))""")
        grid_seen = None
        while True:
            handle = ec.codes_grib_new_from_file(stream)
            if handle is None:
                break
            try:
                h = {k: ec.codes_get(handle, k) for k in HEADER_KEYS}
                offset = int(ec.codes_get_message_offset(handle))
                length = int(ec.codes_get(handle, "totalLength"))
                if offset != position:
                    raise ValueError("Noncontiguous GRIB messages")
                position = offset + length
                if h["validityDate"] not in dates or h["validityTime"] not in hours or h["paramId"] not in params:
                    raise ValueError("Message outside manifest coordinates")
                # Acquisition validated the grid of every new message. Recheck
                # each grid section signature here, including the reused source.
                grid_hash = str(ec.codes_get(handle, "md5GridSection"))
                if grid_hash != grid_seen:
                    grid = {k: ec.codes_get(handle, k) for k in GRID_KEYS}
                    for k, v in source["grid"].items():
                        if isinstance(v, (int, float)):
                            difference = ((float(grid[k])-v+180) % 360-180) if 'longitude' in k.lower() else float(grid[k])-v
                            if abs(difference) > 1e-6:
                                raise ValueError(f"Unexpected grid {k}: {grid[k]} != {v}")
                        elif grid[k] != v:
                            raise ValueError(f"Unexpected grid {k}")
                    if grid["jPointsAreConsecutive"] or grid["alternativeRowScanning"]:
                        raise ValueError("Unsupported GRIB scan order")
                    grid_seen = grid_hash
                key = (h["validityDate"], h["validityTime"], h["paramId"])
                encoded = json.dumps(h, sort_keys=True)
                try:
                    db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)", (*key, offset, length, encoded))
                except sqlite3.IntegrityError:
                    if not source["allow_identical_duplicates"]:
                        raise ValueError(f"Unexpected duplicate: {key}")
                    old_offset, old_length, old_header = db.execute(
                        "SELECT offset,length,header FROM messages WHERE valid_date=? AND valid_time=? AND param=?", key).fetchone()
                    duplicate_stream.seek(old_offset)
                    old_bytes = duplicate_stream.read(old_length)
                    if encoded != old_header or old_length != length or old_bytes != ec.codes_get_message(handle):
                        raise ValueError(f"Conflicting duplicate: {key}")
                    duplicates += 1
                count += 1
            finally:
                ec.codes_release(handle)
        unique = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        if count != source["expected_count"] or unique != len(dates)*len(hours)*len(params) or position != source["bytes"]:
            raise ValueError("Index coverage/count/file length mismatch")
        verify_source(source)
        summary = {"id": source["id"], "signature": index_signature(source), "complete": True,
                   "message_count": count, "unique_coordinates": unique, "identical_duplicates": duplicates,
                   "source": source, "scientific_values_decoded": False,
                   "created_utc": datetime.now(timezone.utc).isoformat()}
        db.execute("INSERT INTO metadata VALUES ('summary',?)", (json.dumps(summary),))
    partial.replace(destination)
    return {k: v for k, v in summary.items() if k != "source"}


def utc(value):
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00")) if not isinstance(value, datetime) else value
    if result.tzinfo is None:
        raise ValueError("An explicit UTC offset is required")
    return result.astimezone(timezone.utc)


def temporal_support(timestamp, spacing_hours, *, interval=False):
    """Instantaneous linear brackets, or the containing hour (start,end].

    At an exact hourly boundary the interval ending there is used. ERA5 bld
    already contains a one-hour increment: it must NOT be differenced again.
    """
    timestamp = utc(timestamp)
    floor = timestamp.replace(hour=(timestamp.hour // spacing_hours)*spacing_hours, minute=0, second=0, microsecond=0)
    if timestamp == floor:
        return [(floor, 1.0)]
    upper = floor + timedelta(hours=spacing_hours)
    if interval:
        if spacing_hours != 1:
            raise ValueError("Only hourly interval products are supported")
        return [(upper, 1.0)]
    weight = (timestamp - floor).total_seconds() / (spacing_hours*3600)
    return [(floor, 1-weight), (upper, weight)]


def validate_semantics(header, param):
    if param in INTERVAL:
        if header["stepType"] != INTERVAL[param] or header["stepUnits"] != 1 or float(header["endStep"])-float(header["startStep"]) != 1:
            raise ValueError(f"Expected one-hour {INTERVAL[param]} for {param}: {header}")
    elif header["stepType"] != "instant":
        raise ValueError(f"Expected instantaneous field for {param}")
    if param == 39:
        if (header["typeOfLevel"] != "depthBelowLandLayer" or header["level"] != 0
                or header.get("topLevel") != 0 or header.get("bottomLevel") != 7):
            raise ValueError("Expected ERA5 soil layer 1, 0-7 cm")
    elif header["typeOfLevel"] != "surface" or header["level"] != 0:
        raise ValueError("Unexpected level")


class SubdailyReader:
    def __init__(self, sources, index_directory, *, allowed_years, cache_fields=64):
        self.sources, self.directory = sources, Path(index_directory)
        self.allowed_years = frozenset(allowed_years)
        if not self.allowed_years:
            raise ValueError("Explicit nonempty allowed years required")
        self.cache_fields, self.cache, self.connections = cache_fields, OrderedDict(), {}
        self.routes = {}
        for source in sources:
            verify_source(source)
            if not valid_index(source, self.directory):
                raise ValueError(f"Missing or stale index: {source['id']}")
            for day in source["dates"]:
                for hour in source["hours"]:
                    key = (source["dataset"], day, hour)
                    if key in self.routes:
                        raise ValueError(f"Ambiguous source for {key}")
                    self.routes[key] = source

    def close(self):
        for connection in self.connections.values():
            connection.close()
        self.connections.clear()
        self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def field(self, dataset, param, valid):
        import eccodes as ec
        valid = utc(valid)
        if valid.year not in self.allowed_years:
            raise ValueError(f"Scientific values forbidden for year {valid.year}")
        if valid.minute or valid.second or valid.microsecond:
            raise ValueError("Exact GRIB valid hour required")
        key = (dataset, param, valid)
        source = self.routes.get((dataset, valid.strftime("%Y-%m-%d"), valid.strftime("%H:%M")))
        if source is None:
            raise ValueError(f"No acquired support for {dataset} at {valid.isoformat()}; no extrapolation")
        verify_source(source)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if source["id"] not in self.connections:
            self.connections[source["id"]] = sqlite3.connect(f"file:{index_path(source, self.directory)}?mode=ro", uri=True)
        row = self.connections[source["id"]].execute(
            "SELECT offset,length,header FROM messages WHERE valid_date=? AND valid_time=? AND param=?",
            (int(valid.strftime("%Y%m%d")), valid.hour*100, param)).fetchone()
        if row is None:
            raise ValueError("Missing indexed parameter")
        offset, length, encoded = row
        with open(source["path"], "rb", buffering=0) as stream:
            stream.seek(offset)
            handle = ec.codes_grib_new_from_file(stream)
            if handle is None:
                raise ValueError("Missing indexed message")
            try:
                header = {k: ec.codes_get(handle, k) for k in HEADER_KEYS}
                if json.dumps(header, sort_keys=True) != encoded or ec.codes_get(handle, "totalLength") != length:
                    raise ValueError("GRIB header changed since indexing")
                if param == 39:
                    header.update({k: ec.codes_get(handle, k) for k in ("topLevel", "bottomLevel")})
                validate_semantics(header, param)
                ni, nj = int(ec.codes_get(handle, "Ni")), int(ec.codes_get(handle, "Nj"))
                lat = np.asarray(ec.codes_get_array(handle, "latitudes")).reshape(nj, ni)
                lon = ((np.asarray(ec.codes_get_array(handle, "longitudes")) + 180) % 360 - 180).reshape(nj, ni)
                if not np.allclose(lat, lat[:, :1]) or not np.allclose(lon, lon[:1, :]):
                    raise ValueError("Expected rectilinear latitude/longitude grid")
                values = np.asarray(ec.codes_get_values(handle), dtype=float).reshape(nj, ni)
                if ec.codes_get(handle, "bitmapPresent"):
                    bitmap = np.asarray(ec.codes_get_array(handle, "bitmap")).reshape(nj, ni)
                    values[bitmap == 0] = np.nan
                iy, ix = np.argsort(lat[:, 0]), np.argsort(lon[0, :])
                lat, lon, values = lat[iy, 0], lon[0, ix], values[np.ix_(iy, ix)]
                meta = {**header, "units": str(ec.codes_get(handle, "units")), "source_id": source["id"],
                        "message_offset": offset, "valid_time": valid.isoformat()}
            finally:
                ec.codes_release(handle)
        verify_source(source)
        result = (RegularGridInterpolator((lat, lon), values, bounds_error=True), meta)
        self.cache[key] = result
        while len(self.cache) > self.cache_fields:
            self.cache.popitem(last=False)
        return result

    def sample(self, dataset, param, timestamp, latitude, longitude):
        """Bilinear space + linear time for raw instantaneous components.

        Interval variables use the hour containing the nominal orbit, preserving
        their hourly mean/increment units. No AOD or QA argument is accepted.
        """
        timestamp = utc(timestamp)
        if timestamp.year not in self.allowed_years:
            raise ValueError(f"Requested year {timestamp.year} is not authorised")
        if param not in VARIABLES[dataset]:
            raise ValueError("Unknown parameter for dataset")
        lat, lon = np.broadcast_arrays(latitude, longitude)
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("Nonfinite sample coordinates")
        points = np.column_stack((lat.ravel(), lon.ravel()))
        support = temporal_support(timestamp, 3 if dataset == "cams" else 1, interval=param in INTERVAL)
        output, provenance = np.zeros(len(points)), []
        for valid, weight in support:
            interp, meta = self.field(dataset, param, valid)
            output += weight * interp(points)
            provenance.append({**meta, "weight": weight})
        return output.reshape(lat.shape), provenance

    def raw_features(self, timestamp, latitude, longitude):
        output, provenance = {}, {}
        for dataset, variables in VARIABLES.items():
            output[dataset] = {}
            for param, name in variables.items():
                output[dataset][name], provenance[name] = self.sample(dataset, param, timestamp, latitude, longitude)
        return output, provenance
