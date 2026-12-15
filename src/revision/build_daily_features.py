"""Build fresh candidate daily fields directly from MAIAC HDF and noon GRIB.

No historical daily product, training parquet or fitted model is read. The new
MAIAC target averages valid orbits equally within each native pixel, then averages
those native daily pixels equally within each 0.05-degree cell. This is an
experimental preprocessing candidate, not a selected or validated final product.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from core.maiac_processing import parse_aod_qa, extract_maiac_tile_pixels
from features.feature_engineering import (build_feature_dict, get_expected_cams_vars,
                                           get_expected_era5_vars)
from models.model_registry import get_feature_lists

VERSION = "raw_equal_orbit_native_mean_v1"
LAT = 10.025 + np.arange(800) * .05
LON = -29.975 + np.arange(2000) * .05
SHAPE = (len(LAT), len(LON))
C_OBS_DEFINITION = ("Fraction of native pixel centres in the cell with at least one "
                    "QA/fill/valid_range-valid orbit: observed_native_pixel_count/native_pixel_count; "
                    "zero with no native support. Coverage proxy, not calibrated uncertainty.")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path):
    path = Path(path).resolve()
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Source changed while hashing: {path}")
    return {"path": str(path), "size": after.st_size, "mtime_ns": after.st_mtime_ns,
            "sha256": digest}


def identity_hash(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def packed_valid(raw, attrs):
    """Validate in stored integer units, before applying SDS scaling."""
    valid = np.isfinite(raw)
    if "_FillValue" in attrs:
        valid &= raw != attrs["_FillValue"]
    if "valid_range" not in attrs:
        raise ValueError("MAIAC SDS valid_range metadata is required")
    low, high = np.asarray(attrs["valid_range"]).ravel()
    return valid & (raw >= low) & (raw <= high)


def native_daily_mean(raw_aod, qa, aod_attrs, qa_attrs, *, return_valid=False):
    """Equal-orbit mean; retain valid negative AOD, and reject out-of-range values.

    MAIAC packed SDS values decode as (stored-add_offset)*scale_factor. Actual
    V6.1 AOD550 has offset 0 and scale 0.001; both are read from each source.
    """
    raw_aod, qa = np.asarray(raw_aod), np.asarray(qa)
    if raw_aod.ndim != 3 or qa.shape != raw_aod.shape:
        raise ValueError("Expected matching orbit,y,x MAIAC AOD and QA arrays")
    if "scale_factor" not in aod_attrs:
        raise ValueError("MAIAC AOD scale_factor metadata is required")
    # The aerosol-model flags use bits 13--14. A copied 8-bit QA range would
    # incorrectly discard smoke/dust even when every retrieval-quality bit passes.
    if "valid_range" in qa_attrs and np.asarray(qa_attrs["valid_range"]).ravel()[1] < 65535:
        raise ValueError("Unexpected truncated QA valid_range; verify the 16-bit SDS metadata before processing")
    valid = packed_valid(raw_aod, aod_attrs) & packed_valid(qa, qa_attrs) & parse_aod_qa(qa)
    scaled = (raw_aod.astype(np.float64) - float(aod_attrs.get("add_offset", 0))) * float(aod_attrs["scale_factor"])
    count = valid.sum(axis=0, dtype=np.uint32)
    total = np.where(valid, scaled, 0.).sum(axis=0)
    mean = np.divide(total, count, out=np.full(count.shape, np.nan), where=count > 0)
    return (mean, count, valid) if return_valid else (mean, count)


def parse_orbit_times(stamps, day, orbit_count):
    """Tile orbit timestamps, NOT exact individual pixel overpass timestamps."""
    if isinstance(stamps, bytes):
        stamps = stamps.decode()
    tokens = re.findall(r"(\d{11})([TA])", stamps)
    if len(tokens) != orbit_count:
        raise ValueError("Orbit_time_stamp count differs from the AOD orbit dimension")
    midnight = datetime.fromisoformat(day)
    hours = np.array([(datetime.strptime(token, "%Y%j%H%M") - midnight).total_seconds() / 3600
                      for token, _ in tokens])
    return hours, np.array([platform == "T" for _, platform in tokens])


def cell_indices(lat, lon):
    """Half-open domain [10,50)N, [-30,70)E; finite native pixel centres only."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    valid = np.isfinite(lat) & np.isfinite(lon) & (lat >= 10) & (lat < 50) & (lon >= -30) & (lon < 70)
    ilat = np.floor((lat[valid] - 10) / .05).astype(np.int64)
    ilon = np.floor((lon[valid] + 30) / .05).astype(np.int64)
    return valid, ilat * SHAPE[1] + ilon


def grid_native_pixels(lat, lon, mean, count, mean_hour=None, terra_count=None):
    valid, ids = cell_indices(lat, lon)
    unique, inverse = np.unique(ids, return_inverse=True)
    values, counts = np.asarray(mean).ravel()[valid], np.asarray(count).ravel()[valid]
    observed = np.isfinite(values) & (counts > 0)
    result = {"indices": unique,
            "native_count": np.bincount(inverse, minlength=len(unique)),
            "observed_count": np.bincount(inverse[observed], minlength=len(unique)),
            "orbit_count": np.bincount(inverse, weights=counts, minlength=len(unique)),
            "aod_sum": np.bincount(inverse[observed], weights=values[observed], minlength=len(unique))}
    if mean_hour is not None:
        result["hour_sum"] = np.bincount(inverse[observed], weights=np.asarray(mean_hour).ravel()[valid][observed], minlength=len(unique))
        result["terra_orbit_count"] = np.bincount(inverse, weights=np.asarray(terra_count).ravel()[valid], minlength=len(unique))
    return result


def tile_geometry(struct_metadata, shape):
    if isinstance(struct_metadata, bytes):
        struct_metadata = struct_metadata.decode()
    coordinates = []
    for name in ("UpperLeftPointMtrs", "LowerRightMtrs"):
        match = re.search(rf"{name}\s*=\s*\(([^)]+)\)", struct_metadata)
        if match is None:
            raise ValueError(f"Missing HDF grid geometry: {name}")
        coordinates.extend(float(v) for v in match.group(1).split(","))
    ul_x, ul_y, lr_x, lr_y = coordinates
    ny, nx = shape
    x = ul_x + (np.arange(nx) + .5) * (lr_x - ul_x) / nx
    y = ul_y + (np.arange(ny) + .5) * (lr_y - ul_y) / ny
    return np.meshgrid(x, y)


def process_native_tile(path):
    from pyhdf.SD import SD, SDC
    import pyproj
    hdf = SD(str(path), SDC.READ)
    try:
        aod_sds, qa_sds = hdf.select("Optical_Depth_055"), hdf.select("AOD_QA")
        aod_attrs, qa_attrs = aod_sds.attributes(), qa_sds.attributes()
        mean, count, valid = native_daily_mean(aod_sds.get(), qa_sds.get(), aod_attrs, qa_attrs, return_valid=True)
        attributes = hdf.attributes()
        source_day = datetime.strptime(re.search(r"\.A(\d{7})\.", Path(path).name).group(1), "%Y%j").date().isoformat()
        hours, terra = parse_orbit_times(attributes.get("Orbit_time_stamp", ""), source_day, valid.shape[0])
        hour_total = np.sum(np.where(valid, hours[:, None, None], 0.), axis=0)
        mean_hour = np.divide(hour_total, count, out=np.full(count.shape, np.nan), where=count > 0)
        terra_count = (valid & terra[:, None, None]).sum(axis=0, dtype=np.uint32)
        del valid
        x, y = tile_geometry(attributes.get("StructMetadata.0", ""), mean.shape)
    finally:
        hdf.end()
    transformer = pyproj.Transformer.from_crs(
        "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x.ravel(), y.ravel())
    result = grid_native_pixels(lat, lon, mean, count, mean_hour, terra_count)
    result["aod_metadata"] = {k: aod_attrs[k] for k in ("scale_factor", "add_offset", "_FillValue", "valid_range") if k in aod_attrs}
    result["qa_metadata"] = {k: qa_attrs[k] for k in ("_FillValue", "valid_range")}
    # Recompute the historical weighted comparator from the same raw HDF.
    legacy = extract_maiac_tile_pixels(str(path))
    if legacy is None:
        result["legacy_indices"] = np.empty(0, dtype=np.int64)
        result["legacy_sum"] = result["legacy_weight"] = np.empty(0)
    else:
        lon, lat = transformer.transform(legacy.x.to_numpy(), legacy.y.to_numpy())
        valid, ids = cell_indices(lat, lon)
        unique, inverse = np.unique(ids, return_inverse=True)
        values, weights = legacy.aod.to_numpy()[valid], legacy.confidence.to_numpy()[valid]
        result["legacy_indices"] = unique
        result["legacy_sum"] = np.bincount(inverse, weights=values * weights, minlength=len(unique))
        result["legacy_weight"] = np.bincount(inverse, weights=weights, minlength=len(unique))
    return result


def aggregate_tiles(files, workers):
    size = int(np.prod(SHAPE))
    totals = {name: np.zeros(size, dtype=np.float64) for name in
              ("native_count", "observed_count", "orbit_count", "aod_sum", "hour_sum", "terra_orbit_count", "legacy_sum", "legacy_weight")}
    metadata = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, tile in enumerate(pool.map(process_native_tile, files, chunksize=1), 1):
            for key in ("native_count", "observed_count", "orbit_count", "aod_sum", "hour_sum", "terra_orbit_count"):
                totals[key][tile["indices"]] += tile[key]
            for key in ("legacy_sum", "legacy_weight"):
                totals[key][tile["legacy_indices"]] += tile[key]
            metadata.append({"path": str(files[index-1]), "aod": tile["aod_metadata"], "qa": tile["qa_metadata"]})
            if index % 10 == 0 or index == len(files):
                print(f"  MAIAC tiles {index}/{len(files)}", flush=True)
    aod = np.divide(totals["aod_sum"], totals["observed_count"], out=np.full(size, np.nan), where=totals["observed_count"] > 0)
    legacy = np.divide(totals["legacy_sum"], totals["legacy_weight"], out=np.full(size, np.nan), where=totals["legacy_weight"] > 0)
    coverage = np.divide(totals["observed_count"], totals["native_count"], out=np.zeros(size), where=totals["native_count"] > 0)
    mean_hour = np.divide(totals["hour_sum"], totals["observed_count"], out=np.full(size, np.nan), where=totals["observed_count"] > 0)
    terra_fraction = np.divide(totals["terra_orbit_count"], totals["orbit_count"], out=np.full(size, np.nan), where=totals["orbit_count"] > 0)
    fields = {"maiac_aod": aod.astype("f4"), "legacy_maiac_aod": legacy.astype("f4"),
              "c_obs": np.clip(coverage, 0, 1).astype("f4"),
              "observation_count": totals["orbit_count"].astype("u4"),
              "native_pixel_count": totals["native_count"].astype("u4"),
              "observed_native_pixel_count": totals["observed_count"].astype("u4"),
              "maiac_mean_overpass_hour_utc": mean_hour.astype("f4"),
              "maiac_predictor_offset_hours": (mean_hour - 12.).astype("f4"),
              "terra_observation_fraction": terra_fraction.astype("f4"),
              "missing_mask": (~np.isfinite(aod)).astype("u1")}
    return fields, metadata


def extract_grib_day(datasets, day, expected):
    """Require exact 12 UTC valid time; never silently substitute another day."""
    target = np.datetime64(day + "T12:00:00", "ns")
    output, timing = {}, {}
    for dataset in datasets:
        names = [v for v in expected if v in dataset.data_vars]
        if not names:
            continue
        ds = dataset.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in dataset.coords})
        if "valid_time" in ds.coords and ds.valid_time.dims == ("time",):
            selected = ds.swap_dims({"time": "valid_time"}).sel(valid_time=target)
        else:
            selected = ds.sel(time=target)
        valid_time = np.asarray(selected.valid_time.values if "valid_time" in selected else selected.time.values).reshape(-1)
        if len(valid_time) != 1 or valid_time[0].astype("datetime64[ns]") != target:
            raise ValueError(f"{day}: GRIB selection is not a scalar exact 12 UTC valid time")
        if float(selected.lon.max()) > 180:
            selected = selected.assign_coords(lon=((selected.lon + 180) % 360) - 180)
        selected = selected.sortby("lat").sortby("lon")
        interpolated = selected[names].interp(lat=LAT, lon=LON, method="linear")
        for name in names:
            if name in output:
                raise ValueError(f"Duplicate decoded GRIB variable: {name}")
            values = interpolated[name].squeeze().transpose("lat", "lon").to_numpy()
            if values.shape != SHAPE:
                raise ValueError(f"Unexpected GRIB shape for {name}: {values.shape}")
            output[name] = values.astype("f4").ravel()
            timing[name] = {"valid_time_utc": day + "T12:00:00Z",
                            "reference_time": str(np.asarray(selected.time.values)) if "time" in selected else "",
                            "forecast_step": str(np.asarray(selected.step.values)) if "step" in selected else ""}
    if set(output) != set(expected):
        raise ValueError(f"Missing GRIB variables: {sorted(set(expected)-set(output))}")
    return output, timing


def build_features(day, cams_datasets, era5_datasets):
    from global_land_mask import globe
    lat, lon = np.meshgrid(LAT, LON, indexing="ij")
    cams, cams_times = extract_grib_day(cams_datasets, day, get_expected_cams_vars())
    era5, era5_times = extract_grib_day(era5_datasets, day, get_expected_era5_vars())
    fields = build_feature_dict(cams, era5, lat.ravel(), lon.ravel(), globe.is_land(lat, lon).ravel().astype("u1"), date.fromisoformat(day).timetuple().tm_yday)
    if set(fields) != set(get_feature_lists()["all_derived"]):
        raise ValueError("Fresh feature set does not match the model registry")
    return {k: np.asarray(v, dtype="f4") for k, v in fields.items() if k not in ("lat", "lon")}, {"CAMS": cams_times, "ERA5": era5_times}


def validate_daily(path, day, source_hash):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        if ds.getncattr("date") != day or ds.getncattr("source_identity_sha256") != source_hash:
            raise ValueError("Daily output identity mismatch")
        required = set(get_feature_lists()["all_derived"]) | {"maiac_aod", "legacy_maiac_aod", "c_obs", "observation_count", "missing_mask"}
        if not required.issubset(ds.variables):
            raise ValueError("Daily output schema incomplete")
        if len(ds.dimensions["lat"]) != SHAPE[0] or len(ds.dimensions["lon"]) != SHAPE[1]:
            raise ValueError("Daily grid size differs")
        np.testing.assert_array_equal(ds["lat"][:], LAT)
        np.testing.assert_array_equal(ds["lon"][:], LON)
        coverage = ds["c_obs"][:]
        if not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1)):
            raise ValueError("Invalid coverage fraction")
        for name in required - {"lat", "lon"}:
            if ds[name].dimensions != ("lat", "lon"):
                raise ValueError(f"Invalid dimensions: {name}")
            ds[name][0, :8]
            ds[name][-1, -8:]


def write_daily(path, fields, day, source_hash):
    import netCDF4
    path = Path(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    os.close(fd)
    try:
        with netCDF4.Dataset(name, "w") as ds:
            ds.createDimension("lat", SHAPE[0]); ds.createDimension("lon", SHAPE[1])
            for key, values, units in (("lat", LAT, "degrees_north"), ("lon", LON, "degrees_east")):
                var = ds.createVariable(key, "f8", (key,)); var[:] = values; var.units = units
            for key, values in fields.items():
                values = np.asarray(values).reshape(SHAPE)
                kwargs = {"fill_value": np.nan} if values.dtype.kind == "f" else {}
                var = ds.createVariable(key, values.dtype, ("lat", "lon"), zlib=True, complevel=2,
                                        chunksizes=(min(200, SHAPE[0]), min(400, SHAPE[1])), **kwargs)
                var[:] = values
            ds.date = day; ds.pipeline_version = VERSION
            ds.source_identity_sha256 = source_hash
            ds.predictor_reference_time_utc = day + "T12:00:00Z"
            ds.temporal_representation = "Daily equal-orbit native MAIAC candidate with 12 UTC predictors; not overpass matched"
            ds.validation_status = "Preprocessing candidate; model comparison and independent validation pending"
            ds.c_obs_definition = C_OBS_DEFINITION
            ds["c_obs"].units = "1"
            ds["maiac_aod"].long_name = "Equal valid-orbit native daily AOD550, then equal native-pixel cell mean"
            ds["maiac_aod"].units = "1"
            ds["legacy_maiac_aod"].long_name = "Historical orbit-weighted and confidence-weighted cell mean, recomputed from raw HDF"
            ds["legacy_maiac_aod"].units = "1"
            ds["observation_count"].long_name = "Number of QA/fill/valid_range-valid native orbit-pixel measurements in the cell"
            ds["missing_mask"].long_name = "1 where the candidate native daily AOD cell is missing, 0 otherwise"
            if "maiac_mean_overpass_hour_utc" in ds.variables:
                ds["maiac_mean_overpass_hour_utc"].units = "hours since " + day + " 00:00:00 UTC"
                ds["maiac_mean_overpass_hour_utc"].long_name = "Equal-orbit then equal-native-pixel mean nominal tile orbit time; not exact pixel time"
                ds["maiac_predictor_offset_hours"].units = "hours"
                ds["maiac_predictor_offset_hours"].long_name = "Mean nominal orbit time minus 12 UTC predictor valid time"
                ds["terra_observation_fraction"].units = "1"
                ds["terra_observation_fraction"].long_name = "Terra fraction of all valid native orbit-pixel measurements in cell"
        validate_daily(name, day, source_hash)
        with open(name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def parse_dates(arguments, dates_file=None):
    text = " ".join(arguments or [])
    if dates_file:
        text += " " + Path(dates_file).read_text()
    dates = sorted({date.fromisoformat(token).isoformat() for token in re.split(r"[\s,]+", text.strip()) if token})
    if not dates:
        raise ValueError("Supply --dates or --dates-file")
    return dates


def raw_hdf_files(root, day):
    dt = date.fromisoformat(day)
    files = sorted(Path(root).joinpath(str(dt.year)).glob(f"MCD19A2.A{dt.year}{dt.timetuple().tm_yday:03d}.*.hdf"))
    if not files:
        raise FileNotFoundError(f"No raw MAIAC HDF files for {day}; refusing silent empty target")
    tile_ids = [re.search(r"\.h\d{2}v\d{2}\.", f.name).group() for f in files]
    if len(tile_ids) != len(set(tile_ids)):
        raise ValueError(f"Duplicate raw tile versions for {day}; select one version explicitly")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="*")
    parser.add_argument("--dates-file")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--maiac-dir", default=str(PROJECT.parent / "MAIAC"))
    parser.add_argument("--cams-grib", default=str(PROJECT.parent / "CAMS_EAC4_2003_2025.grib"))
    parser.add_argument("--era5-grib", default=str(PROJECT.parent / "ERA5_SingleLevel_2003_2025.grib"))
    args = parser.parse_args(argv)
    days = parse_dates(args.dates, args.dates_file)
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = Path(args.out_dir).resolve(); daily = out / "daily"; daily.mkdir(parents=True, exist_ok=True)
    with open(out / ".feature_build.lock", "a+") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Hashing raw GRIB and source-code identities...", flush=True)
        identity = {"version": VERSION, "grid": {"lat": [10, 50], "lon": [-30, 70], "resolution_deg": .05},
                    "c_obs_definition": C_OBS_DEFINITION,
                    "code": [file_identity(p) for p in (Path(__file__), PROJECT / "src/core/maiac_processing.py", PROJECT / "src/features/feature_engineering.py", PROJECT / "src/models/model_registry.py")],
                    "CAMS": file_identity(args.cams_grib), "ERA5": file_identity(args.era5_grib)}
        manifest_path = out / "feature_build_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["identity"] != identity:
                raise ValueError("Source/code identity changed: use a new output directory")
        else:
            if next(daily.glob("*.nc"), None) is not None:
                raise ValueError("Existing daily files have no build manifest; use a clean output directory")
            manifest = {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(), "completed_dates": []}
            atomic_json(manifest_path, manifest)
        cams_datasets = era5_datasets = None
        for day in days:
            started = time.monotonic()
            files = raw_hdf_files(args.maiac_dir, day)
            day_identity = {"build_identity_sha256": identity_hash(identity), "date": day,
                            "raw_hdf": [file_identity(f) for f in files]}
            source_hash = identity_hash(day_identity)
            destination = daily / f"{day}.nc"
            day_manifest = daily / f"{day}.manifest.json"
            if destination.exists():
                if not args.resume:
                    raise FileExistsError(f"{destination} exists; use --resume for verified reuse")
                previous = json.loads(day_manifest.read_text())
                if previous["source_identity"] != day_identity or previous["output_sha256"] != sha256_file(destination):
                    raise ValueError(f"{day}: source or output identity mismatch")
                validate_daily(destination, day, source_hash)
                print(f"Verified existing fresh daily {day}", flush=True)
                continue
            if cams_datasets is None:
                import cfgrib
                print("Opening raw CAMS and ERA5 GRIB datasets (once for all dates)...", flush=True)
                cams_datasets = cfgrib.open_datasets(args.cams_grib)
                era5_datasets = cfgrib.open_datasets(args.era5_grib)
                for ds in cams_datasets + era5_datasets:
                    stack.callback(ds.close)
            print(f"Building {day} from {len(files)} raw MAIAC tiles", flush=True)
            fields, metadata = aggregate_tiles(files, args.workers)
            features, timing = build_features(day, cams_datasets, era5_datasets)
            fields.update(features)
            fields["residual"] = fields["maiac_aod"] - fields["cams_aod550"]
            fields["feature_valid"] = np.logical_and.reduce([np.isfinite(v) for v in features.values()]).astype("u1")
            write_daily(destination, fields, day, source_hash)
            record = {"source_identity": day_identity, "source_identity_sha256": source_hash,
                      "output_sha256": sha256_file(destination), "output_bytes": destination.stat().st_size,
                      "maiac_sds_metadata": metadata, "predictor_times": timing,
                      "observed_grid_cells": int(np.isfinite(fields["maiac_aod"]).sum()),
                      "feature_valid_cells": int(fields["feature_valid"].sum()),
                      "seconds": time.monotonic() - started}
            atomic_json(day_manifest, record)
            manifest["completed_dates"] = sorted(set(manifest["completed_dates"]) | {day})
            manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
            print(json.dumps({k: record[k] for k in ("output_bytes", "observed_grid_cells", "feature_valid_cells", "seconds")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
