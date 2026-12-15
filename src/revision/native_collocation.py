"""Native MAIAC/AERONET development collocations using raw inputs only.

Run: python -m src.revision.native_collocation --dates 2003-01-05 2012-04-18

Orbit_time_stamp is mandatory: YYYYDDDHHMM[TA] entries correspond to the orbit
dimension, per https://lpdaac.usgs.gov/documents/1500/MCD19_User_Guide_V61.pdf .
These are nominal tile/orbit UTC timestamps, NOT exact pixel scan times.
Same-platform adjacent tiles are grouped only within a 10-minute timestamp
span. Median unique tile time defines the AERONET window; endpoints are saved.

The 25 km / +/-30 minute defaults are development choices, not a universal
standard. Planned spatial sensitivity: 5, 10, 25 km. Native means, single-cell
means, equal means of grid-cell means, and legacy confidence weighting are
separate estimands. Daily mosaics are evaluated separately against the union
of accepted orbit windows, with unmatched daily contributions flagged.
No trained RF, old NetCDF, CAMS, ERA5, or CHEM output is read.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyproj
from scipy.ndimage import distance_transform_edt, zoom

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT.parent
SINUSOIDAL = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
TO_SINU = pyproj.Transformer.from_crs("EPSG:4326", SINUSOIDAL, always_xy=True)
TO_GEO = pyproj.Transformer.from_crs(SINUSOIDAL, "EPSG:4326", always_xy=True)
GEOD = pyproj.Geod(ellps="WGS84")
GUIDE = "https://lpdaac.usgs.gov/documents/1500/MCD19_User_Guide_V61.pdf"


@dataclass(frozen=True)
class Settings:
    radius_km: float = 25.0
    window_minutes: float = 30.0
    min_native_pixels: int = 5
    min_aeronet_observations: int = 2
    merge_minutes: float = 10.0
    grid_degrees: float = 0.05
    max_sites: int = 20
    max_seconds: float = 300.0

    def validate(self):
        if min(self.radius_km, self.window_minutes, self.grid_degrees, self.max_seconds) <= 0:
            raise ValueError("Radius, window, resolution and time budget must be positive")
        if min(self.min_native_pixels, self.min_aeronet_observations) < 1:
            raise ValueError("Minimum sample counts must be positive")
        if self.max_sites < 0 or self.merge_minutes < 0:
            raise ValueError("Site cap and merge interval must be nonnegative")


class TimeBudgetExceeded(RuntimeError):
    pass


def parse_orbit_timestamps(value, expected_count):
    if value is None:
        raise ValueError("Missing mandatory Orbit_time_stamp; no fixed-UTC fallback")
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="strict")
    tokens = str(value).replace("\x00", "").split()
    if len(tokens) != expected_count:
        raise ValueError(f"Orbit_time_stamp has {len(tokens)} entries for {expected_count} orbits")
    result = []
    for token in tokens:
        if not re.fullmatch(r"\d{11}[TA]", token):
            raise ValueError(f"Malformed Orbit_time_stamp token {token!r}")
        dt = datetime.strptime(token[:-1], "%Y%j%H%M").replace(tzinfo=timezone.utc)
        if dt.strftime("%Y%j%H%M") != token[:-1]:
            raise ValueError(f"Invalid calendar date in Orbit_time_stamp: {token}")
        result.append((pd.Timestamp(dt), "Terra" if token[-1] == "T" else "Aqua", token))
    return result


def strict_qa(qa):
    qa = np.asarray(qa, dtype=np.uint16)
    return ((qa & 7) == 1) & (((qa >> 8) & 15) == 0) & (((qa >> 5) & 7) == 0) & (((qa >> 12) & 1) == 0) & (((qa >> 3) & 3) < 2)


def scaled_sds(sds, *, start=None, count=None):
    attrs = sds.attributes()
    raw = np.asarray(sds.get(**({} if start is None else {"start": start, "count": count})))
    finite = np.isfinite(raw) & (raw != attrs.get("_FillValue", -28672))
    scaled = (raw.astype(np.float32) - attrs.get("add_offset", 0.0)) * attrs.get("scale_factor", 1.0)
    scaled[~finite] = np.nan
    if "valid_range" not in attrs:
        raise ValueError("Missing SDS valid_range metadata")
    lower, upper = attrs["valid_range"]
    return scaled, finite & (raw >= lower) & (raw <= upper)


def tile_bounds(struct):
    def get(name):
        match = re.search(name + r"\s*=\s*\(([^)]+)\)", struct)
        if not match:
            raise ValueError(f"Missing {name} in StructMetadata.0")
        return tuple(float(x) for x in match.group(1).split(","))
    return (*get("UpperLeftPointMtrs"), *get("LowerRightMtrs"))


def station_crop_bounds(lat, lon, radius_km, resolution):
    # Include a full grid diagonal beyond the radius, to avoid partial edge cells.
    bearings = np.linspace(0, 360, 73)
    lons, lats, _ = GEOD.fwd(np.full(len(bearings), lon), np.full(len(bearings), lat),
                           bearings, np.full(len(bearings), (radius_km + 160 * resolution) * 1000))
    x, y = TO_SINU.transform(lons, lats)
    return min(x), max(x), min(y), max(y)


def crop_indices(bounds, shape, station_bounds):
    ulx, uly, lrx, lry = bounds
    rows, cols = shape
    dx, dy = (lrx - ulx) / cols, (lry - uly) / rows
    if dx <= 0 or dy >= 0:
        raise ValueError("Unexpected MAIAC tile axis orientation")
    xmin, xmax, ymin, ymax = station_bounds
    if xmax < ulx or xmin > lrx or ymax < lry or ymin > uly:
        return None
    r0, r1 = max(0, int(np.floor((uly - ymax) / -dy)) - 2), min(rows, int(np.ceil((uly - ymin) / -dy)) + 2)
    c0, c1 = max(0, int(np.floor((xmin - ulx) / dx)) - 2), min(cols, int(np.ceil((xmax - ulx) / dx)) + 2)
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


def distances_km(lat, lon, site_lat, site_lon):
    _, _, meters = GEOD.inv(np.full(np.shape(lon), site_lon), np.full(np.shape(lat), site_lat), lon, lat)
    return np.asarray(meters) / 1000


def grid_indices(lat, lon, resolution):
    return (np.floor((np.asarray(lat) - 10.0) / resolution).astype(np.int64),
            np.floor((np.asarray(lon) + 30.0) / resolution).astype(np.int64))


def load_aeronet(dates, directory, development_years):
    requested = {((pd.Timestamp(day) + pd.Timedelta(days=i)).strftime("%Y-%m-%d"))
                 for day in dates for i in (-1, 0, 1)}
    excluded_boundary_days = sorted(d for d in requested if int(d[:4]) not in development_years)
    requested -= set(excluded_boundary_days)
    columns = ["AERONET_Site", "Date(dd:mm:yyyy)", "Time(hh:mm:ss)", "Site_Latitude(Degrees)",
               "Site_Longitude(Degrees)", "Data_Quality_Level", "AOD_500nm", "440-675_Angstrom_Exponent"]
    frames, sources, rejected_level, rejected_numeric = [], [], 0, 0
    for year in sorted({int(x[:4]) for x in requested}):
        path = Path(directory) / f"AERONET_V3_L2_AOD_{year}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        wanted = [pd.Timestamp(d).strftime("%d:%m:%Y") for d in requested if int(d[:4]) == year]
        frame = pd.read_parquet(path, columns=columns, filters=[("Date(dd:mm:yyyy)", "in", wanted)])
        source_count = len(frame)
        quality = frame.Data_Quality_Level.astype(str).str.lower().str.strip() == "lev20"
        rejected_level += int((~quality).sum())
        frame = frame[quality].copy()
        frame["datetime_utc"] = pd.to_datetime(frame["Date(dd:mm:yyyy)"] + " " + frame["Time(hh:mm:ss)"],
                                               format="%d:%m:%Y %H:%M:%S", utc=True, errors="raise")
        numeric = ["AOD_500nm", "440-675_Angstrom_Exponent", "Site_Latitude(Degrees)", "Site_Longitude(Degrees)"]
        for col in numeric:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        valid = np.isfinite(frame[numeric]).all(axis=1) & (frame.AOD_500nm >= 0) & (frame["440-675_Angstrom_Exponent"] > -999)
        rejected_numeric += int((~valid).sum())
        frame = frame[valid].copy()
        frame["aeronet_aod550"] = frame.AOD_500nm * (500.0 / 550.0)**frame["440-675_Angstrom_Exponent"]
        frame = frame.rename(columns={"Site_Latitude(Degrees)": "station_lat", "Site_Longitude(Degrees)": "station_lon"})
        frames.append(frame)
        sources.append({"path": str(path), "size_bytes": path.stat().st_size, "selected_raw_rows": source_count})
    if not frames:
        raise ValueError("No requested AERONET input files")
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["AERONET_Site", "datetime_utc"]).any():
        raise ValueError("Duplicate AERONET site/timestamps; resolve before collocation")
    return frame, {"files": sources, "rejected_non_level20": rejected_level,
                   "rejected_numeric": rejected_numeric, "excluded_non_development_boundary_days": excluded_boundary_days,
                   "aod550_conversion": "AOD500*(500/550)**Angstrom440_675; per observation before mean"}


def window_reference(observations, center, minutes, minimum):
    selected = observations[(observations.datetime_utc - center).abs() <= pd.Timedelta(minutes=minutes)]
    n = len(selected)
    return {"aeronet_n": n, "aeronet_aod550": float(selected.aeronet_aod550.mean()) if n >= minimum else np.nan,
            "aeronet_window_start": (center - pd.Timedelta(minutes=minutes)).isoformat(),
            "aeronet_window_end": (center + pd.Timedelta(minutes=minutes)).isoformat(),
            "aeronet_first_observation": selected.datetime_utc.min().isoformat() if n else None,
            "aeronet_last_observation": selected.datetime_utc.max().isoformat() if n else None}


def merged_orbit_groups(parts, minutes):
    groups = []
    for platform in ("Terra", "Aqua"):
        current = []
        for part in sorted((p for p in parts if p["platform"] == platform), key=lambda p: p["time"]):
            if current and part["time"] - current[0]["time"] > pd.Timedelta(minutes=minutes):
                groups.append(current)
                current = []
            current.append(part)
        if current:
            groups.append(current)
    return sorted(groups, key=lambda group: group[0]["time"])


def overpass_values(pixels, lat, lon, settings):
    pixels = pixels.drop_duplicates("pixel_id")
    native = pixels[pixels.distance_km <= settings.radius_km]
    ci, cj = grid_indices(lat, lon, settings.grid_degrees)
    cell = pixels[(pixels.grid_i == ci) & (pixels.grid_j == cj)]
    grid = pixels.groupby(["grid_i", "grid_j"]).agg(aod=("aod", "mean"), n=("aod", "size")).reset_index()
    grid_lat = 10.0 + (grid.grid_i.to_numpy() + 0.5) * settings.grid_degrees
    grid_lon = -30.0 + (grid.grid_j.to_numpy() + 0.5) * settings.grid_degrees
    grid = grid[distances_km(grid_lat, grid_lon, lat, lon) <= settings.radius_km]
    weights = cell.legacy_confidence.to_numpy()
    weighted = np.isfinite(weights) & (weights > 0)
    return {"native_pixels": len(native), "native_aod550": float(native.aod.mean()) if len(native) >= settings.min_native_pixels else np.nan,
            "native_aod_std": float(native.aod.std(ddof=1)) if len(native) > 1 else np.nan,
            "single_cell_pixels": len(cell), "single_cell_equal_aod550": float(cell.aod.mean()) if len(cell) else np.nan,
            "grid_neighbourhood_cells": len(grid), "grid_neighbourhood_equal_aod550": float(grid.aod.mean()) if len(grid) else np.nan,
            "single_cell_legacy_weighted_aod550": float(np.average(cell.aod.to_numpy()[weighted], weights=weights[weighted])) if weighted.any() else np.nan,
            "single_cell_legacy_weighted_pixels": int(weighted.sum())}


def extract_tile(path, sites, settings, deadline):
    from pyhdf.SD import SD, SDC
    hdf = SD(str(path), SDC.READ)
    try:
        aod_sds, qa_sds = hdf.select("Optical_Depth_055"), hdf.select("AOD_QA")
        norbits, nrows, ncols = aod_sds.info()[2]
        attrs = hdf.attributes()
        stamps = parse_orbit_timestamps(attrs.get("Orbit_time_stamp"), norbits)
        if int(attrs.get("Orbit_amount", norbits)) != norbits:
            raise ValueError("Orbit_amount differs from AOD orbit dimension")
        bounds = tile_bounds(attrs["StructMetadata.0"])
        crops = [(site, crop_indices(bounds, (nrows, ncols), site["crop_bounds"])) for site in sites]
        crops = [(site, crop) for site, crop in crops if crop is not None]
        if not crops:
            return [], [], {"path": str(path), "used": False, "orbit_tokens": [x[2] for x in stamps]}
        unc_sds = hdf.select("AOD_Uncertainty")
        vza, _ = scaled_sds(hdf.select("cosVZA"))
        if vza.shape[0] != norbits:
            raise ValueError("cosVZA orbit dimension mismatch")
        vza_1km = zoom(vza, (1, nrows / vza.shape[1], ncols / vza.shape[2]), order=0)
        # Compute EDT over the FULL tile footprint, never a station crop.
        spatial_weights = np.empty((norbits, nrows, ncols), dtype=np.float32)
        for orbit in range(norbits):
            if time.monotonic() > deadline:
                raise TimeBudgetExceeded("Time budget reached while processing tile")
            if np.isfinite(vza_1km[orbit]).any():
                footprint = np.isfinite(vza_1km[orbit])
                angle = np.clip(np.nan_to_num(vza_1km[orbit], nan=0.0), 0, 1)**2
            else:
                fallback, _ = scaled_sds(aod_sds, start=(orbit, 0, 0), count=(1, nrows, ncols))
                footprint = np.isfinite(fallback[0])
                angle = np.ones_like(footprint, dtype=np.float32)
            edge = np.clip(distance_transform_edt(footprint) / 30.0, 0, 1)
            spatial_weights[orbit] = edge * edge * (3 - 2 * edge) * angle
        orbit_parts, daily_parts = [], []
        tile_id = path.name.split(".")[2]
        ulx, uly, lrx, lry = bounds
        dx, dy = (lrx - ulx) / ncols, (lry - uly) / nrows
        for site, (r0, r1, c0, c1) in crops:
            start, count = (0, r0, c0), (norbits, r1 - r0, c1 - c0)
            aod, declared_valid = scaled_sds(aod_sds, start=start, count=count)
            uncertainty, _ = scaled_sds(unc_sds, start=start, count=count)
            qa = qa_sds.get(start=start, count=count)
            qa_ok = strict_qa(qa)
            native_valid = qa_ok & declared_valid & np.isfinite(aod)
            # Legacy comparison intentionally preserves its historical absence
            # of an AOD valid_range check, unlike the native candidate.
            legacy_valid = qa_ok & np.isfinite(aod) & np.isfinite(uncertainty)
            weights = spatial_weights[:, r0:r1, c0:c1] * np.exp(-np.clip(np.nan_to_num(uncertainty, nan=1), 0, 1) / 0.1)
            weights = np.where(legacy_valid, weights, 0)
            rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            plon, plat = TO_GEO.transform(ulx + (cc + 0.5) * dx, uly + (rr + 0.5) * dy)
            distance = distances_km(plat, plon, site["lat"], site["lon"])
            gi, gj = grid_indices(plat, plon, settings.grid_degrees)
            identifiers = np.array([f"{tile_id}:{r}:{c}" for r, c in zip(rr.ravel(), cc.ravel())]).reshape(rr.shape)
            for orbit, (timestamp, platform, token) in enumerate(stamps):
                valid = native_valid[orbit]
                if valid.any():
                    pixels = pd.DataFrame({"pixel_id": identifiers[valid], "aod": aod[orbit][valid],
                                           "legacy_confidence": 1 - np.exp(-weights[orbit][valid]),
                                           "distance_km": distance[valid], "grid_i": gi[valid], "grid_j": gj[valid]})
                    orbit_parts.append({"site": site["name"], "time": timestamp, "platform": platform,
                                        "token": token, "path": str(path), "pixels": pixels})
            site_i, site_j = grid_indices(site["lat"], site["lon"], settings.grid_degrees)
            station_cell = (gi == site_i) & (gj == site_j)
            if station_cell.any():
                native_count = native_valid.sum(axis=0)
                equal_daily = np.divide(np.where(native_valid, aod, 0).sum(axis=0), native_count,
                                        out=np.full(native_count.shape, np.nan), where=native_count > 0)
                weight_sum = weights.sum(axis=0)
                weighted_daily = np.divide((np.where(legacy_valid, aod, 0) * weights).sum(axis=0), weight_sum,
                                           out=np.full(weight_sum.shape, np.nan), where=weight_sum > 0)
                daily_parts.append({"site": site["name"], "pixels": pd.DataFrame({
                    "pixel_id": identifiers[station_cell], "equal_aod": equal_daily[station_cell],
                    "legacy_aod": weighted_daily[station_cell], "confidence": (1 - np.exp(-weight_sum))[station_cell]}),
                    "contributing_tokens": [stamps[i][2] for i in range(norbits) if native_valid[i][station_cell].any()]})
        return orbit_parts, daily_parts, {"path": str(path), "size_bytes": path.stat().st_size,
                                          "used": True, "orbit_tokens": [x[2] for x in stamps], "station_crops": len(crops)}
    finally:
        hdf.end()


def process_day(day, observations, maiac_dir, settings, deadline, protocol):
    day_obs = observations[observations.datetime_utc.dt.strftime("%Y-%m-%d") == day]
    sites_frame = day_obs.groupby("AERONET_Site").agg(lat=("station_lat", "first"), lon=("station_lon", "first"))
    sites_frame = sites_frame[(sites_frame.lat >= 10) & (sites_frame.lat <= 50) & (sites_frame.lon >= -30) & (sites_frame.lon <= 70)]
    # Conservatively exclude the held-out rectangle plus its full latitude/
    # longitude envelope buffer, enlarged by the native neighbourhood radius.
    holdout = protocol["spatial_holdout"]
    buffer = holdout["buffer_km"] + settings.radius_km
    dlat = buffer / 110.0
    dlon = buffer / (110.0 * np.cos(np.deg2rad(max(abs(holdout["lat_min"]), abs(holdout["lat_max"])) + dlat)))
    held = sites_frame.lat.between(holdout["lat_min"] - dlat, holdout["lat_max"] + dlat) & sites_frame.lon.between(holdout["lon_min"] - dlon, holdout["lon_max"] + dlon)
    excluded_sites = sites_frame.index[held].tolist()
    sites_frame = sites_frame[~held]
    available_sites = len(sites_frame)
    if settings.max_sites and len(sites_frame):
        selection = np.unique(np.linspace(0, len(sites_frame) - 1, min(settings.max_sites, len(sites_frame))).astype(int))
        sites_frame = sites_frame.iloc[selection]
    sites = [{"name": name, "lat": row.lat, "lon": row.lon,
              "crop_bounds": station_crop_bounds(row.lat, row.lon, settings.radius_km, settings.grid_degrees)}
             for name, row in sites_frame.iterrows()]
    dt = pd.Timestamp(day)
    files = sorted((Path(maiac_dir) / str(dt.year)).glob(f"MCD19A2.A{dt.strftime('%Y%j')}.*.hdf"))
    if not files:
        raise FileNotFoundError(f"No raw MAIAC files for {day}")
    tile_ids = [p.name.split(".")[2] for p in files]
    if len(tile_ids) != len(set(tile_ids)):
        raise ValueError(f"Multiple raw files for a tile on {day}; select an input version explicitly")
    parts, daily_parts, provenance = [], [], []
    for index, path in enumerate(files):
        if time.monotonic() > deadline:
            raise TimeBudgetExceeded(f"Time budget reached on {day}; partial day discarded")
        orbit, daily, source = extract_tile(path, sites, settings, deadline)
        parts.extend(orbit)
        daily_parts.extend(daily)
        provenance.append(source)
        if (index + 1) % 10 == 0:
            print(f"{day}: inspected {index + 1}/{len(files)} tiles", flush=True)
    overpasses, daily_rows = [], []
    for site in sites:
        site_parts = [p for p in parts if p["site"] == site["name"]]
        site_obs = observations[observations.AERONET_Site == site["name"]]
        accepted_centers, accepted_native, valid_pass_tokens = [], [], set()
        for group in merged_orbit_groups(site_parts, settings.merge_minutes):
            timestamps = sorted({p["time"] for p in group})
            center = pd.Timestamp(int(np.median([x.value for x in timestamps])), tz="UTC")
            pixels = pd.concat([p["pixels"] for p in group], ignore_index=True)
            values = overpass_values(pixels, site["lat"], site["lon"], settings)
            ref = window_reference(site_obs, center, settings.window_minutes, settings.min_aeronet_observations)
            accepted = values["native_pixels"] >= settings.min_native_pixels and ref["aeronet_n"] >= settings.min_aeronet_observations
            if accepted:
                accepted_centers.append(center)
                accepted_native.append(values["native_aod550"])
                valid_pass_tokens.update(p["token"] for p in group)
            offset = (center - center.normalize() - pd.Timedelta(hours=12)).total_seconds() / 3600
            overpasses.append({"date": day, "AERONET_Site": site["name"], "station_lat": site["lat"], "station_lon": site["lon"],
                               "platform": group[0]["platform"], "overpass_utc": center.isoformat(),
                               "predictor_12utc_offset_hours": offset,
                               "offset_bin": "<1h" if abs(offset) < 1 else "1-3h" if abs(offset) <= 3 else ">3h",
                               "first_tile_timestamp_utc": timestamps[0].isoformat(), "last_tile_timestamp_utc": timestamps[-1].isoformat(),
                               "orbit_tokens": "|".join(sorted({p["token"] for p in group})),
                               "tile_count": len({p["path"] for p in group}), "accepted": accepted,
                               "rejection_reason": "" if accepted else "insufficient_native_pixels" if values["native_pixels"] < settings.min_native_pixels else "insufficient_aeronet_observations",
                               **ref, **values})
        contributions = [p for p in daily_parts if p["site"] == site["name"]]
        if not contributions:
            continue
        pix = pd.concat([p["pixels"] for p in contributions], ignore_index=True).drop_duplicates("pixel_id")
        valid = np.isfinite(pix.legacy_aod) & (pix.confidence > 0)
        union = np.zeros(len(site_obs), dtype=bool)
        for center in accepted_centers:
            union |= ((site_obs.datetime_utc - center).abs() <= pd.Timedelta(minutes=settings.window_minutes)).to_numpy()
        ref = site_obs[union]
        tokens = set().union(*(set(p["contributing_tokens"]) for p in contributions))
        daily_rows.append({"date": day, "AERONET_Site": site["name"], "station_lat": site["lat"], "station_lon": site["lon"],
                           "aeronet_n": len(ref), "aeronet_aod550": float(ref.aeronet_aod550.mean()) if len(ref) >= settings.min_aeronet_observations else np.nan,
                           "accepted_overpasses": len(accepted_centers), "daily_native_mean_of_accepted_overpasses": float(np.mean(accepted_native)) if accepted_native else np.nan,
                           "daily_equal_grid_aod550": float(pix.equal_aod.mean()),
                           "daily_legacy_grid_aod550": float(np.average(pix.loc[valid, "legacy_aod"], weights=pix.loc[valid, "confidence"])) if valid.any() else np.nan,
                           "daily_single_cell_pixels": int(pix.equal_aod.notna().sum()),
                           "daily_native_pixels_in_cell": len(pix),
                           "daily_observation_coverage_fraction": float(pix.equal_aod.notna().mean()),
                           "daily_contributing_orbit_tokens": "|".join(sorted(tokens)),
                           "daily_orbits_without_accepted_reference": len(tokens - valid_pass_tokens),
                           "reference_definition": "union of accepted nominal-overpass +/- window observations; each observation once",
                           "reference_not_weighted_like_daily_mosaic": True})
    return pd.DataFrame(overpasses), pd.DataFrame(daily_rows), {"date": day, "available_aeronet_sites": available_sites,
            "excluded_spatial_holdout_and_buffer_sites": excluded_sites, "selected_sites": [s["name"] for s in sites],
            "files": provenance, "overpass_rows": len(overpasses), "accepted_overpasses": sum(x["accepted"] for x in overpasses)}


def metrics(frame, columns, *, accepted_only=False):
    if accepted_only and "accepted" in frame:
        frame = frame[frame.accepted]
    rows = []
    groups = [("all", frame)]
    if "offset_bin" in frame:
        groups += [(b, frame[frame.offset_bin == b]) for b in ("<1h", "1-3h", ">3h")]
    for offset_bin, group in groups:
        for rule in ("per_model_finite", "common_finite"):
            common = np.isfinite(group[["aeronet_aod550", *columns]].to_numpy(dtype=float)).all(axis=1) if len(group) else np.zeros(0, dtype=bool)
            for col in columns:
                valid = common if rule == "common_finite" or not len(group) else np.isfinite(group.aeronet_aod550) & np.isfinite(group[col])
                subset = group[valid]
                error = subset[col] - subset.aeronet_aod550 if len(subset) else np.array([])
                rows.append({"offset_bin": offset_bin, "model": col, "sample_rule": rule, "n": len(subset),
                             "n_dates": subset.date.nunique() if len(subset) else 0, "n_sites": subset.AERONET_Site.nunique() if len(subset) else 0,
                             "rmse": float(np.sqrt(np.mean(error**2))) if len(subset) else np.nan,
                             "mae": float(np.mean(np.abs(error))) if len(subset) else np.nan, "bias": float(np.mean(error)) if len(subset) else np.nan})
    return pd.DataFrame(rows)


def run(dates, settings, output_dir=None, maiac_dir=None, aeronet_dir=None, protocol_path=None, overwrite=False):
    settings.validate()
    protocol_path = Path(protocol_path or PROJECT / "config/revision_protocol.json")
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    first, last = protocol["phase_years"]["development"]
    development_years = set(range(first, last + 1))
    dates = sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates})
    if not dates or not {int(d[:4]) for d in dates}.issubset(development_years):
        raise ValueError("Requested dates are outside the protocol development phase; no holdout raw arrays will be opened")
    out = Path(output_dir or PROJECT / "results/rebuild_2026_11_30/native_collocation").resolve()
    if not out.is_relative_to(PROJECT / "results"):
        raise ValueError("All outputs must stay within project/results")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Nonempty output directory {out}; choose a new path or --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    start, deadline = time.monotonic(), time.monotonic() + settings.max_seconds
    status = {"state": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "requested_dates": dates}
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    overpasses, daily, completed, failures = [], [], [], []
    aeronet_provenance = {}
    day = dates[0]
    try:
        observations, aeronet_provenance = load_aeronet(dates, aeronet_dir or RAW_ROOT / "AERONET_V3_L2", development_years)
        for day in dates:
            if time.monotonic() > deadline:
                raise TimeBudgetExceeded("Budget reached before starting next date")
            passes, days, info = process_day(day, observations, maiac_dir or RAW_ROOT / "MAIAC", settings, deadline, protocol)
            overpasses.append(passes)
            daily.append(days)
            completed.append(info)
            print(f"Completed {day}: {info['accepted_overpasses']}/{info['overpass_rows']} accepted overpasses", flush=True)
    except Exception as exc:
        # HDF4 backend errors are not OSError subclasses. Persist an incomplete
        # status and return nonzero for any failed day, without publishing it.
        failures.append({"date": day, "error_type": type(exc).__name__,
                         "error": str(exc), "partial_day_discarded": True})
    passes = pd.concat(overpasses, ignore_index=True) if overpasses else pd.DataFrame()
    days = pd.concat(daily, ignore_index=True) if daily else pd.DataFrame()
    passes.to_parquet(out / "native_overpass_collocations.parquet", index=False)
    days.to_parquet(out / "daily_grid_comparisons.parquet", index=False)
    metrics(passes, ["native_aod550", "single_cell_equal_aod550", "grid_neighbourhood_equal_aod550", "single_cell_legacy_weighted_aod550"], accepted_only=True).to_csv(out / "overpass_metrics.csv", index=False)
    metrics(days, ["daily_native_mean_of_accepted_overpasses", "daily_equal_grid_aod550", "daily_legacy_grid_aod550"]).to_csv(out / "daily_metrics.csv", index=False)
    manifest = {**status, "state": "complete" if not failures else "incomplete", "settings": asdict(settings),
                "protocol_path": str(protocol_path), "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
                "elapsed_seconds": time.monotonic() - start, "source_documentation": GUIDE,
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "aeronet": aeronet_provenance, "completed_dates": completed, "failures": failures,
                "accepted_overpasses": int(passes.accepted.sum()) if len(passes) else 0,
                "planned_radius_sensitivity_km": protocol["aeronet"]["sensitivity_radius_km"],
                "limitations": ["Development smoke sample; no general accuracy or model-selection claim.",
                                "Orbit_time_stamp is nominal tile/orbit UTC with minute precision, not exact per-pixel acquisition time.",
                                "Same-platform tile timestamps are merged only within the configured span; endpoints retained.",
                                "Daily mosaic and union-window AERONET reference have different temporal weighting; unmatched orbit counts retained.",
                                "Offset strata describe MAIAC collocation error versus noon displacement, not actual RF/CAMS/ERA5 timing-error attribution.",
                                "Native valid_range is enforced; legacy daily reproduction retains its historical finite-value rule.",
                                "Spatial held-out rectangle plus conservative envelope buffer and native radius are excluded from site selection.",
                                "No old production product, trained RF, CAMS, ERA5 or CHEM output is used."]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "status.json").write_text(json.dumps({"state": manifest["state"], "completed_dates": [i["date"] for i in completed],
                                               "failures": failures, "elapsed_seconds": manifest["elapsed_seconds"]}, indent=2) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dates", nargs="+", default=["2003-01-05", "2012-04-18"])
    for name in ("output_dir", "maiac_dir", "aeronet_dir", "protocol_path"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--overwrite", action="store_true")
    for name, field in Settings.__dataclass_fields__.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(field.default), default=field.default)
    args = vars(parser.parse_args(argv))
    settings = Settings(**{name: args.pop(name) for name in Settings.__dataclass_fields__})
    manifest = run(settings=settings, **args)
    print(json.dumps({"state": manifest["state"], "accepted_overpasses": manifest["accepted_overpasses"],
                      "elapsed_seconds": manifest["elapsed_seconds"], "failures": manifest["failures"]}, indent=2))
    return 0 if manifest["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
