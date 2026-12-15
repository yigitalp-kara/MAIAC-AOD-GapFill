"""Audit AERONET caches and collocate the actual production NetCDF field.

Run from the project directory with the phd_aod environment::

    python -m src.validation.product_audit --production-date-limit 20

This is an audit of the existing 11:00--13:00 UTC station-day reference. It
does NOT implement satellite-overpass matching, native 1 km collocation,
independent RF retraining, or prediction-interval calibration. The historical
50 km mask removes OI support at inference; it does not remove the station
neighbourhood from RF training. Historical gap_radius_km=0 excludes support
within 3 km and therefore is not an entirely unmasked production prediction.

The production reader requires cf_rf_oi_maiac_blending. It intentionally does
not alias historical aod550_final, aod_final, or cf_rf_oi to that field. Cached
final-product values and actual NetCDF values are retained in separate columns.
Only referenced station points are read, on 20 evenly spaced dates by default.
Use --production-date-limit 0 explicitly for every available reference date.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_VARIABLES = {
    "production_blend": "cf_rf_oi_maiac_blending",
    "production_rf_background": "cf_rf_oi",
    "production_raw_maiac": "raw_maiac",
    "production_raw_cams": "raw_cams",
    "production_c_oi": "c_oi",
}
REGIMES = (
    ("all", -np.inf, np.inf),
    ("AOD <= 0.2", -np.inf, 0.2),
    ("0.2 < AOD <= 0.5", 0.2, 0.5),
    ("0.5 < AOD <= 0.8", 0.5, 0.8),
    ("0.8 < AOD <= 1.0", 0.8, 1.0),
    ("1.0 < AOD <= 1.5", 1.0, 1.5),
    ("AOD > 1.5", 1.5, np.inf),
    ("AOD > 0.8", 0.8, np.inf),
)


def normalized_dates(values) -> pd.Series:
    return pd.to_datetime(values, errors="raise", utc=True).dt.strftime("%Y-%m-%d")


def nearest_indices(axis, points):
    """Return nearest centre indices and membership in the grid's cell extent.

    Midpoint ties select the first array element, as np.argmin does in the
    historical evaluator. Out-of-domain sites are never silently clamped.
    """
    axis = np.asarray(axis, dtype=float)
    points = np.asarray(points, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
        raise ValueError("Grid coordinate must contain at least two finite centres")
    delta = np.diff(axis)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Grid coordinate must be strictly monotonic")
    indices = np.array([np.argmin(np.abs(axis - p)) if np.isfinite(p) else 0
                        for p in points], dtype=np.int64)
    sorted_axis = np.sort(axis)
    lower = sorted_axis[0] - (sorted_axis[1] - sorted_axis[0]) / 2
    upper = sorted_axis[-1] + (sorted_axis[-1] - sorted_axis[-2]) / 2
    inside = np.isfinite(points) & (points >= lower) & (points <= upper)
    return indices, inside


def regression_metrics(reference, prediction):
    y = np.asarray(reference, dtype=float)
    p = np.asarray(prediction, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    result = {"n": int(valid.sum()), "n_nonfinite": int((~valid).sum()),
              "rmse": None, "mae": None, "bias": None, "pearson_r": None,
              "r2": None, "mean_reference": None}
    if not len(y):
        return result
    error = p - y
    result.update(rmse=float(np.sqrt(np.mean(error**2))),
                  mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)),
                  mean_reference=float(y.mean()))
    variance_sum = np.sum((y - y.mean())**2)
    if len(y) > 1 and variance_sum > 0:
        result["r2"] = float(1 - np.sum(error**2) / variance_sum)
        if np.ptp(p) > 0:
            result["pearson_r"] = float(np.corrcoef(y, p)[0, 1])
    return result


def metric_table(frame, prediction_columns, *, stage, common_sample=False):
    """Include explicit zero-N rows; never interpret missing cohorts as success."""
    rows = []
    if "gap_radius_km" in frame:
        gap_groups = list(frame.groupby("gap_radius_km", dropna=False))
    else:
        gap_groups = [("not_applicable", frame)]
    for gap, gap_frame in gap_groups:
        for cohort in ("all", "modelling_days", "non_modelling_days"):
            part = gap_frame
            if cohort != "all":
                part = part[part["is_modelling_day"] == (cohort == "modelling_days")]
            for regime, lower, upper in REGIMES:
                target = pd.to_numeric(part["aeronet_aod550"], errors="coerce")
                group = part[(target > lower) & (target <= upper)]
                input_n = len(group)
                if common_sample:
                    cols = ["aeronet_aod550", *prediction_columns]
                    group = group[np.isfinite(group[cols].to_numpy(dtype=float)).all(axis=1)]
                for column in prediction_columns:
                    stats = regression_metrics(group["aeronet_aod550"], group[column])
                    rows.append({"stage": stage, "gap_radius_km": gap,
                                 "cohort": cohort, "regime": regime,
                                 "model_column": column,
                                 "sample_rule": "common_finite" if common_sample else "per_model_finite",
                                 "input_regime_n": input_n,
                                 "common_excluded_n": input_n - len(group),
                                 "n_dates": int(group.loc[np.isfinite(group[column]) &
                                                            np.isfinite(group.aeronet_aod550), "date"].nunique()),
                                 **stats})
    return pd.DataFrame(rows)


def file_identity(path, *, digest=True):
    path = Path(path)
    stat = path.stat()
    result = {"path": str(path.resolve()), "size_bytes": stat.st_size,
              "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}
    if digest:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        result["sha256"] = h.hexdigest()
    return result


def bundle_identity(path):
    import joblib
    bundle = joblib.load(path)
    return {**file_identity(path), "parameters": bundle["model"].get_params(),
            "feature_names": list(bundle.get("features", [])),
            "metadata": bundle.get("metadata"),
            "hyperparameters": bundle.get("hyperparameters"),
            "provenance_limit": "Current local bundle; NetCDF metadata does not store a bundle hash."}


def audit_training_pool(training_dir, reference):
    """Match nearest station-grid-cell/date against the full dropna training pool.

    This establishes pool membership, not per-tree bootstrap selection or exact
    equality of predictor vectors evaluated at a station and at a grid centre.
    """
    reference = reference.copy()
    reference["date"] = normalized_dates(reference["date"])
    reference["training_pool_cell_present"] = False
    lat_bins = np.arange(10.0, 50.05, 0.05)
    lon_bins = np.arange(-30.0, 70.05, 0.05)
    lat_axis = (lat_bins[:-1] + lat_bins[1:]) / 2
    lon_axis = (lon_bins[:-1] + lon_bins[1:]) / 2
    li, lat_valid = nearest_indices(lat_axis, reference.station_lat)
    lj, lon_valid = nearest_indices(lon_axis, reference.station_lon)
    ref_dates = pd.to_datetime(reference.date)
    ref_keys = ref_dates.dt.dayofyear.to_numpy(dtype=np.int64) * 1600000 + li * 2000 + lj
    files = sorted(Path(training_dir).glob("dataset_V2_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No V2 training files in {training_dir}")
    all_dates, source_rows, clean_rows, details = set(), 0, 0, []
    for path in files:
        pool = pd.read_parquet(path)
        source_rows += len(pool)
        pool = pool.dropna()  # Match train_all_final and train_final_cf_rf_oi.
        clean_rows += len(pool)
        years = pool.year.astype(int)
        dates = pd.to_datetime(years.astype(str), format="%Y") + pd.to_timedelta(pool.doy - 1, unit="D")
        all_dates.update(dates.dt.strftime("%Y-%m-%d"))
        # Existing V2 grid centres are float32. Rounding reverses that storage
        # conversion; station centres above use the evaluator's nearest rule.
        p_lat = np.rint((pool.lat.to_numpy(dtype=float) - lat_axis[0]) / 0.05).astype(np.int64)
        p_lon = np.rint((pool.lon.to_numpy(dtype=float) - lon_axis[0]) / 0.05).astype(np.int64)
        if not ((p_lat >= 0) & (p_lat < 800) & (p_lon >= 0) & (p_lon < 2000)).all():
            raise ValueError(f"Training pool contains out-of-domain cells: {path}")
        pool_keys = pool.doy.to_numpy(dtype=np.int64) * 1600000 + p_lat * 2000 + p_lon
        for year in years.unique():
            use = (ref_dates.dt.year.to_numpy() == year) & lat_valid & lon_valid
            membership = np.isin(ref_keys[use], pool_keys[years.to_numpy() == year])
            reference.loc[use, "training_pool_cell_present"] |= membership
        details.append({**file_identity(path, digest=False), "rows_after_dropna": len(pool)})
    reference["is_modelling_day"] = reference.date.isin(all_dates)
    return reference, {"source_rows": source_rows, "rows_after_dropna": clean_rows,
                       "modelling_dates": sorted(all_dates), "training_files": details,
                       "membership_definition": "Nearest 0.05 degree station cell and date in full V2 pool after dropna; not bootstrap selection."}


def select_dates(dates, limit):
    dates = sorted(set(dates))
    if limit < 0:
        raise ValueError("Date limit must be nonnegative")
    if limit == 0 or len(dates) <= limit:
        return dates
    return [dates[i] for i in np.unique(np.linspace(0, len(dates) - 1, limit).astype(int))]


def read_production_points(path, reference):
    """Read paired point indices, never the netCDF4 outer-product index array."""
    from netCDF4 import Dataset
    result = reference.copy()
    with Dataset(path) as dataset:
        missing = set(PRODUCTION_VARIABLES.values()) - set(dataset.variables)
        if missing:
            raise ValueError(f"Production schema missing {sorted(missing)}; legacy aliases are not accepted")
        wanted_dates = set(normalized_dates(result.date))
        if len(wanted_dates) != 1 or dataset.getncattr("date") not in wanted_dates:
            raise ValueError("NetCDF date attribute differs from reference date")
        lat = np.asarray(dataset["lat"][:], dtype=float)
        lon = np.asarray(dataset["lon"][:], dtype=float)
        ilat, lat_ok = nearest_indices(lat, result.station_lat)
        ilon, lon_ok = nearest_indices(lon, result.station_lon)
        inside = lat_ok & lon_ok
        result["production_in_grid"] = inside
        result["production_grid_lat"] = np.where(inside, lat[ilat], np.nan)
        result["production_grid_lon"] = np.where(inside, lon[ilon], np.nan)
        for output, source in PRODUCTION_VARIABLES.items():
            variable = dataset[source]
            if set(variable.dimensions) not in ({"time", "lat", "lon"}, {"lat", "lon"}):
                raise ValueError(f"Unsupported dimensions for {source}: {variable.dimensions}")
            if "time" in variable.dimensions and len(dataset.dimensions["time"]) != 1:
                raise ValueError("Expected one production time per daily file")
            values, point_cache = np.full(len(result), np.nan), {}
            for index in np.flatnonzero(inside):
                key = (int(ilat[index]), int(ilon[index]))
                if key not in point_cache:
                    positions = {"time": 0, "lat": key[0], "lon": key[1]}
                    value = variable[tuple(positions[d] for d in variable.dimensions)]
                    point_cache[key] = np.nan if np.ma.is_masked(value) else float(value)
                values[index] = point_cache[key]
            result[output] = values
        identity = {**file_identity(path, digest=False),
                    "attributes": {name: dataset.getncattr(name) for name in dataset.ncattrs()},
                    "rows": len(result), "outside_grid": int((~inside).sum())}
    result["production_file"] = str(Path(path).resolve())
    result["production_variable"] = PRODUCTION_VARIABLES["production_blend"]
    return result, identity


def production_collocations(production_dir, reference, date_limit=20):
    selected = select_dates(reference.date, date_limit)
    frames, identities, failures = [], [], []
    for day in selected:
        path = Path(production_dir) / f"AOD_CF_RF_OI_{day}.nc"
        try:
            frame, identity = read_production_points(path, reference[reference.date == day])
            frames.append(frame)
            identities.append(identity)
        except (OSError, ValueError, AttributeError, KeyError) as exc:
            failures.append({"date": day, "path": str(path), "error": str(exc)})
    return (pd.concat(frames, ignore_index=True) if frames else reference.iloc[0:0].copy(),
            {"selected_dates": selected, "selected_date_count": len(selected),
             "available_reference_date_count": int(reference.date.nunique()),
             "successful_date_count": len(frames), "failures": failures,
             "files": identities, "scope": "all reference dates" if date_limit == 0 else "bounded smoke audit"})


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def run_audit(project_root=PROJECT_ROOT, output_dir=None, production_date_limit=20,
              skip_production=False, overwrite=False):
    root = Path(project_root).resolve()
    out = Path(output_dir or root / "results/revision_2026_11_30/product_audit").resolve()
    if not out.is_relative_to(root):
        raise ValueError("Audit outputs must remain inside the project directory")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Output is nonempty: {out}; choose a new directory or --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    cache_path = root / "results/aeronet_validation_all_models.parquet"
    reference_path = root / "results/final_product_aeronet_collocations.parquet"
    cache, reference = pd.read_parquet(cache_path), pd.read_parquet(reference_path)
    cache["date"] = normalized_dates(cache.date)
    reference["date"] = normalized_dates(reference.date)
    if reference.duplicated(["date", "AERONET_Site"]).any():
        raise ValueError("Station-day reference must contain unique date/site rows")
    reference, training = audit_training_pool(root / "training_datasets/V2", reference)
    cache["is_modelling_day"] = cache.date.isin(training["modelling_dates"])
    prediction_cols = ["cams_aod550", *[x for x in cache.columns if x.startswith("pred_")]]
    metric_table(cache, prediction_cols, stage="historical_inference_masks", common_sample=True).to_csv(
        out / "cache_model_metrics_common.csv", index=False)
    metric_table(cache, ["maiac_raw", *prediction_cols], stage="historical_inference_masks").to_csv(
        out / "cache_model_metrics_per_model.csv", index=False)
    metric_table(reference, ["maiac_aod550", "cams_aod550", "aod550_cf_background",
                            "aod550_cf_rf_oi", "aod550_final"], stage="historical_product_cache",
                 common_sample=True).to_csv(out / "legacy_cache_metrics_common.csv", index=False)
    reference.to_parquet(out / "reference_training_membership.parquet", index=False)
    cache0 = cache[cache.gap_radius_km == 0]
    if cache0.duplicated(["date", "AERONET_Site"]).any():
        raise ValueError("Historical gap=0 cache contains duplicate station days")
    joined = reference.merge(cache0[["date", "AERONET_Site", "pred_S1", "pred_S1_OIOnly"]],
                             on=["date", "AERONET_Site"], validate="one_to_one")
    observed = reference.maiac_aod550.notna()
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_definition": "AERONET station-day means from existing 11:00--13:00 UTC cache; not platform-overpass collocations",
        "source_identities": [file_identity(cache_path), file_identity(reference_path), file_identity(__file__)],
        "historical_gap_zero_oi_exclusion_km": 3,
        "historical_50km_rf_independence": False,
        "historical_mask_scope": "Inference-time OI support mask only; RF was not refitted after excluding station neighbourhoods",
        "training": training,
        "cache": {"rows": len(cache), "unique_dates": int(cache.date.nunique()),
                  "non_modelling_rows": int((~cache.is_modelling_day).sum()),
                  "gap_radius_counts": cache.gap_radius_km.value_counts().to_dict()},
        "reference": {"rows": len(reference), "unique_dates": int(reference.date.nunique()),
                      "non_modelling_rows": int((~reference.is_modelling_day).sum()),
                      "observed_maiac_rows": int(observed.sum()),
                      "training_cell_overlap_observed": int(reference.loc[observed, "training_pool_cell_present"].sum()),
                      "training_cell_overlap_all": int(reference.training_pool_cell_present.sum()),
                      "legacy_final_equals_raw_on_observed": bool(np.array_equal(reference.loc[observed, "aod550_final"], reference.loc[observed, "maiac_aod550"])),
                      "cache0_joined_rows": len(joined),
                      "cache0_rf_background_exact_match": bool(np.array_equal(joined.aod550_cf_background, joined.pred_S1, equal_nan=True)),
                      "cache0_blend_exact_match": bool(np.array_equal(joined.aod550_cf_rf_oi, joined.pred_S1_OIOnly, equal_nan=True))},
        "bundles": {
            "historical_evaluation": bundle_identity(root / "models_out/S1_CoordinateFree_Bundle_v1.0.joblib"),
            "current_production_configuration": bundle_identity(root / "models/S1_OIOnly_CoordinateFree_RF_OI_Bundle_v1.0.joblib")},
        "unresolved": ["Satellite-overpass time matching is not implemented by this audit.",
                       "Native 1 km MAIAC neighbourhood collocation is not implemented.",
                       "Current reference cache has no non-modelling days; independent reference construction is required.",
                       "Current NetCDF attributes do not establish the exact bundle hash used for every file.",
                       "This audit does not calibrate per-pixel prediction intervals or establish temporal homogeneity."]}
    if not skip_production:
        actual, manifest = production_collocations(root / "results/production_2003_2025", reference, production_date_limit)
        summary["production"] = manifest
        if len(actual):
            actual.to_parquet(out / "production_station_collocations.parquet", index=False)
            actual_cols = ["production_blend", "production_rf_background", "production_raw_cams"]
            metric_table(actual, actual_cols, stage="actual_netcdf_station_points", common_sample=True).to_csv(
                out / "production_metrics_common.csv", index=False)
            metric_table(actual, ["production_raw_maiac", *actual_cols, "aod550_cf_rf_oi"],
                         stage="actual_netcdf_vs_legacy_cache", common_sample=True).to_csv(
                out / "production_observed_common_metrics.csv", index=False)
            metric_table(actual, ["production_raw_maiac", *actual_cols], stage="actual_netcdf_station_points").to_csv(
                out / "production_metrics_per_model.csv", index=False)
    else:
        summary["production"] = {"scope": "not run"}
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=_json_default, allow_nan=False) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--production-date-limit", type=int, default=20,
                        help="Evenly spaced reference dates; 0 means all reference dates (default: 20)")
    parser.add_argument("--skip-production", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Replace named audit outputs only; never modifies input products")
    args = parser.parse_args(argv)
    if args.production_date_limit < 0:
        parser.error("--production-date-limit must be >= 0")
    summary = run_audit(**vars(args))
    print(json.dumps({"cache": summary["cache"], "reference": summary["reference"],
                      "production_dates": summary["production"].get("successful_date_count", 0),
                      "production_failures": summary["production"].get("failures", [])}, indent=2))
    if summary["production"].get("failures"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
