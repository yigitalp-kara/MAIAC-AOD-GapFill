"""Make a reproducible acquisition queue; never read predictor values or targets."""
from __future__ import annotations

import calendar
import hashlib
import json
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CAMS = {
    "total_aerosol_optical_depth_469nm": 210213,
    "total_aerosol_optical_depth_550nm": 210207,
    "total_aerosol_optical_depth_865nm": 210215,
    "black_carbon_aerosol_optical_depth_550nm": 210211,
    "dust_aerosol_optical_depth_550nm": 210209,
    "organic_matter_aerosol_optical_depth_550nm": 210210,
    "sea_salt_aerosol_optical_depth_550nm": 210208,
    "sulphate_aerosol_optical_depth_550nm": 210212,
    "particulate_matter_1um": 210072,
    "particulate_matter_2.5um": 210073,
    "particulate_matter_10um": 210074,
}
ERA5 = {
    "10m_u_component_of_wind": 165,
    "10m_v_component_of_wind": 166,
    "2m_dewpoint_temperature": 168,
    "2m_temperature": 167,
    "mean_sea_level_pressure": 151,
    "instantaneous_10m_wind_gust": 228029,
    "mean_total_precipitation_rate": 235055,
    "instantaneous_surface_sensible_heat_flux": 231,
    "total_cloud_cover": 164,
    "volumetric_soil_water_layer_1": 39,
    "low_vegetation_cover": 27,
    "boundary_layer_dissipation": 145,
    "boundary_layer_height": 159,
    "friction_velocity": 228003,
}


def make_job(dataset, dates, phase, label):
    """All dates are within one calendar month; full archives are monthly files."""
    dates = sorted(set(dates))
    if not dates or len({d[:7] for d in dates}) != 1:
        raise ValueError("A job must contain dates in exactly one month")
    variables = CAMS if dataset == "cams" else ERA5
    hours = [f"{h:02d}:00" for h in range(0, 24, 3 if dataset == "cams" else 1)]
    request = {"variable": list(variables), "time": hours, "data_format": "grib"}
    if dataset == "cams":
        # Whole pilot days or continuous whole months, as documented by ADS.
        if (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days + 1 != len(dates):
            raise ValueError("CAMS dates must form a continuous range")
        request.update(date=[f"{dates[0]}/{dates[-1]}"], area=[51, -30.75, 9, 70.5])
        grid = {"gridType": "regular_ll", "Ni": 136, "Nj": 57,
                "latitudeOfFirstGridPointInDegrees": 51., "latitudeOfLastGridPointInDegrees": 9.,
                "longitudeOfFirstGridPointInDegrees": 329.25, "longitudeOfLastGridPointInDegrees": 70.5,
                "iDirectionIncrementInDegrees": .75, "jDirectionIncrementInDegrees": .75}
    else:
        request.update(product_type=["reanalysis"], year=[dates[0][:4]],
                       month=[dates[0][5:7]], day=[d[8:] for d in dates],
                       area=[50, -30, 10, 70], download_format="unarchived")
        grid = {"gridType": "regular_ll", "Ni": 401, "Nj": 161,
                "latitudeOfFirstGridPointInDegrees": 50., "latitudeOfLastGridPointInDegrees": 10.,
                "longitudeOfFirstGridPointInDegrees": 330., "longitudeOfLastGridPointInDegrees": 70.,
                "iDirectionIncrementInDegrees": .25, "jDirectionIncrementInDegrees": .25}
    return {"id": f"{dataset}_{phase}_{label}", "dataset": dataset, "phase": phase,
            "request": request, "expected_dates": dates, "expected_hours": hours,
            "expected_param_ids": list(variables.values()), "expected_grid": grid,
            "target_relative": f"{dataset}/{phase}/{label}.grib"}


def make_manifest(pilot_dates):
    if len(pilot_dates) != len(set(pilot_dates)):
        raise ValueError("Repeated pilot date")
    if any(not 2003 <= date.fromisoformat(d).year <= 2019 for d in pilot_dates):
        raise ValueError("Pilot may only use development/tuning dates")
    jobs = []
    for dataset in ("cams", "era5"):
        jobs.extend(make_job(dataset, [d], "pilot", d) for d in sorted(pilot_dates))
        for year in range(2003, 2026):
            for month in range(1, 13):
                days = [date(year, month, d).isoformat()
                        for d in range(1, calendar.monthrange(year, month)[1] + 1)]
                jobs.append(make_job(dataset, days, "archive", f"{year:04d}-{month:02d}"))
    return {
        "manifest_version": 1,
        "purpose": "Acquire all UTC predictors; no scientific fitting or final-test value access",
        "period": ["2003-01-01", "2025-12-31"],
        "priority": "29 development/tuning pilot dates first, then chronological complete months",
        "pilot_duplicate_policy": "Pilot days also occur in monthly archives; consumers select one source, never concatenate duplicates",
        "baseline_policy": "12 UTC is included so each new file is self-contained; old noon GRIB is not mixed into a new day",
        "output_root": str(PROJECT / "data/subdaily_predictors"),
        "calibration_and_final_policy": "Acquisition and GRIB header integrity only; no values opened for model selection",
        "timing_integration_status": "Not yet integrated into feature builder; current experiment remains labelled 12 UTC baseline",
        "temporal_semantics": {
            "instantaneous": "Interpolate raw components at nominal orbit times before nonlinear feature derivation",
            "mean_total_precipitation_rate": "Mean over the hour ending at valid_time; not an instantaneous point",
            "boundary_layer_dissipation": "Accumulated over the hour ending at valid_time, J m-2; preserve interval metadata",
            "orbit_selection": "Do not choose predictor times using QA-valid masked-target orbit weights",
            "outside_time_support": "Fail or acquire adjacent support; do not clamp or extrapolate",
        },
        "sources": [
            "https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4",
            "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        ],
        "jobs": jobs,
    }


def main():
    pilot_path = PROJECT / "results/rebuild_2026_11_30/pilot_dates.txt"
    dates = [d.strip() for d in pilot_path.read_text().splitlines() if d.strip()]
    result = make_manifest(dates)
    result["pilot_manifest_sha256"] = hashlib.sha256(pilot_path.read_bytes()).hexdigest()
    out = PROJECT / "config/subdaily_download_plan.json"
    encoded = json.dumps(result, indent=2) + "\n"
    if out.exists() and out.read_text() != encoded:
        raise FileExistsError("Existing acquisition plan differs; version it explicitly")
    out.write_text(encoded)
    print(json.dumps({"manifest": str(out), "jobs": len(result["jobs"]),
                      "sha256": hashlib.sha256(encoded.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
