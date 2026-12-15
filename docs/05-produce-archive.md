# 05. Produce daily NetCDF files

## Run one day

Install the [study environment](../README.md#set-up-and-test), then install the Copernicus acquisition clients and configure your [own credentials](01-prepare-inputs.md#configure-personal-data-access).

```sh
conda activate aod-rf-sf
python -m pip install -r environment/requirements-subdaily.lock.txt
python scripts/run_selected_day.py --date 2022-03-18 --plot
```

The runner:

1. Retrieves and checksums the [selected RF model and calibration table](https://github.com/yigitalp-kara/MAIAC-AOD-GapFill/releases/tag/rf-sf-model-v1).
2. Finds and caches the latest MAIAC Collection 6.1 source for the registered tiles covering 10–50° N and 30° W–70° E. It derives nominal UTC acquisitions from the same tile processing as the study archive.
3. Requests regional CAMS EAC4 and ERA5 GRIB files in grouped date requests. The hours include the interpolation brackets for the nominal passes and the daylight reference-clock support. It validates the grid, fields and time coordinates before reuse.
4. Runs the registered RF–SF production functions and writes `outputs/YYYY-MM-DD/aod550.nc` and `manifest.json`. With `--plot`, it also writes the MAIAC, CAMS, RF–SF and platform comparison PNG. The map uses [Natural Earth](https://www.naturalearthdata.com/) boundary data.

Use `--archive /path/to/full_domain_rf_extension_v3` to reuse an existing daily NetCDF directly if it is available. The default cache is `data/selected_day_cache/`. Repeating a date reuses verified input files and the finished product. CDS and ADS queue time depends on the providers. If the archive lacks required MAIAC tiles on a day, the output records the source-incomplete status and uses RF daylight-reference estimates for the unavailable primary fields.

For an offline replay, supply `--model-dir` with the two release assets, `--maiac-dir` with the native HDF tiles and `--cams-dir` plus `--era5-dir` with one validated GRIB per required UTC date named `YYYY-MM-DD.grib`. Use a new output directory to reconstruct a date that already has an output.

The 18 March 2022 reconstruction matched the archive exactly across all 34 NetCDF variables, including the 1.6 million daily grid cells and 33 nominal orbit records. Both a fresh Earthdata, ADS and CDS download and an offline replay with original inputs produced the same variable values.

## Rebuild the full study archive

The [orbit production runner](../scripts/run_full_production_orbits.py) uses the selected RF–SF specification, registered training inputs and verified calibration tables to reconstruct the nominal overpass fragments. Retained MAIAC retrievals enter the daily composite with geometry weights. The [full-domain RF runner](../scripts/run_full_domain_extension_rf_exact.py) writes the complete AOD grid into the same daily NetCDF as the orbit data and auxiliary fields.

```sh
python scripts/run_full_production_orbits.py \
  --out-dir results/rebuild_2026_12_09/full_production_orbits_v2 --workers 4

python scripts/run_full_domain_extension_rf_exact.py \
  --source results/rebuild_2026_12_09/full_production_orbits_v2 \
  --out-dir results/rebuild_2026_12_09/full_domain_rf_extension_v3 --workers 4

python scripts/summarize_full_domain_rf_extension.py \
  --source results/rebuild_2026_12_09/full_domain_rf_extension_v3 \
  --out-dir results/rebuild_2026_12_09/full_domain_rf_diagnostics_v3
```

## Main fields

| Field | Interpretation |
| --- | --- |
| `aod550_full_domain` | Daily AOD across the full 0.05° study grid |
| `aod550` | Daily geometry-supported MAIAC/RF–SF composite |
| `maiac_observed_only` | Daily composite from retained MAIAC retrievals |
| `aod550_cams_unblended`, `aod550_cams_full_domain` | CAMS references on the corresponding geometries |
| `orbit_aod550`, `orbit_nominal_time`, `orbit_platform` | Per-token AOD, nominal UTC time and Terra/Aqua identity |
| `full_domain_source` | Source flag for the preserved primary field and RF reference estimates |
| `full_domain_reference_utc_hour` | Platform- and longitude-dependent daylight reference time for RF estimates where nominal geometry is unavailable |

Where the primary composite is unavailable, the selected residual RF evaluates the cell at the daylight reference clocks and the Terra/Aqua estimates are averaged. Those clock values describe the reconstruction inputs. The per-orbit records describe nominal MAIAC overpasses where geometric information is present. Keep these time fields and the source flags when subsetting the archive.

Use [the UTC audit](../scripts/audit_production_utc_alignment.py) to verify the timing fields and [the homogeneity runner](../scripts/run_production_homogeneity.py) for long-record comparison with AERONET. Keep intermediate and release directories separate so the provenance checks can be rerun.
