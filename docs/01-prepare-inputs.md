# 01. Prepare observations and predictors

Collect MCD19A2 Collection 6.1 HDF tiles covering the study domain, the CAMS EAC4 and ERA5 single-level GRIB files, and AERONET Version 3 Level 2.0 measurements for 2003–2025. The native AERONET readers expect one Parquet file per year, named `AERONET_V3_L2_AOD_YYYY.parquet`. Use the column contract `RAW_COLUMNS` in [the AERONET loader](../src/revision/aeronet_tuning_cohort.py). The default location is `data/AERONET_V3_L2/`. To use a different location, update `aeronet_root` in the [calendar](../config/full_record_design_v1.json) and [tuning cohort](../config/aeronet_tuning_cohort_v1.json) configs and set `AOD_AERONET_ROOT` for the calibration, test and production runners.

## Configure personal data access

Set up the data services locally under the account that will run the downloads.

| Data source | Credential setup |
| --- | --- |
| MODIS MAIAC | Sign in with your own NASA Earthdata Login through the download client. The inventory scripts read the resulting HDF tiles from disk. [Earthdata authentication](https://earthaccess.readthedocs.io/en/stable/user/howto/authenticate/) |
| CAMS EAC4 | Save your ADS API token in `~/.adsapirc` for the study downloader. Use the configuration shown by ADS and keep this ADS file separate from the ERA5 configuration. [ADS API setup](https://ads.atmosphere.copernicus.eu/how-to-api) |
| ERA5 | Save your CDS API token in `~/.cdsapirc`. [CDS API setup](https://cds.climate.copernicus.eu/how-to-api) |

Accept the CAMS EAC4 and ERA5 dataset terms under your own account before submitting requests. Keep credentials in the local user configuration outside the repository. The predictor downloader uses the configured credential for the relevant service and reports request states with sanitized messages. Existing NetCDF examples can be plotted directly from the local archive.

## Inventory native tiles

```sh
python scripts/inventory_raw_calendar.py --maiac-dir /path/to/MAIAC
python scripts/inventory_orbit_times.py --original-root /path/to/MAIAC \
  --recovery-root /path/to/recovered/MAIAC --workers 4
```

The filename inventory checks expected dates and tiles. The orbit inventory reads HDF metadata, records the nominal Terra/Aqua tokens, and tracks the source path and file identity. The recovery directory is an optional second archive of source tiles. Preserve the inventory output under `results/rebuild_2026_11_30/time_alignment/full_orbit_audit_v1/` for the registered calendar design.

## Register and index the predictor files

The [hour-grouped acquisition plan](../config/subdaily_download_plan_by_utc_v1.json) records the exact bounding boxes, UTC hours, parameters, date windows and filenames. It includes the 12 UTC ERA5 source reused in the study; its recorded fingerprint describes that specific input. The plan's `output_root` defaults to `data/subdaily_predictors`. The [download runner](../scripts/download_subdaily_predictors.py) takes an explicit plan, dataset and output root and validates the GRIB structure.

To request new downloads, install the acquisition clients separately with `python -m pip install -r environment/requirements-subdaily.lock.txt`.
The indexing stage also requires a locally generated completion manifest. Its contract is in [`load_sources`](../src/revision/subdaily.py). It links the acquisition-plan SHA-256 to the validated file path, size, modification time, digest and message count for each job. Existing indices are tied to their source file identities, so an index must be rebuilt when its inputs move.

```sh
python scripts/index_subdaily_predictors.py \
  --manifest config/subdaily_download_plan_by_utc_v1.json \
  --completion results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json \
  --out-dir data/subdaily_predictors/header_index_v1 --workers 4
```

The [development timing experiment](../src/revision/time_alignment_experiment.py) evaluates the overpass-based features on registered development dates. [The orbit grid builder](../src/revision/orbit_grid_builder.py) associates nominal geometry and quality-controlled retrievals, interpolates instantaneous predictors from their valid times, and preserves interval semantics for accumulated or hourly variables. Derived predictors are computed after alignment. The nominal pass comes from source geometry independently of the AOD retrieval mask.
