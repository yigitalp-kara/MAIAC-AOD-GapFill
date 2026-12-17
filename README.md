# Daily MAIAC AOD reconstruction with RF and spatial fusion

This repository contains the experiment and production code for daily 550 nm aerosol optical depth (AOD) reconstruction on a 0.05° grid from 10° to 50° N and 30° W to 70° E. The analysis uses 2003–2025 MODIS Terra/Aqua MAIAC retrievals, CAMS EAC4 and ERA5 predictors aligned to nominal overpass times, and AERONET Version 3 Level 2.0 observations for ground comparison.

This research was supported by the Scientific Research Projects Department of Istanbul Technical University (BAP) under Project No. MDK-2026-49382. This research was also supported by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under the 1002-A Rapid Support Program (Project No. 126Y517).

## Study scale

- **420,034 MAIAC granules** and **26.18 billion gridded overpass records** processed across 23 years of Terra and Aqua observations. [Data preparation](docs/01-prepare-inputs.md)
- **222.47 million candidate training rows** prepared during model development. The released residual RF was fitted on **5,222,400 rows** spanning 5,100 days. [Benchmark design](docs/02-build-benchmark.md)
- **284 random-forest fits and 900 spatial configurations** evaluated across sampling strategies, geographic holdouts and fusion settings. [Model experiments](docs/03-compare-models.md)
- **8,401 daily grids at 0.05°**, each with 1.6 million cells, for a total of **13.44 billion grid-cell days** in the full-domain product. [Daily archive](docs/05-produce-archive.md)

[Workflow](#workflow) · [Türkçe çalışma akışı](README.tr.md)

## Main benchmark results

On the independent **2022–2025** transferred-mask MAIAC benchmark, RF–SF achieved the lowest RMSE among six prespecified configurations. Its RMSE was **32.5% lower than CAMS EAC4** and **20.5% lower than the same residual forest alone**. [Independent validation design](docs/04-calibrate-and-test.md)

| Evaluation cohort | RF–SF | CAMS reference |
| --- | ---: | ---: |
| Withheld MAIAC retrievals under transferred real-gap masks | **0.1077** | 0.1594 |
| Withheld MAIAC retrievals more than 100 km from retained support | **0.1156** | 0.1305 |
| AERONET measurements at genuine MAIAC gaps | 0.1014 | **0.0961** |
| Daily AERONET comparisons when the product includes a gap | 0.0977 | **0.0833** |

The MAIAC benchmark uses withheld satellite retrievals as the reference. The AERONET comparison uses independent ground measurements. Beyond 100 km, the result comes from the residual forest because the local fusion weight reaches zero at 25 km. The daily CAMS reference retains valid MAIAC retrievals and uses CAMS to fill the gaps. [Low- and high-AOD results](#adapting-the-workflow-to-another-region)

## Run one day

Set up your personal Earthdata, ADS and CDS access and install the study environment once. Then select a date:

```sh
python scripts/run_selected_day.py --date 2022-03-18 --plot
```

The command retrieves the selected day's inputs for the study domain, applies the released RF–SF model and writes the daily NetCDF, a provenance manifest and the optional four-panel map. [Setup, output and archive reuse](docs/05-produce-archive.md#run-one-day).

Try the precomputed 18 March 2022 example in a NetCDF reader to explore the AOD fields and the Terra/Aqua overpass records. [Download the example NetCDF (42.6 MB)](https://github.com/yigitalp-kara/MAIAC-AOD-GapFill/releases/download/sample-2022-03-18/day_2022-03-18.nc).

## Why fill MAIAC gaps?

Clouds and retrieval quality screening leave holes in daily satellite AOD maps. Gaps can obscure part of an aerosol plume or interrupt its progression across successive maps. RF–SF combines accepted MAIAC retrievals with estimated AOD in the gaps, using CAMS EAC4, ERA5 and nearby retained retrievals where available. The resulting daily grids help track aerosol patterns across the study area.

## Adapting the workflow to another region

**RF–SF can be adapted to regions such as Brazil.** Define the local grid and MAIAC tiles, align CAMS and ERA5 to the local overpasses, and fit the residual forest on regional MAIAC observations. Evaluate the resulting model on held-out years and locations and against local AERONET measurements. The released model and one-day command use the original study domain, and the forest uses latitude and longitude as predictors.

In the 2022–2025 study test, performance varied with the AOD regime and the reference. The table compares RMSE on matched samples.

| Evaluation cohort | RF–SF | CAMS EAC4 |
| --- | ---: | ---: |
| Genuine satellite gaps, AERONET AOD ≤ 0.2 | 0.0618 | 0.0689 |
| Genuine satellite gaps, AERONET AOD > 0.8 (134 matches) | 0.7105 | 0.6533 |
| Withheld MAIAC retrievals in transferred masks, AOD > 0.8 | 0.8022 | 1.0143 |

At AERONET AOD ≤ 0.2, mean signed bias was +0.0313 for RF–SF and +0.0148 for CAMS. For regional use, check bias and RMSE separately across low AOD, high AOD and locally important events. [Regional adaptation steps, holdout results and references](docs/07-adapt-to-new-regions.md).

## Three daily examples

Each figure compares the available **MAIAC observations**, the **CAMS EAC4 reference** and the **full-domain RF–SF reconstruction** on the same AOD scale. The fourth panel shows nominal MODIS overpass coverage. **Orange** marks Terra, **purple** marks Aqua and **rose** marks cells covered by both platforms. The UTC ranges summarize the nominal overpass times recorded for each platform that day.

![17 May 2007. MAIAC, CAMS, reconstructed AOD and Terra and Aqua coverage.](docs/images/aod-2007-05-17.png)

![18 March 2022. MAIAC, CAMS, reconstructed AOD and Terra and Aqua coverage.](docs/images/aod-2022-03-18.png)

![23 April 2024. MAIAC, CAMS, reconstructed AOD and Terra and Aqua coverage.](docs/images/aod-2024-04-23.png)

[Recreate these maps from the daily NetCDF files](docs/06-recreate-figures.md#daily-maps-on-the-readme).

## Workflow

| Step | Purpose | Output |
| --- | --- | --- |
| [01. Prepare inputs](docs/01-prepare-inputs.md) | Inventory MAIAC, index CAMS and ERA5, and align predictor times | Orbit metadata, GRIB indices and development features |
| [02. Build the benchmark](docs/02-build-benchmark.md) | Assign dates and geographic holdouts, build development samples, and transfer real gaps | Audited phase calendars, masks, target samples and retained-support distances |
| [03. Compare models](docs/03-compare-models.md) | Fit RF variants, evaluate spatial fusion and measure candidate cost | RF fit registry, spatial recipe scores, paired comparisons and the selected model specification |
| [04. Calibrate and test](docs/04-calibrate-and-test.md) | Calibrate intervals and evaluate six prespecified models on held-out dates | Satellite and AERONET error tables, interval diagnostics and event results |
| [05. Produce the daily archive](docs/05-produce-archive.md) | Apply the selected RF and fusion settings and write the daily grids | NetCDF files with orbit layers, full-domain AOD and source flags |
| [06. Recreate the figures](docs/06-recreate-figures.md) | Analyse outputs and recreate the experiment atlas | Taylor diagrams, candidate rankings, feature importance, maps and robustness figures |

The temporal split is development (2003–2016), tuning (2017–2019), calibration (2020–2021) and independent test (2022–2025). Boundary dates are reserved where needed for donor-window isolation. Geographic and station holdouts are tracked separately from the temporal split.

## Set up and test

Run commands from the repository root. The study used Python 3.10 on Linux. The [recorded Conda environment](environment/environment-observed.yml) and [Linux package list](environment/conda-linux-64-explicit.txt) preserve the study's dependency versions.

```sh
conda env create -n aod-rf-sf -f environment/environment-observed.yml
conda activate aod-rf-sf
python -m unittest discover -s tests -p 'test_*.py'
```

The unit tests use synthetic fixtures. Integration checks that require generated study plans are skipped when the plans are absent. The research stages require the external archives and generated upstream manifests documented below. Several runners check input identities, code hashes and completion audits. Use a fresh run directory for changed inputs and regenerate the corresponding manifests in stage order.

| Directory | Contents |
| --- | --- |
| [scripts/](scripts/) | Workflow entry points, independent checks and scientific plots |
| [src/revision/](src/revision/) | Timing, gridding, masks, model fits, fusion, calibration and scoring |
| [config/](config/) | Experiment design, predictor definitions, seeds and archive layout |
| [tests/](tests/) | Unit checks and study integration-check entry points |
| [environment/](environment/) | Dependency records for the research environment |

This code repository includes the study configurations. Input archives, benchmark bitmaps, fitted models, daily NetCDF files and generated figure tables are external dependencies. The workflow pages identify the expected input and output paths. A full multi-year rerun requires registering the data on the machine that will execute it.

## Data attribution

- MODIS Terra/Aqua MAIAC MCD19A2 Collection 6.1, NASA LP DAAC. [Product record and citation](https://doi.org/10.5067/MODIS/MCD19A2.061)
- CAMS global reanalysis EAC4, Copernicus Atmosphere Monitoring Service. [Dataset and citation](https://doi.org/10.24381/d58bbf47)
- ERA5 hourly data on single levels, Copernicus Climate Change Service. [Dataset and citation](https://doi.org/10.24381/cds.adbb2d47)
- AERONET Version 3 Level 2.0, NASA and the participating station teams. [Data usage and acknowledgements](https://aeronet.gsfc.nasa.gov/data_usage.html)

Generated using Copernicus Climate Change Service and Copernicus Atmosphere Monitoring Service information. Neither the European Commission nor ECMWF is responsible for any use of this information.
