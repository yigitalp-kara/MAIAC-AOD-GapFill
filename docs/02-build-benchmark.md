# 02. Build the benchmark

Use [the registered full-record design](../config/full_record_design_v1.json). [`src.revision.full_record_design`](../src/revision/full_record_design.py) records the phase calendar, date eligibility, geographic masks, station components and deterministic seeds. `results/rebuild_2026_12_05/full_record_design_v2/` is the calendar path expected by the downstream study configs.

| Phase | Years | Role |
| --- | --- | --- |
| Development | 2003–2016 | Prepare the targets and fit candidate forests |
| Tuning | 2017–2019 | Compare architectures, spatial recipes and candidate costs |
| Calibration | 2020–2021 | Fit empirical prediction-interval tables for the selected model |
| Independent test | 2022–2025 | Estimate performance after model and interval settings are fixed |

The date calendar contains 8,401 days before boundary exclusions. The geographic experiments include a buffered regional holdout and grouped station holdouts. The calendar keeps nearby or relocated site observations grouped where required by the design.

## Prepare training and evaluation targets

| Order | Entry point | Purpose |
| --- | --- | --- |
| 1 | [`src.revision.streaming_sample_run`](../src/revision/streaming_sample_run.py), [`finalize_streaming_samples.py`](../scripts/finalize_streaming_samples.py) | Prepare development samples and record valid satellite target and weather coverage |
| 2 | [`run_full_development_pipeline.py`](../scripts/run_full_development_pipeline.py) | Generate matched natural, enriched and inverse-probability-weighted samples, then audit the output |
| 3 | [`run_tuning_preparation_pipeline.py`](../scripts/run_tuning_preparation_pipeline.py), [`src.revision.tuning_weather_donors`](../src/revision/tuning_weather_donors.py) | Build eligible tuning-day support and match weather donors |
| 4 | [`run_tuning_masks_pipeline.py`](../scripts/run_tuning_masks_pipeline.py), [`run_tuning_targets_pipeline.py`](../scripts/run_tuning_targets_pipeline.py) | Transfer actual retrieval gaps, build control circles and sample masked targets |
| 5 | [`prepare_tuning_model_inputs.py`](../scripts/prepare_tuning_model_inputs.py) | Build overpass features and nearest retained support distances in separate `features` and `distances` stages |

Read each [configuration](../config/) and runner's arguments before executing it. For a study-style run, use the output directories named as the downstream stage's input. For example, the tuning preparation runner expects the development audit under `results/rebuild_2026_12_05/full_development_v1/`.

Gap transplantation preserves the donor gap pattern within the applicable target geometry. The entire test mask is removed from each same-date support fragment before querying neighbours or building spatial corrections. The outputs track support distance, large gaps and persistence. The native-pixel eligibility comparisons use their registered evaluation populations.
