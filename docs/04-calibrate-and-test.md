# 04. Calibrate prediction intervals and run the held-out test

The [validation protocol](../config/postfreeze_validation_protocol_v1.json) specifies the evaluation cohorts and the sequence for opening calibration and test years. Complete model registration before these stages. Keep the model and protocol unchanged while evaluating the test period.

| Phase | Entry points | Outputs |
| --- | --- | --- |
| Calibration, 2020–2021 | [Preparation](../scripts/run_calibration_preparation.py), [masks](../scripts/run_calibration_masks.py), [evaluation](../scripts/run_calibration_evaluation.py), [interval checks](../scripts/verify_calibration_intervals.py) | Separate empirical interval tables for withheld MAIAC, AERONET gap fragments and eligible daily ground comparisons |
| Independent test, 2022–2025 | [Preparation](../scripts/run_final_preparation.py), [masks](../scripts/run_final_masks.py), [evaluation](../scripts/run_final_evaluation.py), [reports](../scripts/run_final_reports.py) | Standard error metrics, paired contrasts, event scores, prediction-interval coverage and width for the prespecified comparisons |

## Ground comparison and diagnostics

- [AERONET tuning cohort](../scripts/prepare_aeronet_tuning_cohort.py), [fragment scores](../scripts/run_aeronet_fragment_scores_v2.py) and [daily scores](../scripts/run_aeronet_daily_scores_v2.py) distinguish genuine retrieval gaps, withheld satellite retrievals and daily composites. The native orbit-fragment comparison uses a ±30 minute window with at least two valid AERONET measurements.
- [Native neighbourhood comparison](../scripts/run_aeronet_native_neighborhood.py) checks the sensitivity of MAIAC agreement to single-cell daily gridding and native-pixel spatial support.
- [Conditional performance](../scripts/run_conditional_diagnostics.py), [aerosol event scores](../scripts/run_physical_event_evaluation.py) and [tail and interval analysis](../scripts/reviewer_prediction_intervals_and_tail.py) preserve the cohort sizes and report AOD-regime and event-specific results.
- [Spatial texture](../scripts/run_spatial_structure.py) compares directional gradients and variograms. [Paired intervals](../scripts/reviewer_conditional_paired_intervals.py) use UTC dates as clusters. The [sensitivity analysis](../scripts/reviewer_rf_hyperparameter_texture.py) checks RF structure against those same comparison definitions.

A prediction interval is evaluated for the reference associated with its task. Date-clustered confidence intervals describe uncertainty in aggregate scores and paired performance differences.
