# 06. Recreate the figures and result tables

Plotting scripts consume the generated experiment tables. Run them from the repository root. Their configured project-relative paths point to `results/rebuild_2026_12_*` and, for assembled figure inputs and outputs, the derived tables under `MAKALE/RESULTS_PACKAGE_2026-12-09` and `MAKALE/EXPERIMENT_ATLAS_2026-12-09`. Inspect the constants at the top of each script before changing a location. Publish figure tables alongside rendered figures when distributing an atlas so each plotted value can be traced to its input cohort.

| Analysis | Code |
| --- | --- |
| RF screening, fusion parameter surfaces, candidate score matrices and runtime | [Experiment atlas](../scripts/manuscript_experiment_atlas.py), [extended atlas](../scripts/manuscript_atlas_extra.py), [candidate rankings](../scripts/manuscript_atlas_ranking.py) |
| Taylor diagrams for the tuning and independent test cohorts | [Cross-moments](../scripts/manuscript_atlas_moments.py), [Taylor and target diagrams](../scripts/manuscript_atlas_taylor.py), [all RF fits](../scripts/manuscript_atlas_rf_taylor.py), [offline explorer](../scripts/manuscript_atlas_explorer.py) |
| Permutation importance and 16-model feature matrix | [Grouped importance](../scripts/manuscript_importance_figure.py), [RF importance](../scripts/manuscript_atlas_all_rf_importance.py), [feature matrix](../scripts/manuscript_atlas_rf_feature_matrix.py) |
| Maps and orbit diagnostics | [Event map inputs](../scripts/run_event_map_cases.py), [event plots](../scripts/plot_event_map_cases.py), [daily MAIAC/CAMS/reconstruction plots](../scripts/plot_daily_production_2x2.py), [full-domain maps](../scripts/plot_rf_full_domain_example.py) |
| Missingness, texture and temporal robustness | [Gap size and persistence](../scripts/reviewer_gap_geometry_persistence.py), [geographic persistence](../scripts/reviewer_geographic_gap_persistence.py), [long-record breaks](../scripts/reviewer_long_record_break_sensitivity.py), [full-grid fusion](../scripts/reviewer_full_grid_fusion_audit.py) |

Generate the cross-moment tables before plotting Taylor diagrams for the full set of fitted forests. The diagrams encode correlation, standard deviation and centered RMSE within a common cohort. Use the companion score and target-diagram tables for total RMSE and signed bias. Candidate counts differ across plot panels because the available references and matched targets depend on the evaluation task.

## Daily maps on the README

The gallery reads `maiac_observed_only`, `aod550_cams_full_domain` and `aod550_full_domain` from the release NetCDF. The fourth panel uses the grid's geometry counts and Terra fraction. Platform times are the earliest and latest nominal UTC tokens with geometry in the domain for that day.

```sh
aod_daily=results/rebuild_2026_12_09/full_domain_rf_extension_v3/days
python scripts/plot_readme_examples.py --out-dir docs/images \
  "$aod_daily/2007-05-17/aod550.nc" \
  "$aod_daily/2022-03-18/aod550.nc" \
  "$aod_daily/2024-04-23/aod550.nc"
```

If the Natural Earth 1:50m coastline and land boundary shapefiles are outside the local Cartopy data directory, pass their paths with `--coastline` and `--borders`.

To render a date from an available full-domain archive, pass the date and archive root. The command reads the existing daily NetCDF and writes the comparison PNG.

```sh
python scripts/plot_readme_examples.py --date 2022-03-18 \
  --archive results/rebuild_2026_12_09/full_domain_rf_extension_v3 \
  --out-dir docs/images
```
