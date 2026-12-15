# 03. Compare model and fusion configurations

RF candidates compare direct prediction of MAIAC AOD and residual prediction around CAMS. The experiment varies coordinates, predictor sets, natural versus enriched sampling, inverse-probability weighting, RF hyperparameters, training budget and native retrieval support.

## RF fits

| Experiment | Entry point | Scope |
| --- | --- | --- |
| Hyperparameter screening | [`run_rf_stage_a.py`](../scripts/run_rf_stage_a.py) | 80 fits across two anchors and four geographic contexts |
| Architecture and sampling | [`run_rf_stage_b.py`](../scripts/run_rf_stage_b.py) | 96 fits across eight architectures, three sampling arms and four contexts |
| Sample-budget refinement | [`run_rf_refinement.py`](../scripts/run_rf_refinement.py) | 64 fits across eight architectures, two retained arms and four contexts |
| Robustness tests | [Seeds](../scripts/run_rf_seed_confirmation.py), [learning curve](../scripts/run_rf_learning_curve.py), [native threshold](../scripts/run_rf_min_native.py) | 44 additional fits, with previously fitted reference seeds reused |

Once the benchmark inputs are complete the first RF stage can be launched with:

```sh
python scripts/run_rf_stage_a.py --config config/rf_stage_a_v1.json \
  --out-dir results/rebuild_2026_12_06/rf_stage_a_v1 \
  --cache-workers 4 --fit-workers 2 --threads-per-fit 2
```

## Spatial recipes

1. [Prepare retained-observation innovations](../scripts/prepare_fusion_innovations.py) and [optional ensemble-dispersion inputs](../scripts/prepare_fusion_gate_inputs.py).
2. Run the [900-recipe lattice](../scripts/run_fusion_tuning_v2.py) from [`config/fusion_tuning_v2.json`](../config/fusion_tuning_v2.json). The recipes cover RF-only backgrounds, spatial-only correction, RF with spatial fusion, gated RF, and their combinations. Kernel length, anisotropy, taper and support-density parameters are varied explicitly.
3. Run the [minimum-native sensitivity](../scripts/run_fusion_min5.py), [temporal-support sensitivity](../scripts/run_fusion_temporal_sensitivity.py) and [paired uncertainty](../scripts/run_fusion_uncertainty.py) analyses. The 0, ±10 and ±30 minute windows govern matching of retained same-platform support. Predictors remain aligned to the nominal target overpass.

## Candidate selection

The selection evidence includes 920 candidate IDs for each primary native-pixel eligibility comparison. Candidates share RF backgrounds across recipes. The tuning comparisons combine masked MAIAC performance, date-clustered paired contrasts, AERONET actual gaps, a low-AOD guard, event scores, and directly measured finalist time and memory. See [the selection table builder](../scripts/prepare_model_selection_table.py), [the finalist timing runner](../scripts/run_finalist_direct_cost.py) and [the model registration runner](../scripts/freeze_production_model_from_tuning.py).

RF–SF uses the coordinate-aware residual RF with natural sampling, isotropic spatial fusion, a 20 km kernel scale and a taper ending at 25 km and no ensemble gate. Its specification is written to `results/rebuild_2026_12_08/frozen_model_v1/frozen_model.json`.
