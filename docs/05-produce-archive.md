# 05. Produce daily NetCDF files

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
