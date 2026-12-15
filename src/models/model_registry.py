import numpy as np

# Feature definitions corresponding to the new feature_engineering.py outputs

def get_feature_lists():
    cams_raw = ['cams_aod469', 'cams_aod550', 'cams_aod865', 'cams_bcaod550',
                'cams_duaod550', 'cams_omaod550', 'cams_ssaod550', 'cams_suaod550',
                'cams_pm1', 'cams_pm2p5', 'cams_pm10']

    era5_raw = ['era5_u10', 'era5_v10', 'era5_d2m', 'era5_t2m', 'era5_msl',
                'era5_i10fg', 'era5_avg_tprate', 'era5_ishf', 'era5_tcc',
                'era5_swvl1', 'era5_cvl', 'era5_bld', 'era5_blh', 'era5_zust']

    derived = ['derived_dust_fraction', 'derived_bc_fraction', 'derived_om_fraction',
               'derived_su_fraction', 'derived_ss_fraction', 'derived_angstrom_469_865',
               'derived_pm1_pm2p5_ratio', 'derived_pm2p5_pm10_ratio',
               'derived_wind_speed_10m', 'derived_wind_dir_10m', 'derived_dewpoint_dep',
               'derived_log_precip', 'derived_sin_doy', 'derived_cos_doy']

    coords = ['lat', 'lon', 'is_land']

    pilot_features = ['lat', 'lon', 'is_land', 'cams_duaod550', 'cams_omaod550', 'cams_ssaod550',
                      'cams_suaod550', 'cams_pm10', 'cams_pm2p5', 'era5_u10', 'era5_v10',
                      'era5_d2m', 'era5_t2m', 'era5_msl', 'era5_blh']

    raw_full = cams_raw + era5_raw + coords
    all_derived = cams_raw + era5_raw + derived + coords

    return {
        'pilot': pilot_features,
        'raw_full': raw_full,
        'all_derived': all_derived
    }

def get_registry():
    """
    Historical M0-M7/S1/S2 feature and ablation definitions.
    Model names do not imply a ranking or a validated final architecture.
    """
    fl = get_feature_lists()
    coordinate_free = [f for f in fl['all_derived'] if f not in ['lat', 'lon']]

    return {
        'M0_Baseline': {
            'type': 'baseline',
            'features': []
        },
        'M1_DirectRF_Pilot': {
            'type': 'direct',
            'features': fl['pilot']
        },
        'M2_ResidualRF_Pilot': {
            'type': 'residual',
            'features': fl['pilot'] + ['cams_aod550']
        },
        'M3_ResidualRF_RawFull': {
            'type': 'residual',
            'features': fl['raw_full']
        },
        'M4_ResidualRF_AllDerived': {
            'type': 'residual',
            'features': fl['all_derived']
        },
        'M5_DirectRF_RawFull': {
            'type': 'direct',
            'features': fl['raw_full']
        },
        'M6_DirectRF_AllDerived': {
            'type': 'direct',
            'features': fl['all_derived']
        },
        'M7_AdaptiveHybrid': {
            'type': 'hybrid_g3_oi',
            'features': fl['all_derived'],
            'hyperparameters': {
                'g3_threshold': 0.45,
                'oi_radius_km': 50.0,
                'oi_truncate': 3.0,
                'conf_decay_scale': 15.0,
                'oi_length_scale_km': 40.0
            }
        },
        'S1_CoordinateFree': {
            'type': 'residual',
            'features': coordinate_free,
            'hyperparameters': {
                'n_estimators': 30,
                'max_depth': 15
            }
        },
        'S2_CoordinateFreeHybrid': {
            'type': 'hybrid_g3_oi',
            'features': coordinate_free,
            'hyperparameters': {
                'g3_threshold': 0.45,
                'oi_radius_km': 50.0,
                'oi_truncate': 3.0,
                'conf_decay_scale': 15.0,
                'oi_length_scale_km': 40.0,
                'n_estimators': 30,
                'max_depth': 15
            }
        }
    }


def get_rf_parameters(n_estimators=30, max_depth=15, min_samples_leaf=1,
                      max_samples=0.25, random_state=42, n_jobs=-1):
    """One explicit fitting recipe for newly trained evaluation/production bundles.

    These defaults reproduce the historical internal RF settings; they are not
    claimed to be optimal. Independent tuning must supply its chosen parameters.
    """
    return dict(n_estimators=n_estimators, max_depth=max_depth,
                min_samples_leaf=min_samples_leaf, bootstrap=True,
                max_samples=max_samples, max_features=1.0,
                random_state=random_state, n_jobs=n_jobs)
