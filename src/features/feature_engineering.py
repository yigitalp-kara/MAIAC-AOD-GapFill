import numpy as np

def get_expected_cams_vars():
    return ['aod469', 'aod550', 'aod865', 'bcaod550', 'duaod550', 'omaod550', 'ssaod550', 'suaod550', 'pm1', 'pm2p5', 'pm10']

def get_expected_era5_vars():
    return ['u10', 'v10', 'd2m', 't2m', 'msl', 'i10fg', 'avg_tprate', 'ishf', 'tcc', 'swvl1', 'cvl', 'bld', 'blh', 'zust']

def build_feature_dict(cams_data, era5_data, flat_lat, flat_lon, flat_is_land, doy):
    """
    Constructs the master dictionary of features from raw CAMS, ERA5 and derived formulas.
    cams_data and era5_data should be dictionaries of 1D arrays matching the lat/lon grid.
    """
    features = {}
    features['lat'] = flat_lat
    features['lon'] = flat_lon
    features['is_land'] = flat_is_land

    # 1. Base CAMS features
    for var in get_expected_cams_vars():
        if var not in cams_data:
            continue
        val = cams_data[var]
        if 'pm' in var:
            val = val * 1e9
        features[f'cams_{var}'] = val

    # 2. Base ERA5 features
    for var in get_expected_era5_vars():
        if var not in era5_data:
            continue
        features[f'era5_{var}'] = era5_data[var]

    # 3. Derived aerosol fractions and ratios
    safe_aod550 = np.maximum(features.get('cams_aod550', 1e-6), 1e-6)
    safe_aod469 = np.maximum(features.get('cams_aod469', 1e-6), 1e-6)
    safe_aod865 = np.maximum(features.get('cams_aod865', 1e-6), 1e-6)
    safe_pm2p5 = np.maximum(features.get('cams_pm2p5', 1e-6), 1e-6)
    safe_pm10 = np.maximum(features.get('cams_pm10', 1e-6), 1e-6)

    if 'cams_duaod550' in features:
        features['derived_dust_fraction'] = features['cams_duaod550'] / safe_aod550
    if 'cams_bcaod550' in features:
        features['derived_bc_fraction'] = features['cams_bcaod550'] / safe_aod550
    if 'cams_omaod550' in features:
        features['derived_om_fraction'] = features['cams_omaod550'] / safe_aod550
    if 'cams_suaod550' in features:
        features['derived_su_fraction'] = features['cams_suaod550'] / safe_aod550
    if 'cams_ssaod550' in features:
        features['derived_ss_fraction'] = features['cams_ssaod550'] / safe_aod550

    features['derived_angstrom_469_865'] = -np.log(safe_aod469 / safe_aod865) / np.log(469.0 / 865.0)

    if 'cams_pm1' in features:
        features['derived_pm1_pm2p5_ratio'] = features['cams_pm1'] / safe_pm2p5
    if 'cams_pm2p5' in features:
        features['derived_pm2p5_pm10_ratio'] = features['cams_pm2p5'] / safe_pm10

    # 4. Derived meteorological features
    if 'era5_u10' in features and 'era5_v10' in features:
        features['derived_wind_speed_10m'] = np.sqrt(features['era5_u10']**2 + features['era5_v10']**2)
        features['derived_wind_dir_10m'] = np.mod(180 + (180/np.pi) * np.arctan2(features['era5_u10'], features['era5_v10']), 360)

    if 'era5_t2m' in features and 'era5_d2m' in features:
        features['derived_dewpoint_dep'] = features['era5_t2m'] - features['era5_d2m']

    if 'era5_avg_tprate' in features:
        features['derived_log_precip'] = np.log1p(np.maximum(features['era5_avg_tprate'] * 3600, 0))

    # 5. Temporal features
    features['derived_sin_doy'] = np.full_like(flat_lat, np.sin(2 * np.pi * doy / 365.0))
    features['derived_cos_doy'] = np.full_like(flat_lat, np.cos(2 * np.pi * doy / 365.0))

    return features
