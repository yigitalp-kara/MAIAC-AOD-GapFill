import numpy as np
import scipy.ndimage
from pyhdf.SD import SD, SDC
from scipy.ndimage import zoom

def parse_aod_qa(qa_array):
    """Parses MCD19A2 AOD_QA bits and returns a strict validity mask."""
    cloud_mask = (qa_array & 0b111)
    is_clear = (cloud_mask == 1)
    qa_aod = (qa_array >> 8) & 0b1111
    is_best_quality = (qa_aod == 0)
    adj_mask = (qa_array >> 5) & 0b111
    is_not_adjacent = (adj_mask == 0)
    surface_mask = (qa_array >> 3) & 0b11
    glint_mask = (qa_array >> 12) & 0b1
    no_glint = (glint_mask == 0)

    valid_mask = is_clear & is_best_quality & is_not_adjacent & no_glint & (surface_mask < 2)
    return valid_mask

def smoothstep(x):
    """Smoothstep function for edge tapering."""
    return x * x * (3.0 - 2.0 * x)

def extract_maiac_tile_pixels(file_path):
    """
    Extracts AOD, QA, Uncertainty, and cosVZA from an MCD19A2 HDF file.
    Performs Orbit-Weighted Mosaicking to combine overlapping satellite passes.
    Returns: DataFrame containing x, y, aod, confidence for valid pixels, or None if empty.
    """
    import pandas as pd

    hdf = SD(file_path, SDC.READ)

    sds_aod = hdf.select('Optical_Depth_055')
    aod_data = sds_aod.get().astype(np.float32)
    aod_attrs = sds_aod.attributes()
    fill_value = aod_attrs.get('_FillValue', -28672)
    scale_factor = aod_attrs.get('scale_factor', 0.001)
    aod_data[aod_data == fill_value] = np.nan
    aod_data = aod_data * scale_factor

    sds_qa = hdf.select('AOD_QA')
    qa_data = sds_qa.get()

    sds_unc = hdf.select('AOD_Uncertainty')
    unc_data = sds_unc.get().astype(np.float32)
    unc_attrs = sds_unc.attributes()
    unc_scale = unc_attrs.get('scale_factor', 0.0001)
    unc_fill = unc_attrs.get('_FillValue', -28672)
    unc_data[unc_data == unc_fill] = np.nan
    unc_data = unc_data * unc_scale

    # cosVZA
    try:
        sds_vza = hdf.select('cosVZA')
        vza_data = sds_vza.get().astype(np.float32)
        vza_attrs = sds_vza.attributes()
        vza_fill = vza_attrs.get('_FillValue', -28672)
        vza_scale = vza_attrs.get('scale_factor', 1.0)
        vza_data[vza_data == vza_fill] = np.nan
        vza_data = vza_data * vza_scale
        vza_data_1km = zoom(vza_data, (1, 5, 5), order=0)
    except:
        vza_data_1km = np.full_like(aod_data, np.nan)

    struct_meta = hdf.attributes().get('StructMetadata.0', '')
    ul_x, ul_y, lr_x, lr_y = 0, 0, 0, 0
    for line in struct_meta.split('\n'):
        if 'UpperLeftPointMtrs' in line:
            parts = line.split('=')[1].strip('()').split(',')
            ul_x, ul_y = float(parts[0]), float(parts[1])
        if 'LowerRightMtrs' in line:
            parts = line.split('=')[1].strip('()').split(',')
            lr_x, lr_y = float(parts[0]), float(parts[1])

    hdf.end()

    valid_mask = parse_aod_qa(qa_data)

    # Orbits combination
    valid_any = valid_mask.any(axis=0)

    # Aggregate over orbits where valid
    aod_masked = np.where(valid_mask, aod_data, np.nan)
    unc_masked = np.where(valid_mask, unc_data, np.nan)
    vza_masked = np.where(valid_mask, vza_data_1km, np.nan)

    # Orbital Weighted Mosaic
    orbits = aod_data.shape[0]
    weights = np.zeros_like(aod_data, dtype=np.float32)

    for i in range(orbits):
        valid_i = (valid_mask[i] & np.isfinite(aod_data[i]) & np.isfinite(unc_data[i]))

        if np.isfinite(vza_data_1km[i]).any():
            footprint_i = np.isfinite(vza_data_1km[i])
            c_vza_i = np.clip(np.nan_to_num(vza_data_1km[i], nan=0.0), 0.0, 1.0)**2
        else:
            footprint_i = np.isfinite(aod_data[i])
            c_vza_i = np.ones_like(aod_data[i], dtype=np.float32)

        dist_i = scipy.ndimage.distance_transform_edt(footprint_i)
        edge_weight_i = smoothstep(np.clip(dist_i / 30.0, 0.0, 1.0))

        c_unc_i = np.exp(-np.clip(np.nan_to_num(unc_data[i], nan=1.0), 0.0, 1.0) / 0.1)

        weights[i] = np.where(valid_i, edge_weight_i * c_vza_i * c_unc_i, 0.0)

    weight_sum = np.nansum(weights, axis=0)

    with np.errstate(invalid='ignore', divide='ignore'):
        aod_daily = np.nansum(aod_masked * weights, axis=0) / weight_sum

    aod_daily = np.where(weight_sum > 0, aod_daily, np.nan)

    C_OBS_SCALE = 1.0
    confidence_daily = (1.0 - np.exp(-weight_sum / C_OBS_SCALE)).astype(np.float32)
    confidence_daily = np.where(weight_sum > 0.0, confidence_daily, 0.0)

    usable = (
        valid_any
        & (weight_sum > 1e-8)
        & np.isfinite(aod_daily)
        & np.isfinite(confidence_daily)
        & (confidence_daily > 0.0)
    )

    if not usable.any():
        return None

    orbits_dim, ydim, xdim = aod_data.shape
    dx = (lr_x - ul_x) / xdim
    dy = (lr_y - ul_y) / ydim
    x_coords = ul_x + (np.arange(xdim) + 0.5) * dx
    y_coords = ul_y + (np.arange(ydim) + 0.5) * dy

    rows, cols = np.nonzero(usable)
    df = pd.DataFrame({
        'x': x_coords[cols],
        'y': y_coords[rows],
        'aod': aod_daily[rows, cols],
        'confidence': confidence_daily[rows, cols]
    })

    return df
