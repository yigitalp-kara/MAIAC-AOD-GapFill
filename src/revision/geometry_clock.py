"""Nominal orbit clocks from MAIAC 5 km geometry, independent of AOD and QA.

No target SDS is read. Geometry is coarser than AOD; these are tile/orbit nominal
timestamps, never claimed to be exact pixel scan times. Missing geometry gives
no clock, with no target-based or fixed-noon fallback.
"""
from pathlib import Path
import numpy as np

from .native_collocation import (parse_orbit_timestamps, tile_bounds, TO_GEO,
    TO_SINU, crop_indices, distances_km, merged_orbit_groups)


def geometry_mask(raw_vza, vza_attrs, raw_sza, sza_attrs):
    def decode(raw, attrs):
        low, high = attrs['valid_range']
        raw = np.asarray(raw)
        valid = np.isfinite(raw) & (raw != attrs['_FillValue']) & (raw >= low) & (raw <= high)
        values = (raw.astype(float)-attrs.get('add_offset', 0))*attrs['scale_factor']
        return valid & (values > 0) & (values <= 1)
    if np.shape(raw_vza) != np.shape(raw_sza) or np.ndim(raw_vza) != 3:
        raise ValueError('Matching orbit/y/x view and solar geometry required')
    return decode(raw_vza, vza_attrs) & decode(raw_sza, sza_attrs)


def extract_geometry(path, sites, radius_km):
    from pyhdf.SD import SD, SDC
    hdf = SD(str(path), SDC.READ)
    try:
        attributes = hdf.attributes()
        view, sun = hdf.select('cosVZA'), hdf.select('cosSZA')
        valid = geometry_mask(view.get(), view.attributes(), sun.get(), sun.attributes())
        norbits, nrows, ncols = valid.shape
        stamps = parse_orbit_timestamps(attributes.get('Orbit_time_stamp'), norbits)
        if int(attributes.get('Orbit_amount', norbits)) != norbits:
            raise ValueError('Geometry orbit dimension mismatch')
        bounds = tile_bounds(attributes['StructMetadata.0'])
        ulx, uly, lrx, lry = bounds
        dx, dy = (lrx-ulx)/ncols, (lry-uly)/nrows
        parts = []
        for site in sites:
            crop = crop_indices(bounds, (nrows, ncols), site['crop_bounds'])
            if crop is None:
                continue
            r0, r1, c0, c1 = crop
            rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
            lon, lat = TO_GEO.transform(ulx+(cc+.5)*dx, uly+(rr+.5)*dy)
            nearby = distances_km(lat, lon, site['lat'], site['lon']) <= radius_km
            sx, sy = TO_SINU.transform(site['lon'], site['lat'])
            row, col = int(np.floor((sy-uly)/dy)), int(np.floor((sx-ulx)/dx))
            inside = 0 <= row < nrows and 0 <= col < ncols
            for orbit, (timestamp, platform, token) in enumerate(stamps):
                count = int((valid[orbit, r0:r1, c0:c1] & nearby).sum())
                at_station = bool(valid[orbit, row, col]) if inside else False
                if count or at_station:
                    parts.append({'site': site['name'], 'time': timestamp, 'platform': platform,
                                  'token': token, 'path': str(Path(path)), 'geometry_pixels_5km': count,
                                  'station_geometry_covered': at_station})
        return parts
    finally:
        hdf.end()


def clocks_for_site(parts, site_name, merge_minutes):
    """Group same-platform geometry timestamps without examining target data."""
    return merged_orbit_groups([p for p in parts if p['site'] == site_name], merge_minutes)
