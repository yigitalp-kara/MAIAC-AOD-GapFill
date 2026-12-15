"""Actual-gap AERONET tuning references, independent of retrieval success."""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from .build_daily_features import cell_indices

RAW_COLUMNS = ['AERONET_Site', 'Date(dd:mm:yyyy)', 'Time(hh:mm:ss)',
               'Site_Latitude(Degrees)', 'Site_Longitude(Degrees)',
               'Data_Quality_Level', 'AOD_500nm', '440-675_Angstrom_Exponent']


def locations_by_year(locations, groups, excluded):
    f = locations.merge(groups[['site', 'component', 'held_station']], on='site',
                        validate='many_to_one').sort_values(['year', 'site', 'lat', 'lon']).reset_index(drop=True)
    if f.duplicated(['year', 'site', 'lat', 'lon']).any() or f.held_station.isna().any():
        raise ValueError('Station metadata identity is incomplete')
    inside, ids = cell_indices(f.lat.to_numpy(), f.lon.to_numpy())
    f['flat_grid_index'] = -1
    f.loc[inside, 'flat_grid_index'] = ids
    blocked = np.ones(len(f), bool)
    blocked[inside] = np.asarray(excluded).ravel()[ids]
    f['eligible'] = inside & ~blocked & ~f.held_station
    f['exclusion_reason'] = np.where(f.held_station, 'held_station_component',
        np.where(~inside, 'outside_domain', np.where(blocked, 'primary_exclusion', '')))
    f['location_id'] = [hashlib.sha256((str(s)+'|'+float(a).hex()+'|'+float(b).hex()).encode()).hexdigest()
                        for s, a, b in zip(f.site, f.lat, f.lon)]
    return f


def raw_filters(locations, dates):
    wanted = [pd.Timestamp(d).strftime('%d:%m:%Y') for d in dates]
    return [[('AERONET_Site', '=', row.site), ('Site_Latitude(Degrees)', '=', row.lat),
             ('Site_Longitude(Degrees)', '=', row.lon), ('Date(dd:mm:yyyy)', 'in', wanted)]
            for row in locations.itertuples()]


def prepare_measurements(raw, locations, dates):
    f = raw.rename(columns={'AERONET_Site': 'site', 'Site_Latitude(Degrees)': 'lat',
                            'Site_Longitude(Degrees)': 'lon'}).copy()
    f['datetime_utc'] = pd.to_datetime(f['Date(dd:mm:yyyy)']+' '+f['Time(hh:mm:ss)'],
                                      format='%d:%m:%Y %H:%M:%S', utc=True, errors='raise')
    f['date'] = f.datetime_utc.dt.strftime('%Y-%m-%d')
    if not set(f.date) <= set(dates) or f.duplicated(['site', 'datetime_utc']).any():
        raise ValueError('Unregistered dates or duplicate station timestamps')
    f = f.merge(locations[['site', 'lat', 'lon', 'location_id']],
                on=['site', 'lat', 'lon'], how='left', validate='many_to_one')
    if f.location_id.isna().any():
        raise ValueError('Excluded or unregistered station coordinates returned')
    aod = pd.to_numeric(f.AOD_500nm, errors='coerce').to_numpy(float)
    ang = pd.to_numeric(f['440-675_Angstrom_Exponent'], errors='coerce').to_numpy(float)
    level = f.Data_Quality_Level.astype(str).str.lower().str.strip().eq('lev20').to_numpy()
    numeric = np.isfinite(aod) & (aod >= 0) & np.isfinite(ang) & (ang > -999)
    with np.errstate(over='ignore', invalid='ignore'):
        values = aod * (500./550.)**ang
    valid = level & numeric & np.isfinite(values)
    f['aeronet_aod550'] = np.where(valid, values, np.nan)
    f['reference_valid_measurement'] = valid
    f['rejection_reason'] = np.where(~level, 'not_level20',
                                     np.where(~numeric | ~np.isfinite(values), 'invalid_numeric', ''))
    return f[['date', 'site', 'lat', 'lon', 'location_id', 'datetime_utc', 'aeronet_aod550',
              'reference_valid_measurement', 'rejection_reason']].sort_values(['location_id', 'datetime_utc']).reset_index(drop=True)


def selected_bits(packed, indices):
    """Read only station cells; little-endian packed source mask remains unchanged."""
    ids = np.asarray(indices, dtype=int)
    return ((packed[:, ids//8] >> (ids % 8)[None, :]) & 1).astype(bool)


def references(day, locations, measurements, tokens, packed, source_complete, minutes=30, minimum=2):
    ids = locations.flat_grid_index.to_numpy(int)
    geometry, obs1, obs5 = [selected_bits(packed[k], ids) for k in ('geometry', 'observed', 'observed_n5')]
    if (obs1 & ~geometry).any() or (obs5 & ~obs1).any():
        raise ValueError('Native support hierarchy differs')
    stamps = pd.to_datetime([str(t)[:-1] for t in tokens], format='%Y%j%H%M', utc=True)
    delta = pd.Timedelta(minutes=minutes)
    if any(s.strftime('%Y-%m-%d') != day or (s-delta).strftime('%Y-%m-%d') != day
           or (s+delta).strftime('%Y-%m-%d') != day for s in stamps):
        raise ValueError('Reference window outside registered date')
    grouped = {k: b for k, b in measurements.groupby('location_id')}
    rows, coverage = [], []
    for j, site in enumerate(locations.itertuples()):
        f = grouped.get(site.location_id, measurements.iloc[:0])
        valid = f[f.reference_valid_measurement]
        times = valid.datetime_utc.astype('int64').to_numpy()
        values = valid.aeronet_aod550.to_numpy()
        station_rows = []
        for i in np.flatnonzero(geometry[:, j]):
            stamp = stamps[i]
            left, right = np.searchsorted(times, [stamp.value-delta.value, stamp.value+delta.value], side='left')
            right = np.searchsorted(times, stamp.value+delta.value, side='right')
            n = int(right-left)
            enough = n >= minimum
            rec = dict(date=day, site=site.site, location_id=site.location_id, component=site.component,
                station_lat=site.lat, station_lon=site.lon, flat_grid_index=int(site.flat_grid_index),
                orbit_token=str(tokens[i]), platform='Terra' if str(tokens[i])[-1]=='T' else 'Aqua',
                overpass_utc_ns=int(stamp.value), aeronet_n=n,
                aeronet_aod550=float(values[left:right].mean()) if enough else np.nan,
                reference_complete=enough, source_complete=bool(source_complete),
                primary_reference_eligible=bool(enough and source_complete),
                observed_n1=bool(obs1[i,j]), observed_n5=bool(obs5[i,j]),
                actual_gap_n1=bool(not obs1[i,j]), actual_gap_n5=bool(not obs5[i,j]),
                window_start_ns=int(stamp.value-delta.value), window_end_ns=int(stamp.value+delta.value),
                first_measurement_ns=int(times[left]) if n else None,
                last_measurement_ns=int(times[right-1]) if n else None)
            rows.append(rec);station_rows.append(rec)
        coverage.append(dict(date=day, site=site.site, location_id=site.location_id, component=site.component,
            station_lat=site.lat, station_lon=site.lon, flat_grid_index=int(site.flat_grid_index),
            source_complete=bool(source_complete), raw_measurements=len(f), valid_measurements=len(valid),
            geometry_fragments=len(station_rows), reference_fragments=sum(r['reference_complete'] for r in station_rows),
            actual_gap_n1_fragments=sum(r['actual_gap_n1'] for r in station_rows),
            actual_gap_n5_fragments=sum(r['actual_gap_n5'] for r in station_rows),
            eligible_actual_gap_n1=sum(r['primary_reference_eligible'] and r['actual_gap_n1'] for r in station_rows),
            eligible_actual_gap_n5=sum(r['primary_reference_eligible'] and r['actual_gap_n5'] for r in station_rows)))
    columns = ['date','site','location_id','component','station_lat','station_lon','flat_grid_index','orbit_token',
        'platform','overpass_utc_ns','aeronet_n','aeronet_aod550','reference_complete','source_complete',
        'primary_reference_eligible','observed_n1','observed_n5','actual_gap_n1','actual_gap_n5',
        'window_start_ns','window_end_ns','first_measurement_ns','last_measurement_ns']
    result = pd.DataFrame(rows, columns=columns)
    for c in ['first_measurement_ns','last_measurement_ns']:
        result[c] = pd.array([r[c] for r in rows], dtype='Int64')
    return result, pd.DataFrame(coverage)
