#!/usr/bin/env python3
"""Independent reference-window, geometry and exclusion audit; no model scores."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from scripts.prepare_aeronet_tuning_cohort import check_plan,read,require,now


def verify(out):
    p=read(out/'plan.json');check_plan(p);a=read(out/'completion_audit.json')
    require(a['state']=='passed' and a['signature']==p['signature'],'Incomplete cohort')
    for n,h in a['output_sha256'].items():require(sha256_file(out/n)==h,'Changed completed output')
    cache=read(out/'measurements_manifest.json')
    for n,h in cache['output_sha256'].items():require(sha256_file(out/n)==h,'Changed measurement cache')
    base=PROJECT/p['calendar_design'];cal=pd.read_csv(base/'calendar.csv')
    require(set(p['dates'])<=set(cal.loc[cal.phase.eq('tuning')&cal.phase_eligible,'date']),'Invalid phase/purge')
    loc=pd.read_parquet(out/'station_location_eligibility.parquet')
    expected=pd.read_parquet(base/'station_locations_by_year.parquet');expected=expected[expected.year.between(2017,2019)]
    require(set(map(tuple,loc[['site','lat','lon','year']].to_numpy()))==set(map(tuple,expected.to_numpy())),'Location universe changed')
    roles=pd.read_parquet(base/'station_locations.parquet').drop_duplicates('site').set_index('site')
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:blocked=z['primary_excluded'].ravel()
    for row in loc.itertuples():
        inside=10<=row.lat<50 and -30<=row.lon<70
        idx=int(np.floor((row.lat-10)/.05))*2000+int(np.floor((row.lon+30)/.05)) if inside else -1
        held=bool(roles.loc[row.site,'held_station'])
        require(row.flat_grid_index==idx and row.held_station==held,'Location mask identity differs')
        require(row.eligible==(inside and not held and not blocked[idx]),'Held/outer exclusion differs')
    reference_checks=geometry_checks=raw_checks=0
    all_rows=[];all_coverage=[]
    for day in p['dates']:
        folder=out/'days'/day;m=read(folder/'manifest.json')
        for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Changed daily output')
        r=pd.read_parquet(folder/'references.parquet');c=pd.read_parquet(folder/'coverage.parquet')
        obs=pd.read_parquet(out/'measurements'/f'{day}.parquet');allowed=loc[loc.eligible&loc.year.eq(int(day[:4]))].set_index('location_id')
        require(set(c.location_id)==set(allowed.index) and not c.location_id.duplicated().any(),'Incomplete location/day coverage')
        require(set(obs.location_id)<=set(allowed.index) and set(obs.date)<={day},'Excluded observations')
        src=PROJECT/p['geometry_source']/'days'/day
        require(sha256_file(src/'fragment_support.npz')==p['day_sources'][day]['fragment_sha256'],'Source geometry changed')
        with np.load(src/'fragment_support.npz',allow_pickle=False) as z:
            tokens=list(z['tokens']);ids=allowed.flat_grid_index.to_numpy(int)
            bits={key:np.unpackbits(z[key],axis=1,bitorder='little')[:,ids].astype(bool)
                  for key in ['geometry','observed','observed_n5']}
        expected_pairs={(str(allowed.index[j]),str(tokens[i])) for i,j in np.argwhere(bits['geometry'])}
        require(set(zip(r.location_id,r.orbit_token))==expected_pairs and len(r)==len(expected_pairs),'Geometry-defined universe differs')
        ti={str(t):i for i,t in enumerate(tokens)};li={v:i for i,v in enumerate(allowed.index)}
        measurements={k:f for k,f in obs.groupby('location_id')}
        for row in r.itertuples():
            i,j=ti[row.orbit_token],li[row.location_id]
            require(row.observed_n1==bits['observed'][i,j] and row.observed_n5==bits['observed_n5'][i,j],'Observed masks differ')
            require(row.actual_gap_n1==not_bool(bits['observed'][i,j]) and row.actual_gap_n5==not_bool(bits['observed_n5'][i,j]),'Gap masks differ')
            geometry_checks+=1
            stamp=pd.to_datetime(row.orbit_token[:-1],format='%Y%j%H%M',utc=True)
            require(row.date==day and row.overpass_utc_ns==stamp.value,'Timestamp identity differs')
            require(row.platform==('Terra' if row.orbit_token[-1]=='T' else 'Aqua'),'Platform differs')
            d=pd.Timedelta(minutes=p['window_minutes']);f=measurements.get(row.location_id,obs.iloc[:0])
            chosen=f[f.reference_valid_measurement&f.datetime_utc.ge(stamp-d)&f.datetime_utc.le(stamp+d)]
            n=len(chosen);good=n>=p['minimum_reference_measurements']
            require(row.aeronet_n==n and row.reference_complete==good,'Reference count differs')
            mean=chosen.aeronet_aod550.sum()/n if good else np.nan
            require(np.isclose(row.aeronet_aod550,mean,rtol=1e-13,atol=1e-15,equal_nan=True),'Independent reference mean differs')
            require(row.window_start_ns==(stamp-d).value and row.window_end_ns==(stamp+d).value,'Window differs')
            if n:require(row.first_measurement_ns==chosen.datetime_utc.min().value and row.last_measurement_ns==chosen.datetime_utc.max().value,'Reference endpoint differs')
            else:require(pd.isna(row.first_measurement_ns) and pd.isna(row.last_measurement_ns),'Fabricated measurement time')
            require(row.source_complete==p['day_sources'][day]['source_complete'] and row.primary_reference_eligible==(good and row.source_complete),'Incomplete-source guard differs')
            reference_checks+=1
        for row in c.itertuples():
            rr=r[r.location_id.eq(row.location_id)];ff=measurements.get(row.location_id,obs.iloc[:0])
            checks=[row.geometry_fragments==len(rr),row.raw_measurements==len(ff),row.valid_measurements==int(ff.reference_valid_measurement.sum()),
                row.reference_fragments==int(rr.reference_complete.sum()),row.actual_gap_n1_fragments==int(rr.actual_gap_n1.sum()),
                row.actual_gap_n5_fragments==int(rr.actual_gap_n5.sum()),
                row.eligible_actual_gap_n1==int((rr.actual_gap_n1&rr.primary_reference_eligible).sum()),
                row.eligible_actual_gap_n5==int((rr.actual_gap_n5&rr.primary_reference_eligible).sum())]
            require(all(checks),'Coverage accounting differs')
        if day in p['integration_dates']:
            filters=[[('AERONET_Site','=',x.site),('Site_Latitude(Degrees)','=',x.lat),('Site_Longitude(Degrees)','=',x.lon),
                      ('Date(dd:mm:yyyy)','=',pd.Timestamp(day).strftime('%d:%m:%Y'))] for x in allowed.itertuples()]
            cols=['AERONET_Site','Time(hh:mm:ss)','Site_Latitude(Degrees)','Site_Longitude(Degrees)','Data_Quality_Level','AOD_500nm','440-675_Angstrom_Exponent']
            raw=pd.read_parquet(p['raw_sources'][day[:4]]['path'],columns=cols,filters=filters)
            require(len(raw)==len(obs),'Independent raw row selection differs')
            lookup=obs.set_index(['site','datetime_utc'])
            for x in raw.to_dict('records'):
                stamp=pd.Timestamp(day+' '+x['Time(hh:mm:ss)'],tz='UTC');row=lookup.loc[(x['AERONET_Site'],stamp)]
                aa=float(x['AOD_500nm']);ang=float(x['440-675_Angstrom_Exponent'])
                with np.errstate(over='ignore',invalid='ignore'):value=aa*np.power(500/550,ang)
                good=str(x['Data_Quality_Level']).strip().lower()=='lev20' and np.isfinite(aa) and aa>=0 and np.isfinite(ang) and ang>-999 and np.isfinite(value)
                require(row.reference_valid_measurement==good and np.isclose(row.aeronet_aod550,value if good else np.nan,rtol=1e-14,equal_nan=True),'Raw conversion/quality differs')
                raw_checks+=1
        all_rows.append(r);all_coverage.append(c)
    pd.testing.assert_frame_equal(pd.concat(all_rows,ignore_index=True),pd.read_parquet(out/'references.parquet'))
    pd.testing.assert_frame_equal(pd.concat(all_coverage,ignore_index=True),pd.read_parquet(out/'coverage.parquet'))
    before={str(x.relative_to(out)):sha256_file(x) for x in out.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json']}
    cmd=[sys.executable,str(PROJECT/'scripts/prepare_aeronet_tuning_cohort.py'),'--out-dir',str(out),'--workers','1']
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,check=True)
    require(all(sha256_file(out/n)==h for n,h in before.items()),'Completed resume changed outputs')
    proof=dict(state='passed',signature=p['signature'],dates=len(p['dates']),geometry_rows_checked=geometry_checks,
        reference_windows_checked=reference_checks,direct_raw_measurements_checked=raw_checks,unchanged_resume_files=len(before),
        checks={k:True for k in ['phase_and_exclusions','metadata_location_universe','geometry_first_rows','minimum_1_5_separate',
            'all_reference_windows_and_means','missingness_and_coverage','three_dates_raw_level_and_conversion','merged_output_identity','completed_resume_unchanged']},
        scientific_closure=False,verified_utc=now())
    atomic_json(out/'independent_verification.json',proof);print(json.dumps(proof,indent=2),flush=True)


def not_bool(value):return not bool(value)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();verify(args.out_dir.resolve())
