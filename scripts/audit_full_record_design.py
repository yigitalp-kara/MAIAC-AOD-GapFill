#!/usr/bin/env python3
"""Independently check calendar, donor, geographic and metadata-only artifacts."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file


def audit(root):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
    status=json.loads((root/'status.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('completed',status['state']==summary['state']=='complete')
    check('code_and_design_unchanged',all(sha256_file(PROJECT/n)==h for n,h in plan['source_sha256'].items()))
    expected={'plan.json','calendar.csv','source_files.parquet','source_inventory_verification.json',
              'spatial_masks.npz','station_locations_by_year.parquet','station_locations.parquet',
              'station_groups.csv','station_metadata_sources.json','donor_blocks.parquet','donor_dates.parquet','circle_recipes.parquet'}
    check('complete_output_manifest',set(summary['outputs_sha256'])==expected)
    check('all_output_checksums',all(sha256_file(root/n)==h for n,h in summary['outputs_sha256'].items()))
    check('original_protocol_preserved',sha256_file(PROJECT/'config/revision_protocol.json')=='a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    check('no_fit_or_scientific_target_reads',not any(status[k] or summary[k] for k in ['scientific_arrays_opened','model_fit_performed','scientific_closure']))
    f=pd.read_csv(root/'calendar.csv',keep_default_na=False);idx=f.set_index('date')
    check('8401_calendar_dates_no_discard',f.date.tolist()==pd.date_range('2003-01-01','2025-12-31').strftime('%Y-%m-%d').tolist())
    check('phases_follow_original',all(f[f.phase==p].year.between(*years).all() for p,years in plan['phase_years'].items()))
    purge=set()
    for day in ['2017-01-01','2020-01-01','2022-01-01']:
        purge.update((pd.Timestamp(day)+pd.Timedelta(days=d)).strftime('%Y-%m-%d') for d in range(-14,14))
    check('84_boundary_dates_retained_and_flagged',set(f.loc[~f.phase_eligible,'date'])==purge and len(purge)==84)
    src=pd.read_parquet(root/'source_files.parquet')
    check('unique_source_per_tile_date',not src.duplicated(['date','tile']).any() and (src.status=='ok').all())
    check('source_totals',len(src)==420034 and f.raw_files.sum()==len(src) and int(f.recovered_files.sum())==289)
    tiles=set(src.tile)
    check('missing_sources_explicit',len(tiles)==50 and all(set(row.missing_tiles.split('|') if row.missing_tiles else [])==tiles-set(b.tile) for day,b in src.groupby('date') for row in [idx.loc[day]]))
    meta=json.loads((root/'station_metadata_sources.json').read_text())
    check('metadata_columns_only_all_years',len(meta['files'])==23 and not meta['scientific_value_columns_decoded'] and all(x['decoded_columns']==plan['station_holdout']['metadata_columns'] for x in meta['files']))
    check('station_raw_sources_unchanged',all(Path(x['path']).stat().st_size==x['size'] and Path(x['path']).stat().st_mtime_ns==x['mtime_ns'] for x in meta['files']))
    groups=pd.read_csv(root/'station_groups.csv');locations=pd.read_parquet(root/'station_locations.parquet')
    check('unique_station_roles',groups.site.is_unique and set(groups.site)==set(locations.site))
    for component,b in groups.groupby('component'):
        canonical=json.dumps(sorted(b.site),ensure_ascii=False,separators=(',',':'))
        digest=hashlib.sha256((str(plan['seed'])+'|stations|'+canonical).encode()).hexdigest()
        assert component==digest and (b.held_station==(int(digest[:16],16)%5==0)).all()
    check('station_roles_follow_frozen_hash',True)
    # Independent haversine pair distances, rather than the planner's chord tree.
    a=np.deg2rad(locations.lat.to_numpy());b=np.deg2rad(locations.lon.to_numpy())
    q=np.sin((a[:,None]-a[None,:])/2)**2+np.cos(a[:,None])*np.cos(a[None,:])*np.sin((b[:,None]-b[None,:])/2)**2
    near=2*6371.0088*np.arcsin(np.sqrt(np.clip(q,0,1)))<=50
    same=locations.component.to_numpy()[:,None]==locations.component.to_numpy()[None,:]
    check('neighbouring_stations_share_component',np.all(same[near]))
    check('relocated_sites_share_component',(locations.groupby('site').component.nunique()==1).all())
    with np.load(root/'spatial_masks.npz',allow_pickle=False) as z:
        check('mask_grid_and_counts',z['primary_excluded'].shape==(800,2000) and all(int(z[k].sum())==n for k,n in summary['spatial_mask_counts'].items()))
        check('outer_core_and_station_regions_excluded',np.all(z['outer_excluded'][z['outer_core']]) and np.array_equal(z['primary_excluded'],z['outer_excluded']|z['station_excluded']))
        valid=np.zeros((800,2000),np.int8)
        for band in plan['spatial_folds']['validation_bands']:
            v=z[band['id']+'_validation'];e=z[band['id']+'_excluded'];valid+=v
            assert not np.any(v&~e) and not np.any(v&z['primary_excluded'])
        check('spatial_folds_disjoint_and_cover_eligible_domain',np.array_equal(valid,(~z['primary_excluded']).astype(np.int8)))
        # All grid centres within the held-site 54 km radius must be excluded.
        lat,lon=np.meshgrid(z['lat'],z['lon'],indexing='ij');lo=np.deg2rad(lon);la=np.deg2rad(lat)
        excluded=np.zeros(lat.shape,bool)
        for row in locations[locations.held_station].itertuples():
            x=np.sin((la-np.deg2rad(row.lat))/2)**2+np.cos(la)*np.cos(np.deg2rad(row.lat))*np.sin((lo-np.deg2rad(row.lon))/2)**2
            excluded|=2*6371.0088*np.arcsin(np.sqrt(np.clip(x,0,1)))<=54
        check('station_exclusion_matches_independent_spherical_distance',np.array_equal(excluded,z['station_excluded']))
    blocks=pd.read_parquet(root/'donor_blocks.parquet');pairs=pd.read_parquet(root/'donor_dates.parquet')
    check('three_donors_for_every_eligible_date',set(pairs.target_date)==set(f.loc[f.phase_eligible,'date']) and (pairs.groupby('target_date').size()==3).all())
    check('donor_target_phase_purge_guards',idx.loc[pairs.target_date,'phase_eligible'].all() and idx.loc[pairs.donor_date,'phase_eligible'].all() and np.array_equal(idx.loc[pairs.target_date,'phase'].to_numpy(),idx.loc[pairs.donor_date,'phase'].to_numpy()))
    for row in blocks.itertuples():
        target=pd.date_range(row.target_start,periods=row.length);donor=pd.date_range(row.donor_start,periods=row.length)
        assert target[0].year!=donor[0].year and not set(target)&set(donor)
        dates=target.union(donor).strftime('%Y-%m-%d')
        assert idx.loc[dates,'phase_eligible'].all() and (idx.loc[dates,'phase']==row.phase).all()
        delta=abs(pd.Timestamp(2000,target[0].month,target[0].day).dayofyear-pd.Timestamp(2000,donor[0].month,donor[0].day).dayofyear)
        assert min(delta,366-delta)<=28
        if row.kind=='calendar':
            subset=pairs[(pairs.block_id==row.block_id)&(pairs['rank']==row.rank)].sort_values('offset')
            assert subset.target_date.tolist()==target.strftime('%Y-%m-%d').tolist() and subset.donor_date.tolist()==donor.strftime('%Y-%m-%d').tolist()
    check('all_calendar_and_weather_candidate_sequences_valid',True)
    c=pd.read_parquet(root/'circle_recipes.parquet')
    check('circle_factorial_all_dates',(c.groupby('date').size()==25).all() and set(c.date)==set(f.date) and not c.duplicated(['date','repeat','radius_km']).any())
    check('radii_share_centres_and_eligibility',(c.groupby(['date','repeat']).centre_grid_index.nunique()==1).all() and np.array_equal(c.phase_eligible,idx.loc[c.date,'phase_eligible'].to_numpy()))
    check('circles_have_frozen_radius_set',set(c.radius_km)=={10,50,100,200,400})
    result={'state':'passed','checks':checks,'script_sha256':sha256_file(Path(__file__)),
            'outputs_sha256':summary['outputs_sha256'],'summary_sha256':sha256_file(root/'summary.json'),
            'completed_utc':datetime.now(timezone.utc).isoformat(),'scientific_closure':False}
    atomic_json(root/'completion_audit.json',result);print(json.dumps({'state':'passed','checks':len(checks)},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();audit(a.root)
