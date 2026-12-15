#!/usr/bin/env python3
"""Independent station masks, temporal selection, reduction and kernel oracle."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.fusion_numerics import kernel_moments,R
from src.revision.fusion_family import KERNELS,FIELDS
from src.revision.aeronet_fusion_support import SCENARIOS
from scripts.prepare_aeronet_fusion_support import read,require,check_identity,checked_folder,audit_moments,inputs_for_day


def distance(a,b,c,d):
    a,b,c,d=[np.deg2rad(np.asarray(v,float)) for v in (a,b,c,d)]
    h=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))


def independently_reduced(f,clocks,q,minimum,allowed,masked):
    stamp=pd.to_datetime(q.orbit_token[:-1],format='%Y%j%H%M',utc=True)
    ids=f.flat_grid_index.to_numpy(int)
    keep=(clocks.dt.date==stamp.date()).to_numpy() & f.orbit_token.str[-1].eq(q.orbit_token[-1]).to_numpy()
    keep &= ((clocks-stamp).abs().dt.total_seconds().to_numpy()<=1800) & f.observed_native_pixels.ge(minimum).to_numpy() & allowed[ids]
    if masked:keep &= distance(q.station_lat,q.station_lon,LAT[ids//len(LON)],LON[ids % len(LON)])>50.
    a=f.loc[keep].sort_values(['flat_grid_index','orbit_token']).copy()
    a['yw']=a.maiac_aod.astype('f8')*a.observed_native_pixels
    a['cw']=a.cams_aod550.astype('f8')*a.observed_native_pixels
    sums=a.groupby('flat_grid_index',sort=True)[['yw','cw','observed_native_pixels','geometry_native_pixels']].sum()
    yy=sums.yw/sums.observed_native_pixels;cc=sums.cw/sums.observed_native_pixels
    return sums.index.to_numpy(int),yy.to_numpy()-cc.to_numpy(),yy.to_numpy(),(sums.observed_native_pixels/sums.geometry_native_pixels).to_numpy()


def main(out):
    p=read(out/'plan.json');check_identity(p);summary=read(out/'summary.json');audit=read(out/'completion_audit.json')
    require(summary['state']=='complete' and audit['state']=='passed' and audit['summary_sha256']==sha256_file(out/'summary.json'),'Incomplete run')
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        primary=~z['primary_excluded'].ravel()
        target_masks={'primary':primary,**{k:primary & z[k+'_validation'].ravel() for k in p['pools'][1:]}}
        allowed={'primary':primary,**{k:primary & ~z[k+'_excluded'].ravel() for k in p['pools'][1:]}}
    matrices={pool:pd.read_parquet(PROJECT/p['predictions']/'matrices'/pool/'identity.parquet').set_index(['date','target_id']) for pool in p['pools']}
    identity_rows=moment_values=kernel_checks=0
    for day in p['dates']:
        folder=out/'days'/day;m=checked_folder(folder,p)
        require(sha256_file(folder/'manifest.json')==summary['day_manifest_sha256'][day],'Summary/day manifest differs')
        st=PROJECT/p['inputs']/'days'/day
        require(sha256_file(st/'manifest.json')==p['day_sources'][day]['inputs'],'Input manifest changed')
        im=read(st/'manifest.json')
        for name in ['reference_links.parquet','features.parquet']:
            require(sha256_file(st/name)==im['output_sha256'][name],'Station input changed')
        refs=pd.read_parquet(st/'reference_links.parquet');features=pd.read_parquet(st/'features.parquet').set_index('target_id')
        if day in p['integration_dates']:
            f,_,_,_=inputs_for_day(p,day);clocks=pd.to_datetime(f.orbit_token.str[:-1],format='%Y%j%H%M',utc=True)
        for pool in p['pools']:
            q=pd.read_parquet(folder/(pool+'_queries.parquet'))
            expected=refs.loc[target_masks[pool][refs.flat_grid_index.to_numpy(int)]].sort_values('reference_row').reset_index(drop=True)
            np.testing.assert_array_equal(q.query_row,np.arange(len(q)))
            for name in ['reference_row','date','site','location_id','component','station_lat','station_lon','target_id','flat_grid_index','orbit_token','platform','source_complete','observed_native_pixels','geometry_native_pixels']:
                np.testing.assert_array_equal(q[name],expected[name])
            if len(q):
                mi=matrices[pool].loc[pd.MultiIndex.from_arrays([q.date,q.target_id])]
                np.testing.assert_array_equal(q.matrix_row,mi.matrix_row)
                np.testing.assert_array_equal(q.orbit_token,mi.orbit_token)
                np.testing.assert_array_equal(q.flat_grid_index,mi.flat_grid_index)
                ff=features.loc[q.target_id]
                for name in ['era5_u10','era5_v10']:np.testing.assert_array_equal(q[name],ff[name])
            ids=q.flat_grid_index.to_numpy(int)
            np.testing.assert_array_equal(q.target_lat,LAT[ids//len(LON)]);np.testing.assert_array_equal(q.target_lon,LON[ids % len(LON)])
            identity_rows+=len(q)
            probes=set(np.linspace(0,len(q)-1,min(3,len(q)),dtype=int))
            for condition in [q.observed_native_pixels.eq(0),q.observed_native_pixels.gt(0)]:
                found=np.flatnonzero(condition)
                if len(found):probes.add(int(found[0]))
            for minimum in p['minimum_native']:
                with np.load(folder/(pool+'_n'+str(minimum)+'_moments.npz'),allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
                require(set(arrays)=={s+'__'+field for s in SCENARIOS for field in FIELDS},'Incomplete moment schema')
                audit_moments(arrays,len(q));moment_values+=sum(a.size for a in arrays.values())
                if day not in p['integration_dates']:continue
                for pos in sorted(probes):
                    query=q.iloc[pos]
                    for scenario in SCENARIOS:
                        ids,inn,obs,quality=independently_reduced(f,clocks,query,minimum,allowed[pool],scenario!='available')
                        for k,(L,aspect) in enumerate(KERNELS):
                            oracle=kernel_moments([query.target_lat],[query.target_lon],[query.era5_u10],[query.era5_v10],
                                LAT[ids//len(LON)],LON[ids % len(LON)],inn,obs,quality,L,aspect)
                            for field,value in oracle.items():
                                actual=arrays[scenario+'__'+field][k,pos]
                                if value.dtype.kind in 'bu':np.testing.assert_array_equal(actual,value[0])
                                else:np.testing.assert_allclose(actual,value[0],rtol=5e-11,atol=2e-11)
                            kernel_checks+=1
        if day in p['integration_dates']:print('INDEPENDENT KERNELS',day,kernel_checks,flush=True)
    require(identity_rows==summary['query_rows'],'Verified query total differs')
    files=[x for x in out.rglob('*') if x.is_file() and 'quarantine' not in x.parts and x.name not in ['.lock','status.json','independent_verification.json','run.log']]
    before={str(x.relative_to(out)):sha256_file(x) for x in files}
    command=[sys.executable,str(PROJECT/'scripts/prepare_aeronet_fusion_support.py'),'--out-dir',str(out),'--workers','1']
    if p['verification_subset']:command.append('--integration')
    subprocess.run(command,cwd=PROJECT,check=True,capture_output=True,text=True)
    require(before=={str(x.relative_to(out)):sha256_file(x) for x in files},'Completed resume mutated files');check_identity(p)
    proof=dict(state='passed',signature=p['signature'],dates=len(p['dates']),query_rows_checked=identity_rows,
        moment_values_checked=moment_values,independent_kernel_checks=kernel_checks,unchanged_resume_files=len(files),
        checks={k:True for k in ['all_reference_and_prediction_identities','full_query_population_without_reference_filter',
            'both_native_populations','independent_time_geography_station_mask_and_reduction','all_twelve_frozen_kernel_oracles',
            'exact_global_nearest_distance','no_support_and_wind_flags','all_output_hashes_and_shapes','completed_resume_unchanged','unchanged_sources']},
        performance_metrics_computed=False,scientific_closure=False,verified_utc=now())
    atomic_json(out/'independent_verification.json',proof);print(json.dumps(proof),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);main(a.parse_args().out_dir.resolve())
