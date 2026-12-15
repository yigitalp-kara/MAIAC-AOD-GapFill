#!/usr/bin/env python3
"""Full-tile parity, independent interpolation and daily-reference arithmetic."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from scripts.prepare_aeronet_tuning_inputs import check_identity,checked_inputs,verify_day,read,require,now
from src.revision.build_daily_features import LAT,LON,atomic_json,sha256_file
from src.revision.subdaily import SubdailyReader,load_sources,VARIABLES
from src.revision.streaming_samples import tile_unique_fragments
from src.revision.native_collocation import TO_GEO
from src.models.model_registry import get_feature_lists


def predictor_oracle(features,provenance,reader):
    count=0
    positions=np.unique(np.linspace(0,len(features)-1,min(4,len(features)),dtype=int))
    for row in features.iloc[positions].itertuples():
        stamp=pd.to_datetime(row.orbit_token[:-1],format='%Y%j%H%M',utc=True)
        lat,lon=LAT[row.flat_grid_index//2000],LON[row.flat_grid_index%2000]
        require(row.overpass_utc_ns==stamp.value and row.platform_terra==(row.orbit_token[-1]=='T'),'Predictor clock differs')
        for dataset,params in VARIABLES.items():
            spacing=180 if dataset=='cams' else 60;minute=stamp.hour*60+stamp.minute
            start=stamp.normalize()+pd.Timedelta(minutes=(minute//spacing)*spacing);fraction=(minute%spacing)/spacing
            for param,name in params.items():
                intervals=[(start,1.)] if not fraction else [(start,1-fraction),(start+pd.Timedelta(minutes=spacing),fraction)]
                if param in [235055,145] and fraction:intervals=[(start+pd.Timedelta(hours=1),1.)]
                recorded=provenance[row.orbit_token][name]
                require([(pd.Timestamp(x['valid_time']),x['weight']) for x in recorded]==intervals,'Temporal support differs')
                total=0.
                for time,w in intervals:
                    field,_=reader.field(dataset,param,time);ys,xs=field.grid
                    yi=int(np.clip(np.searchsorted(ys,lat,side='right')-1,0,len(ys)-2))
                    xi=int(np.clip(np.searchsorted(xs,lon,side='right')-1,0,len(xs)-2))
                    fy=(lat-ys[yi])/(ys[yi+1]-ys[yi]);fx=(lon-xs[xi])/(xs[xi+1]-xs[xi]);v=field.values
                    total+=w*((1-fy)*(1-fx)*v[yi,xi]+(1-fy)*fx*v[yi,xi+1]+fy*(1-fx)*v[yi+1,xi]+fy*fx*v[yi+1,xi+1])
                if dataset=='cams' and name in ['pm1','pm2p5','pm10']:total*=1e9
                np.testing.assert_allclose(getattr(row,dataset+'_'+name),np.float32(total),rtol=3e-5,atol=1e-6)
                count+=1
    return count


def full_tile_oracle(p,day,features,mappings):
    wanted=features.flat_grid_index.unique();pieces=[]
    for source in p['day_sources'][day]['raw_sources']:
        mapping=mappings[source['tile']]
        if not np.isin(mapping['grid_indices'],wanted).any():continue
        raw,_,_,_,_=tile_unique_fragments(Path(source['path']),p['maximum_minutes'])
        pieces += [f[f.flat_grid_index.isin(wanted)] for f in raw]
    expected=pd.concat(pieces,ignore_index=True).groupby(['orbit_token','flat_grid_index'],sort=True)[
        ['aod_sum','geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']].sum()
    actual=features.set_index(['orbit_token','flat_grid_index']).sort_index()
    pd.testing.assert_index_equal(actual.index,expected.index)
    for k in ['geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']:
        np.testing.assert_array_equal(actual[k],expected[k])
    n=expected.observed_native_pixels.to_numpy();values=np.divide(expected.aod_sum,n,out=np.full(len(n),np.nan),where=n>0)
    np.testing.assert_allclose(actual.maiac_aod,values.astype('f4'),rtol=3e-7,atol=1e-8,equal_nan=True)
    return len(expected)


def reference_oracle(refs,coverage,features,links,daily,offset):
    pd.testing.assert_frame_equal(links[refs.columns].reset_index(drop=True),refs.reset_index(drop=True))
    np.testing.assert_array_equal(links.reference_row,np.arange(offset,offset+len(refs)))
    lookup=features.set_index(['orbit_token','flat_grid_index'])
    ids=lookup.reindex(pd.MultiIndex.from_frame(refs[['orbit_token','flat_grid_index']])).target_id.to_numpy()
    np.testing.assert_array_equal(links.target_id,ids)
    f=features.set_index('target_id').loc[ids]
    require(np.array_equal(f.observed_native_pixels.ge(1),refs.observed_n1),'n1 reference mask differs')
    require(np.array_equal(f.observed_native_pixels.ge(5),refs.observed_n5),'n5 reference mask differs')
    names,inv=np.unique(refs.location_id,return_inverse=True);N=len(names)
    count=np.bincount(inv,minlength=N);g=f.geometry_native_pixels.to_numpy(float);total=np.bincount(inv,weights=g,minlength=N)
    platform=(refs.platform=='Terra').to_numpy(int);pairs=inv*2+platform
    pair_counts=np.bincount(pairs,minlength=2*N).reshape(N,2)
    platforms=(pair_counts>0).sum(axis=1)
    weights=[g/total[inv],1/count[inv],1/(pair_counts[inv,platform]*platforms[inv])]
    ys=refs.aeronet_aod550.to_numpy();good=np.isfinite(ys)&refs.reference_complete.to_numpy(bool)
    complete=np.bincount(inv,weights=good,minlength=N)==count
    out=daily.set_index('location_id');present=out.loc[names]
    np.testing.assert_array_equal(present.reference_complete,complete)
    for label,w in zip(['geometry','equal_fragments','equal_platforms'],weights):
        np.testing.assert_allclose(links['weight_'+label],w,rtol=1e-14,atol=1e-15)
        expected=np.bincount(inv,weights=w*np.where(good,ys,0),minlength=N);expected[~complete]=np.nan
        np.testing.assert_allclose(present['aeronet_aod550_'+label],expected,rtol=1e-13,atol=1e-15,equal_nan=True)
    np.testing.assert_array_equal(present.geometry_native_pixels,total)
    for native in (1,5):
        gap=refs['actual_gap_n'+str(native)].to_numpy(bool)
        expected=np.bincount(inv,weights=weights[0]*gap,minlength=N)
        np.testing.assert_allclose(present['missing_geometry_weight_n'+str(native)],expected,rtol=1e-14,atol=1e-15)
        np.testing.assert_array_equal(present['raw_maiac_complete_n'+str(native)],np.bincount(inv,weights=gap,minlength=N)==0)
    pd.testing.assert_frame_equal(daily[coverage.columns].reset_index(drop=True),coverage.reset_index(drop=True))
    missing=out.loc[~out.index.isin(names)]
    require((~missing.reference_complete).all() and missing.geometry_native_pixels.eq(0).all(),'Zero-geometry row changed')
    for label in ['geometry','equal_fragments','equal_platforms']:require(missing['aeronet_aod550_'+label].isna().all(),'Fabricated daily reference')
    np.testing.assert_array_equal(daily.primary_reference_eligible,daily.reference_complete&daily.source_complete)
    return len(refs),len(daily)


def verify(out):
    p=read(out/'plan.json');check_identity(p);audit=read(out/'completion_audit.json')
    require(audit['state']=='passed' and audit['signature']==p['signature'],'Incomplete inputs')
    for n,h in audit['output_sha256'].items():require(sha256_file(out/n)==h,'Completed output changed')
    maps={};map_positions=0
    for tile in p['mapping_sources']:
        with np.load(out/'mappings'/f'{tile}.npz',allow_pickle=False) as z:maps[tile]={k:z[k].copy() for k in z.files}
        m=maps[tile];ny,nx=m['shape'];x0,y0,x1,y1=m['bounds'];pos=m['positions']
        lon,lat=TO_GEO.transform(x0+((pos%nx)+.5)*(x1-x0)/nx,y0+((pos//nx)+.5)*(y1-y0)/ny)
        idx=np.floor((lat-10)/.05).astype(int)*2000+np.floor((lon+30)/.05).astype(int)
        np.testing.assert_array_equal(idx,m['grid_indices']);map_positions+=len(idx)
    for n,h in read(out/'mapping_manifest.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Mapping changed')
    reader=SubdailyReader(load_sources(PROJECT/p['acquisition_manifest'],PROJECT/p['acquisition_completion']),
                         PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=384)
    raw_checks=predictor_checks=reference_checks=daily_checks=0;all_links=[];all_daily=[]
    try:
        for i,day in enumerate(p['dates']):
            verify_day(out/'days'/day,p);co,geo=checked_inputs(p,day)
            f=pd.read_parquet(out/'days'/day/'features.parquet');links=pd.read_parquet(out/'days'/day/'reference_links.parquet')
            daily=pd.read_parquet(out/'days'/day/'daily_references.parquet');refs=pd.read_parquet(co/'references.parquet');coverage=pd.read_parquet(co/'coverage.parquet')
            require(np.isfinite(f[get_feature_lists()['all_derived']].to_numpy()).all(),'Nonfinite features')
            a,b=reference_oracle(refs,coverage,f,links,daily,p['day_sources'][day]['reference_offset']);reference_checks+=a;daily_checks+=b
            if day in p['integration_dates']:
                raw_checks+=full_tile_oracle(p,day,f,maps)
                predictor_checks+=predictor_oracle(f,read(out/'days'/day/'predictor_provenance.json'),reader)
                print('INDEPENDENT RAW TILE/PREDICTOR',day,flush=True)
            all_links.append(links);all_daily.append(daily)
            if (i+1)%100==0:print('INDEPENDENT DATES',i+1,flush=True)
    finally:reader.close()
    pd.testing.assert_frame_equal(pd.concat(all_links,ignore_index=True),pd.read_parquet(out/'reference_links.parquet'))
    pd.testing.assert_frame_equal(pd.concat(all_daily,ignore_index=True),pd.read_parquet(out/'daily_references.parquet'))
    before={str(x.relative_to(out)):sha256_file(x) for x in out.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json']}
    cmd=[sys.executable,str(PROJECT/'scripts/prepare_aeronet_tuning_inputs.py'),'--out-dir',str(out),'--workers','1']
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,check=True)
    require(all(sha256_file(out/n)==h for n,h in before.items()),'Completed resume changed outputs')
    proof=dict(state='passed',signature=p['signature'],dates=len(p['dates']),native_mapping_positions_checked=map_positions,
        original_full_tile_rows_checked=raw_checks,independent_raw_predictor_checks=predictor_checks,
        reference_links_checked=reference_checks,daily_reference_rows_checked=daily_checks,unchanged_resume_files=len(before),
        checks={k:True for k in ['frozen_source_and_phase','native_pixel_mapping','original_full_tile_crop_parity',
            'independent_clock_and_bilinear_interpolation','all_reference_identities','all_geometry_weights_and_daily_means',
            'no_missing_reference_renormalization','zero_geometry_and_source_missingness','merged_tables','completed_resume_unchanged']},
        scientific_closure=False,verified_utc=now())
    atomic_json(out/'independent_verification.json',proof);print(json.dumps(proof,indent=2),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();verify(args.out_dir.resolve())
